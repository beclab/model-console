package acemusic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"time"
)

const yieldWindow = 5 * time.Second

func (b *Backend) worker(ctx context.Context) {
	tick := time.NewTicker(time.Second)
	defer tick.Stop()
	for ctx.Err() == nil {
		d := b.snapshot()
		for sid, user := range d.PendingDeletes {
			b.recoverDeletion(ctx, sid, user)
		}
		head, active, _ := d.queue()
		switch {
		case active.ID != "":
			b.reconcile(ctx, active.ID)
		case head.ID != "":
			b.dispatch(ctx, head)
		}
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
		case <-b.wake:
		}
	}
}

func (b *Backend) pendingLocked(info engineInfo, user string) int {
	n := 0
	for _, j := range b.state.Jobs {
		if j.User == user && !j.terminal() {
			n++
		}
	}
	for _, ids := range [][]string{info.Queued, info.Running} {
		for _, sid := range ids {
			if b.state.Owners[sid] == user && !b.state.active(sid) {
				n++
			}
		}
	}
	if b.webSubmit == user {
		n++
	}
	return n
}

func (b *Backend) dispatch(ctx context.Context, j job) {
	b.mu.Lock()
	if b.webSubmit != "" || b.activeOps > 0 || time.Now().Before(b.uncertainUntil) || time.Now().Before(b.yieldUntil) {
		b.mu.Unlock()
		return
	}
	// Reserve the admission check while querying ACE. Uploads, GET and
	// cancellation still work. Recheck the queue after the network call.
	b.webSubmit = "@worker"
	b.mu.Unlock()
	info, err := b.info(ctx)
	b.mu.Lock()
	b.webSubmit = ""
	head, active, _ := b.state.queue()
	if err != nil || info.Readiness != aceReady || !info.idle() || head.ID != j.ID || active.ID != "" {
		b.mu.Unlock()
		return
	}
	d := b.state.clone()
	j.Phase = dispatching
	var writerCtx context.Context
	if j.Input.Music.Instrumental != nil && !*j.Input.Music.Instrumental && j.Song == nil {
		j.Phase = writing
		writerCtx, b.cancelWriter = context.WithTimeout(ctx, writerTimeout)
	}
	d.Jobs[j.ID] = j
	err = b.commitLocked(d)
	if err == nil {
		b.lastWeb = false
		b.lastStop = time.Time{}
	} else if writerCtx != nil {
		b.cancelWriter()
		b.cancelWriter = nil
	}
	b.mu.Unlock()
	if err != nil {
		slog.Error("music dispatch blocked", "err", err)
		return
	}

	if writerCtx != nil {
		b.prepareSong(ctx, writerCtx, j)
		return
	}
	sid, code := b.submit(ctx, j)
	// If disk space runs out after acceptance, retry the receipt, never the POST.
	for {
		b.mu.Lock()
		d = b.state.clone()
		current := d.Jobs[j.ID]
		if code != "" {
			current.finish(failed, code)
		} else {
			current.Session, current.Phase = sid, running
			if current.Cancel {
				current.Phase = stopping
			}
			current.Input = nil
			d.Owners[sid] = j.User
		}
		d.Jobs[j.ID] = current
		err = b.commitLocked(d)
		b.mu.Unlock()
		if err == nil {
			if title := j.Input.Music.Title; sid != "" && title != "" && !current.Cancel {
				if err = b.call(ctx, "sessions/"+sid+"/song", object{"title": title}, nil); err != nil {
					slog.Warn("music title update failed", "generation", j.ID, "err", err)
				}
			}
			b.notify()
			return
		}
		slog.Error("music receipt persistence failed", "err", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Second):
		}
	}
}

func (b *Backend) submit(ctx context.Context, j job) (string, string) {
	unlock := b.lockUser(j.User)
	defer unlock()
	ws, err := b.defaultWorkspace(ctx, j.User)
	if err != nil {
		return "", "workspace_unavailable"
	}
	var result struct{ ID string }
	input := *j.Input
	if j.Song != nil {
		input.Prompt, input.Music.Lyrics = j.Song.Caption, j.Song.Lyrics
	}
	err = b.call(ctx, sessionsPath, input.payload(ws), &result)
	var status upstreamError
	if errors.As(err, &status) && status >= 400 && status < 500 {
		return "", "generation_rejected"
	}
	if err != nil || !idPattern.MatchString(result.ID) {
		return "", submissionUnknown
	}
	return result.ID, ""
}

// Only one observer advances a job at a time. DELETE may persist cancel
// intent during any I/O, including the gap before ACE returns a session ID.
func (b *Backend) reconcile(ctx context.Context, id string) {
	b.mu.Lock()
	j := b.state.Jobs[id]
	if j.terminal() || j.Session == "" || b.checking[id] {
		b.mu.Unlock()
		return
	}
	b.checking[id] = true
	b.mu.Unlock()
	defer func() { b.mu.Lock(); delete(b.checking, id); b.mu.Unlock() }()

	next := b.observe(ctx, j)
	if !next.terminal() {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.state.clone()
	d.Jobs[id] = next
	if next.Phase == completed {
		d.Downloads[id] = artifact{next.User, next.Session, next.Format}
	}
	if err := b.commitLocked(d); err != nil {
		slog.Error("music settlement failed", "err", err)
		return
	}
	delete(b.suspect, id)
	if _, _, n := d.queue(); n > 0 && !b.lastWeb {
		b.yieldUntil = time.Now().Add(yieldWindow)
	}
	b.notify()
}

func (b *Backend) observe(ctx context.Context, j job) job {
	var result struct{ Status string }
	path := "sessions/" + j.Session
	if err := b.call(ctx, path, nil, &result); err != nil {
		// A transient 404 during daemon recovery is not a terminal result.
		if errors.Is(err, upstreamError(404)) {
			info, probeErr := b.info(ctx)
			if probeErr == nil && info.Readiness == aceReady && info.idle() && b.confirmed(j.ID, "missing") {
				j.finish(failed, interrupted)
			}
		}
		return j
	}
	switch result.Status {
	case aceComplete:
		seconds, err := b.duration(ctx, j.Session)
		if err != nil || seconds <= 0 {
			if ctx.Err() != nil || !b.confirmed(j.ID, aceComplete) {
				return j
			}
			// The song is ready. Release the queue and let Router mark it
			// unmetered rather than guessing the duration from the request.
			slog.Warn("music duration unavailable", "generation", j.ID, "err", err)
		} else {
			j.Seconds = seconds
		}
		j.finish(completed, "")
	case "failed":
		j.finish(failed, "generation_failed")
	case "stopped":
		if j.Cancel {
			j.finish(canceled, "")
		} else {
			j.finish(failed, interrupted)
		}
	case acePaused, string(queued):
		return b.checkInterrupted(ctx, j, result.Status)
	case string(running):
		b.resetSuspect(j.ID)
		if j.Cancel {
			b.stop(ctx, path)
		}
	}
	return j
}

func (b *Backend) checkInterrupted(ctx context.Context, j job, status string) job {
	path := "sessions/" + j.Session
	info, err := b.info(ctx)
	if err != nil || info.Readiness != aceReady {
		return j
	}
	if slices.Contains(info.Running, j.Session) || slices.Contains(info.Queued, j.Session) {
		b.resetSuspect(j.ID)
		return j
	}
	if status == string(queued) {
		row, err := b.historyRow(ctx, j.Session)
		if err != nil || row["orphaned"] != true {
			b.resetSuspect(j.ID)
			return j
		}
	}
	if !b.confirmed(j.ID, status) {
		return j
	}
	if j.Cancel && status == acePaused {
		b.stop(ctx, path)
	} else {
		j.finish(failed, interrupted)
	}
	return j
}

func (b *Backend) stop(ctx context.Context, path string) {
	// GET, DELETE and the worker can all observe ACE transitioning from running to stopped.
	// Rate limit repeated stop requests while ACE drains the assignment.
	b.mu.Lock()
	if time.Since(b.lastStop) < time.Second {
		b.mu.Unlock()
		return
	}
	b.lastStop = time.Now()
	b.mu.Unlock()
	if b.call(ctx, path+"/stop", object{}, nil) == nil {
		time.AfterFunc(200*time.Millisecond, b.notify)
	}
}

func (b *Backend) resetSuspect(id string) { b.mu.Lock(); delete(b.suspect, id); b.mu.Unlock() }

type observation struct {
	status string
	since  time.Time
}

func (b *Backend) confirmed(id, status string) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	first := b.suspect[id]
	if first.status != status {
		b.suspect[id] = observation{status, time.Now()}
		return false
	}
	if status == aceComplete {
		return time.Since(first.since) >= 30*time.Second
	}
	return time.Since(first.since) > 2*time.Second
}

func (b *Backend) duration(ctx context.Context, sid string) (float64, error) {
	if samples := b.eventSamples(ctx, sid); samples > 0 {
		return float64(samples) / 48000, nil
	}
	row, err := b.historyRow(ctx, sid)
	if err != nil {
		return 0, err
	}
	seconds, _ := row[secondsField].(json.Number)
	return seconds.Float64()
}

// A partial event stream cannot establish the final sample count. Fall
// back to the saved history duration even if a later page failed.
func (b *Backend) eventSamples(ctx context.Context, sid string) int64 {
	var seq, samples, audio int64
	for {
		var page struct {
			Events []struct {
				Seq, Samples, End int64
				Event, Status     string
			}
		}
		err := b.call(ctx, fmt.Sprintf("sessions/%s/events?since=%d", sid, seq), nil, &page)
		if err != nil {
			return 0
		}
		prev := seq
		for _, e := range page.Events {
			seq = max(seq, e.Seq)
			if e.Event == statusField && e.Status == aceComplete {
				samples = e.Samples
			}
			if e.Event == audioEvent {
				audio = e.End
			}
		}
		if len(page.Events) < 256 {
			break
		}
		if seq <= prev {
			return 0
		}
	}
	if samples > 0 {
		return samples
	}
	return audio
}
