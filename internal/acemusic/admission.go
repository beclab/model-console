package acemusic

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"time"
)

var errFull = upstreamError(429)

const gpuCooldown = 30 * time.Second

// reserveWeb serializes short admission checks with API dispatch. A
// reservation covers the handoff until ACE has made the new session visible.
// No HTTP request runs under mu.
func (b *Backend) reserveWeb(ctx context.Context, user, action string) error {
	b.mu.Lock()
	_, _, waiting := b.state.queue()
	// Once a web turn has been used, repeated retries must not reserve the
	// submit slot while the API worker is waiting to dispatch.
	if b.webSubmit != "" || b.scoring || (waiting > 0 && b.lastWeb && !time.Now().Before(b.yieldUntil)) {
		b.mu.Unlock()
		return errFull
	}
	b.webSubmit = user
	b.mu.Unlock()
	info, err := b.info(ctx)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.webSubmit = ""
	if err != nil || info.Readiness != aceReady {
		return upstreamError(503)
	}
	_, active, n := b.state.queue()
	heavy := action == scoreAction || action == encodeAction
	if b.scoring || active.Phase == writing || active.Phase == dispatching || time.Now().Before(b.uncertainUntil) {
		return errFull
	}
	if n > 0 && !time.Now().Before(b.yieldUntil) && (len(info.Queued) > 0 || b.activeOps > 0 || b.lastWeb) {
		return errFull
	}
	if heavy {
		if err := b.reserveHeavyLocked(action, info, active); err != nil {
			return err
		}
	} else {
		if len(info.Queued) >= 2 || b.pendingLocked(info, user) >= b.cfg.MaxPerUser {
			return errFull
		}
		b.webSubmit = user
	}
	b.lastWeb = true
	b.yieldUntil = time.Time{}
	return nil
}

func (b *Backend) reserveHeavyLocked(action string, info engineInfo, active job) error {
	if b.activeOps >= b.cfg.MaxWebGPUOps {
		return errFull
	}
	// Transcription uses a separate GPU executor. Even without queued API
	// requests it may not overlap native generation or an encoder.
	if action == scoreAction && (b.activeOps != 0 || !info.idle() || active.ID != "") {
		return errFull
	}
	// The persisted deadline only covers a process exit during the call.
	d := b.state
	d.Cooldown = time.Now().Add(longTimeout + gpuCooldown)
	if err := b.commitLocked(d); err != nil {
		return err
	}
	b.scoring = action == scoreAction
	b.activeOps++
	return nil
}

func (b *Backend) releaseSubmit() {
	b.mu.Lock()
	b.webEpoch++
	b.webSubmit = ""
	b.mu.Unlock()
	b.notify()
}

func (b *Backend) heavy(w http.ResponseWriter, r *http.Request, user, path, action string, body object) {
	if err := b.reserveWeb(r.Context(), user, action); err != nil {
		webError(w, err)
		return
	}
	ctx, cancel := context.WithTimeout(b.life, longTimeout)
	defer cancel()
	var response object
	err := b.exchange(ctx, b.long, path, body, &response)
	var status upstreamError
	var op *net.OpError
	// A failed dial never reached ACE. A disconnect after submission
	// can leave the GPU busy even though the HTTP call has ended.
	dialFailed := errors.As(err, &op) && op.Op == "dial"
	uncertain := err != nil && !dialFailed && !errors.As(err, &status)
	b.mu.Lock()
	b.activeOps--
	b.scoring = false
	if uncertain {
		slog.Warn("music GPU operation outcome unknown", "action", action, "err", err)
		b.uncertainUntil = time.Now().Add(gpuCooldown)
	}
	if b.activeOps == 0 {
		d := b.state
		d.Cooldown = b.uncertainUntil
		if e := b.commitLocked(d); e != nil {
			slog.Error("music cooldown persistence failed", "err", e)
		}
	}
	b.mu.Unlock()
	b.notify()
	webResult(w, response, err)
}
