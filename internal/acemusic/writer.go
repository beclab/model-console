package acemusic

import (
	"context"
	"errors"
	"log/slog"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const writerTimeout = 5 * time.Minute

type songText struct {
	Caption string
	Lyrics  string
}

type writerView struct {
	State    *string
	Error    string
	Messages []struct{ Role, Text string }
}

// Only the queue worker owns ACE's process-wide write conversation. Save the
// validated result before any session POST. A prepared job can safely resume
// after restart, whereas dispatching may already have created audio.
func (b *Backend) prepareSong(ctx, writerCtx context.Context, j job) {
	song, code := b.writeSong(writerCtx, *j.Input)
	if errors.Is(writerCtx.Err(), context.DeadlineExceeded) {
		code = "music_writer_timeout"
	}
	for {
		b.mu.Lock()
		if b.cancelWriter != nil {
			b.cancelWriter()
			b.cancelWriter = nil
		}
		d := b.state.clone()
		current := d.Jobs[j.ID]
		switch {
		case current.Cancel:
			current.finish(canceled, "")
		case code != "":
			current.finish(failed, code)
		default:
			current.Phase, current.Song = prepared, song
		}
		d.Jobs[j.ID] = current
		err := b.commitLocked(d)
		b.mu.Unlock()
		if err == nil {
			b.notify()
			return
		}
		slog.Error("music draft persistence failed", "generation", j.ID, "err", err)
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Second):
		}
	}
}

func (b *Backend) writeSong(ctx context.Context, in request) (*songText, string) {
	var language struct {
		Chosen struct{ Server, Model string }
	}
	if err := b.call(ctx, "language", nil, &language); err != nil || language.Chosen.Server != "acemusic" || language.Chosen.Model != "qwen3.5-9b" {
		return nil, "music_writer_unavailable"
	}
	idea := strings.TrimSpace(in.Prompt)
	if seconds := in.Output.Duration; seconds != nil {
		idea += "\n\nTarget duration: " + strconv.FormatFloat(*seconds, 'f', -1, 64) + " seconds."
	}
	body := object{"place": "write", "text": idea}
	if in.Music.Lyrics != "" {
		body["want"] = "description"
		body["lyrics"] = in.Music.Lyrics
	}
	// ACE may outlive a console restart. Stop any orphaned turn before
	// sending the next user's idea, then erase the result even on cancel.
	clearTurn := object{"place": "write", "clear": true}
	if err := b.call(ctx, "assistant", clearTurn, nil); err != nil {
		return nil, "music_writer_failed"
	}
	defer func() {
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 3*time.Second)
		defer cancel()
		if err := b.call(cleanup, "assistant", clearTurn, nil); err != nil {
			slog.Warn("could not clear music writer")
		}
	}()
	var view writerView
	if err := b.call(ctx, "assistant", body, &view); err != nil {
		return nil, "music_writer_failed"
	}
	for view.State != nil && *view.State != "" {
		select {
		case <-ctx.Done():
			return nil, "music_writer_failed"
		case <-time.After(400 * time.Millisecond):
		}
		view = writerView{}
		if err := b.call(ctx, "assistant?place=write", nil, &view); err != nil {
			return nil, "music_writer_failed"
		}
	}
	// A completed form has exactly the current brief and its final answer.
	// Never consume the partial draft, a stale response or an interrupted turn.
	if view.State == nil || view.Error != "" || len(view.Messages) != 2 ||
		view.Messages[0].Role != "user" || view.Messages[0].Text != idea || view.Messages[1].Role != "assistant" {
		return nil, "music_writer_failed"
	}
	song, ok := parseSong(view.Messages[1].Text, in.Music.Lyrics)
	in.Prompt, in.Music.Lyrics = song.Caption, song.Lyrics
	if !ok || in.validate() != "" {
		return nil, "music_writer_invalid"
	}
	return &song, ""
}

var (
	songSeparator     = regexp.MustCompile("(?m)^[ \\t]*-{3,}[ \\t]*$")
	markdownFence     = regexp.MustCompile("(?m)^```\\w*$|^#+ *|[ \\t]+$")
	descriptionPrefix = regexp.MustCompile("(?i)^description: *")
	lyricsPrefix      = regexp.MustCompile(`(?i)^lyrics\s*[:：]\s*`)
	blankLines        = regexp.MustCompile("\\n{3,}")
	captionBreak      = regexp.MustCompile("\\s*\\n\\s*")
)

// Match the simple form in song-words.js. Never normalize supplied lyrics.
func parseSong(answer, supplied string) (songText, bool) {
	clean := func(s string) string {
		return strings.TrimSpace(markdownFence.ReplaceAllString(strings.ReplaceAll(s, "**", ""), ""))
	}
	parts := songSeparator.Split(strings.ReplaceAll(answer, "\r\n", "\n"), -1)
	if supplied == "" {
		if len(parts) != 2 {
			return songText{}, false
		}
		supplied = blankLines.ReplaceAllString(lyricsPrefix.ReplaceAllString(clean(parts[1]), ""), "\n\n")
	} else if len(parts) != 1 {
		return songText{}, false
	}
	caption := captionBreak.ReplaceAllString(descriptionPrefix.ReplaceAllString(clean(parts[0]), ""), " ")
	return songText{Caption: caption, Lyrics: supplied}, strings.TrimSpace(supplied) != "" && strings.TrimSpace(caption) != ""
}
