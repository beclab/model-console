package acemusic

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/llm-init/llm-init/internal/moderoutes"
)

var (
	userPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_.-]{0,63}$`)
	idPattern   = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)
	tagLine     = regexp.MustCompile(`^(\[[^\]]+\][\s\p{Z}]*)+$`)
	lineBreak   = regexp.MustCompile("\r\n|[\n\r\v\f\x1c\x1d\x1e\u0085\u2028\u2029]")
	formats     = map[string]string{defaultFormat: "audio/mpeg", wavFormat: "audio/wav", "flac": "audio/flac", oggFormat: "audio/ogg"}
)

type request struct {
	User      string `json:"delegated_user"`
	Model     string `json:"model"`
	Operation string `json:"operation"`
	Prompt    string `json:"prompt"`
	Seed      *int64 `json:"seed"`
	Music     struct {
		Title        string `json:"title"`
		Lyrics       string `json:"lyrics"`
		Instrumental *bool  `json:"instrumental"`
	} `json:"music"`
	Output struct {
		Format   string   `json:"format"`
		Duration *float64 `json:"duration_seconds"`
	} `json:"output"`
}

// Validate both the daemon's options and the text sent to the language
// model. Normalization is only for validation. Send the user's text verbatim.
func (in request) validate() string {
	if in.Operation != "" && in.Operation != "generate" {
		return "Unsupported operation"
	}
	if formats[in.Output.Format] == "" {
		return "Expected wav, mp3, flac or ogg"
	}
	if s := in.Output.Duration; s != nil && (*s < 0.08 || *s > 600) {
		return "duration_seconds must be between 0.08 and 600"
	}
	caption, lyrics := strings.TrimSpace(in.Prompt), strings.TrimSpace(in.Music.Lyrics)
	if utf8.RuneCountInString(caption)+utf8.RuneCountInString(lyrics) > 4096 {
		return "Prompt and lyrics exceed 4096 characters"
	}
	caption = strings.TrimSpace(strings.TrimLeft(caption, "\ufeff"))
	if caption == "" {
		return "A prompt is required"
	}
	lines := lineBreak.Split(strings.TrimLeft(lyrics, "\ufeff"), -1)
	vocal := false
	for i, line := range lines {
		lines[i] = strings.TrimSpace(line)
		text := strings.TrimSpace(strings.Trim(lines[i], "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"))
		if text != "" && !tagLine.MatchString(text) {
			vocal = true
		}
	}
	if flag := in.Music.Instrumental; flag != nil {
		if *flag && lyrics != "" {
			return "Instrumental music cannot include lyrics"
		}
		if !*flag && in.Music.Lyrics != "" && !vocal {
			return "Vocal music requires lyrics"
		}
	}
	normalized := "[Instrumental]"
	if vocal {
		normalized = strings.Join(lines, "\n")
	}
	if utf8.RuneCountInString("# Caption\n"+caption+"\n\n# Lyric\n"+normalized+"\n") > 4096 {
		return "Prompt and lyrics exceed 4096 characters with headings"
	}
	return ""
}

func (in request) payload(workspace string) object {
	// ACE publishes preview PCM to the owner's library while the API job runs.
	body := object{"caption": in.Prompt, lyricsField: in.Music.Lyrics, workspaceField: workspace, batchField: 1, "concurrency": 1, "streaming": true}
	if in.Seed != nil {
		body["seed"] = *in.Seed
	}
	if in.Output.Duration != nil {
		body["duration"] = *in.Output.Duration
	}
	return body
}

func apiError(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, object{errorField: object{"code": code, "message": msg}})
}

func reply(w http.ResponseWriter, status int, j job) {
	phase := j.Phase
	if !j.terminal() && phase != queued {
		phase = inProgress
	}
	result := object{"id": j.ID, statusField: phase}
	if j.Phase == completed {
		if j.Song != nil {
			result["effective_prompt"] = j.Song.Caption
			result["effective_lyrics"] = j.Song.Lyrics
		}
		output := object{"id": j.ID, "content_type": formats[j.Format]}
		if j.Seconds > 0 {
			output["duration_seconds"] = j.Seconds
			result["usage"] = object{secondsField: j.Seconds}
		}
		result["outputs"] = []object{output}
	}
	if j.Code != "" {
		message := "Music generation failed"
		switch j.Code {
		case "music_writer_unavailable":
			message = "ACE Music's built-in 9B writer is unavailable"
		case "music_writer_timeout":
			message = "ACE Music timed out preparing the song"
		case "music_writer_invalid":
			message = "ACE Music returned an invalid description or lyrics"
		case "music_writer_failed":
			message = "ACE Music could not prepare the song"
		case submissionUnknown:
			message = "Submission outcome unknown. Check the library before retrying with a new key."
		}
		result[errorField] = object{"code": j.Code, "message": message}
	}
	writeJSON(w, status, result)
}

// RegisterMediaRoutes is mounted only on the Router-facing listener.
func (b *Backend) RegisterMediaRoutes(mux *http.ServeMux) {
	for path, handler := range map[string]http.HandlerFunc{
		"POST " + moderoutes.PathMediaGenerations:  b.create,
		"GET " + moderoutes.PathMediaGeneration:    b.lookup,
		"DELETE " + moderoutes.PathMediaGeneration: b.lookup,
		"GET " + moderoutes.PathMediaContent:       b.lookup,
	} {
		mux.HandleFunc(path, func(w http.ResponseWriter, r *http.Request) {
			if callers := r.Header.Values("X-Caller-Appid"); len(callers) != 1 || callers[0] != "f3395cd5" {
				apiError(w, 403, "forbidden", "Router caller required")
				return
			}
			handler(w, r)
		})
	}
}

func (b *Backend) create(w http.ResponseWriter, r *http.Request) {
	var in request
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
	dec.DisallowUnknownFields()
	if dec.Decode(&in) != nil || dec.Decode(new(any)) != io.EOF {
		apiError(w, 400, "invalid_request", "Invalid generation request")
		return
	}
	if !userPattern.MatchString(in.User) {
		apiError(w, 401, "user_identity_required", "Invalid delegated user")
		return
	}
	if in.Model != "" && in.Model != b.name {
		apiError(w, 404, "model_not_found", "Model is unavailable")
		return
	}
	if in.Output.Format == "" {
		in.Output.Format = defaultFormat
	}
	if msg := in.validate(); msg != "" {
		apiError(w, 400, "invalid_params", msg)
		return
	}
	keys := r.Header.Values("Idempotency-Key")
	key, fp := "", ""
	if len(keys) > 0 {
		if len(keys) != 1 || len(keys[0]) == 0 || len(keys[0]) > 255 {
			apiError(w, 400, "invalid_request", "Invalid idempotency key")
			return
		}
		key = fmt.Sprintf("%x", sha256.Sum256([]byte(in.User+"\x00"+keys[0])))
		raw, _ := json.Marshal(in)
		fp = fmt.Sprintf("%x", sha256.Sum256(raw))
		if d := b.snapshot(); b.hasReceipt(d, key) {
			b.replay(w, r, d, key, fp)
			return
		}
	}
	info, err := b.lockAdmission(r.Context())
	if err != nil {
		apiError(w, 503, "model_not_ready", "Music service is starting")
		return
	}
	d := b.state
	if b.hasReceipt(d, key) {
		b.mu.Unlock()
		b.replay(w, r, d, key, fp)
		return
	}
	_, _, n := d.queue()
	if n >= b.cfg.MaxQueued || b.pendingLocked(info, in.User) >= b.cfg.MaxPerUser {
		b.mu.Unlock()
		w.Header().Set("Retry-After", "5")
		apiError(w, 429, "queue_full", "Music queue is full")
		return
	}
	j := job{ID: newID(), User: in.User, Format: in.Output.Format, Created: time.Now().UTC(), Phase: queued, Input: &in}
	d = d.clone()
	b.prune(&d, j.Created)
	d.Jobs[j.ID] = j
	if key != "" {
		d.Keys[key] = receipt{j.ID, fp, j.Created}
	}
	err = b.commitLocked(d)
	b.mu.Unlock()
	if err != nil {
		apiError(w, 503, "storage_error", "Cannot persist generation")
		return
	}
	b.notify()
	reply(w, 202, j)
}

// lockAdmission returns with mu held on success. Retry a stale sample if
// a web submission finished between reading ACE and checking the user limit.
func (b *Backend) lockAdmission(ctx context.Context) (engineInfo, error) {
	for {
		b.mu.Lock()
		epoch := b.webEpoch
		b.mu.Unlock()
		info, err := b.info(ctx)
		if err != nil || info.Readiness != aceReady {
			return info, upstreamError(503)
		}
		b.mu.Lock()
		if b.webEpoch == epoch {
			return info, nil
		}
		b.mu.Unlock()
	}
}

func (b *Backend) hasReceipt(d database, key string) bool {
	rec, ok := d.Keys[key]
	return ok && time.Since(rec.Created) < b.cfg.IdempotencyTTL
}

func (b *Backend) replay(w http.ResponseWriter, r *http.Request, d database, key, fp string) {
	rec := d.Keys[key]
	if rec.Fingerprint != fp {
		apiError(w, 409, "idempotency_mismatch", "Key was used for another request")
		return
	}
	j := d.Jobs[rec.ID]
	if !j.terminal() {
		b.reconcile(r.Context(), j.ID)
		j = b.snapshot().Jobs[j.ID]
	}
	reply(w, 202, j)
}

func (b *Backend) lookup(w http.ResponseWriter, r *http.Request) {
	q, err := url.ParseQuery(r.URL.RawQuery)
	users := q["delegated_user"]
	if err != nil || len(users) != 1 || !userPattern.MatchString(users[0]) {
		apiError(w, 401, "user_identity_required", "Invalid delegated user")
		return
	}
	d, id := b.snapshot(), r.PathValue("id")
	if strings.HasSuffix(r.URL.Path, "/content") {
		a, ok := d.Downloads[id]
		if !ok || a.User != users[0] || len(q["output_id"]) > 1 || (q.Get("output_id") != "" && q.Get("output_id") != id) {
			apiError(w, 404, "media_content_unavailable", "Audio unavailable")
			return
		}
		b.stream(w, r, "sessions/"+a.Session+"/"+a.Format, "")
		return
	}
	j, ok := d.Jobs[id]
	if !ok || j.User != users[0] {
		apiError(w, 404, "generation_not_found", "Generation unavailable")
		return
	}
	if r.Method == http.MethodDelete {
		b.cancelJob(w, r, j.ID)
		return
	}
	if !j.terminal() {
		b.reconcile(r.Context(), id)
		j = b.snapshot().Jobs[id]
	}
	reply(w, 200, j)
}

func (b *Backend) cancelJob(w http.ResponseWriter, r *http.Request, id string) {
	b.mu.Lock()
	d := b.state.clone()
	j := d.Jobs[id]
	if !j.terminal() && !j.Cancel {
		j.Cancel = true
		switch j.Phase {
		case queued, prepared:
			j.finish(canceled, "")
		case running:
			j.Phase = stopping
		}
		d.Jobs[id] = j
		if err := b.commitLocked(d); err != nil {
			b.mu.Unlock()
			apiError(w, 503, "storage_error", "Cannot persist cancellation")
			return
		}
		if j.Phase == writing && b.cancelWriter != nil {
			b.cancelWriter()
		}
	}
	b.mu.Unlock()
	b.notify()
	ctx, cancel := context.WithTimeout(r.Context(), 8*time.Second)
	defer cancel()
	for !j.terminal() {
		b.reconcile(ctx, id)
		j = b.snapshot().Jobs[id]
		if j.terminal() {
			break
		}
		select {
		case <-ctx.Done():
			reply(w, 202, j)
			return
		case <-time.After(150 * time.Millisecond):
		}
	}
	reply(w, 200, j)
}
