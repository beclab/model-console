package acemusic

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"regexp"
	"strings"
	"time"
)

func (b *Backend) lockUser(user string) func() {
	m := &b.users[sha256.Sum256([]byte(user))[0]%byte(len(b.users))]
	m.Lock()
	return m.Unlock
}

func text(v any) string { s, _ := v.(string); return s }

func list(v any) []any { items, _ := v.([]any); return items }

func webError(w http.ResponseWriter, err error) {
	var status upstreamError
	if !errors.As(err, &status) || status < 400 || status > 599 {
		status = 502
	}
	msg := http.StatusText(int(status))
	if status == 429 {
		w.Header().Set("Retry-After", "5")
		msg = "Music queue is full. Please try again shortly."
		if errors.Is(err, errRetakeBusy) {
			// Use ACE's localized message. The caller cannot pause another user's song.
			msg = "Wait until the song has finished"
		}
	}
	writeJSON(w, int(status), object{errorField: msg})
}

func webResult(w http.ResponseWriter, result any, err error) {
	if err != nil {
		webError(w, err)
		return
	}
	writeJSON(w, 200, result)
}

func webBody(w http.ResponseWriter, r *http.Request) (object, error) {
	var body object
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 2<<20))
	dec.UseNumber()
	err := dec.Decode(&body)
	if err == io.EOF {
		return object{}, nil
	}
	if err != nil || body == nil || dec.Decode(new(any)) != io.EOF {
		return nil, upstreamError(400)
	}
	return body, nil
}

// The Chart rewrites a same-origin browser Origin to the ACE origin.
// Never let a foreign Origin become a trusted loopback write.
func (b *Backend) webHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		users := r.Header.Values("X-BFL-USER")
		if len(users) != 1 || !userPattern.MatchString(users[0]) {
			webError(w, upstreamError(401))
			return
		}
		user := users[0]
		if r.Method != http.MethodGet && r.Method != http.MethodPost {
			webError(w, upstreamError(403))
			return
		}
		if origins := r.Header.Values("Origin"); r.Method == http.MethodPost && len(origins) > 0 && (len(origins) != 1 || origins[0] != b.cfg.URL) {
			webError(w, upstreamError(403))
			return
		}
		path, ok := strings.CutPrefix(r.URL.Path, "/web-api/")
		if !ok || r.URL.RawPath != "" || strings.Contains(path, "..") {
			webError(w, upstreamError(403))
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		b.routeWeb(w, r, user, path)
	})
}

func (b *Backend) routeWeb(w http.ResponseWriter, r *http.Request, user, path string) {
	if r.Method == http.MethodGet {
		if (path == "library" || path == sessionsPath) && b.snapshot().PendingDefaultOwner == user {
			if err := b.moveLegacyDefault(r.Context(), user); err != nil {
				webError(w, err)
				return
			}
		}
		switch path {
		case "info":
			b.webInfo(w, r, user)
			return
		case "startup", "launch", "export/formats", "models/installed", "identity", "service/config", "settings", "desktop", "update", "pictures", "pictures/versions", "assistants", coverAction, "profile", "profile/options", "profile/history":
			b.stream(w, r, path, r.URL.RawQuery)
			return
		case sessionsPath:
			page, err := b.history(r.Context(), user, r.URL.Query())
			webResult(w, page, err)
			return
		}
		if name, ok := strings.CutPrefix(path, "archives/"); ok {
			if a := b.snapshot().Archives[name]; a.User != user || !time.Now().Before(a.Expires) {
				webError(w, upstreamError(404))
				return
			}
			b.stream(w, r, path, "")
			return
		}
	}
	if path == "library" || path == promptsPath {
		b.documents(w, r, user, path)
		return
	}
	if r.Method == http.MethodPost && path == "library/upload" {
		b.upload(w, r, user)
		return
	}
	if r.Method == http.MethodPost && path == "archives" {
		b.archive(w, r, user)
		return
	}
	if r.Method == http.MethodPost && path == sessionsPath {
		b.sessionPost(w, r, user, path, "", createAction)
		return
	}
	if tail, ok := strings.CutPrefix(path, "sessions/"); ok {
		b.session(w, r, user, path, tail)
		return
	}
	webError(w, upstreamError(403))
}

func (b *Backend) documents(w http.ResponseWriter, r *http.Request, user, path string) {
	var body object
	if r.Method == http.MethodPost {
		var err error
		body, err = webBody(w, r)
		if err != nil {
			webError(w, err)
			return
		}
	}
	unlock := b.lockUser(user)
	defer unlock()
	if path == promptsPath {
		result, err := b.prompts(user, body)
		webResult(w, result, err)
		return
	}
	result, err := b.library(r.Context(), user, body)
	webResult(w, result, err)
}

func (b *Backend) session(w http.ResponseWriter, r *http.Request, user, path, tail string) {
	id, action, _ := strings.Cut(tail, "/")
	d := b.snapshot()
	if !idPattern.MatchString(id) || d.Owners[id] != user {
		webError(w, upstreamError(404))
		return
	}
	if r.Method == http.MethodGet {
		switch action {
		case "":
			var out object
			err := b.call(r.Context(), "sessions/"+id, nil, &out)
			mapDefault(out, d.Defaults[user])
			webResult(w, out, err)
			return
		case eventsPath, wavFormat, defaultFormat, "flac", oggFormat, "m4a", "opus", "pcm", coverAction, "visuals", "video", "video/media", "video/edit":
			b.stream(w, r, path, r.URL.RawQuery)
			return
		}
	} else {
		b.sessionPost(w, r, user, path, id, action)
		return
	}
	webError(w, upstreamError(403))
}

func (b *Backend) webInfo(w http.ResponseWriter, r *http.Request, user string) {
	var info object
	if err := b.call(r.Context(), "info", nil, &info); err != nil {
		webError(w, err)
		return
	}
	d := b.snapshot()
	for _, k := range []string{string(running), string(queued)} {
		info[k] = ownedIDs(info[k], d.Owners, user)
	}
	if d.Owners[text(info["current"])] != user {
		info["current"] = nil
	}
	writeJSON(w, 200, info)
}

func ownedIDs(values any, owners map[string]string, user string) []string {
	ids := []string{}
	for _, v := range list(values) {
		if id := text(v); owners[id] == user {
			ids = append(ids, id)
		}
	}
	return ids
}

func (b *Backend) sessionPost(w http.ResponseWriter, r *http.Request, user, path, id, action string) {
	switch action {
	case "metrics", coverAction, "video", "video/media", "video/edit":
		b.stream(w, r, path, r.URL.RawQuery)
		return
	case "pause", "stop", resumeAction, retakeAction, songField, createAction, encodeAction, scoreAction:
	default:
		webError(w, upstreamError(403))
		return
	}
	if action == createAction && id != "" {
		webError(w, upstreamError(403))
		return
	}
	body, err := webBody(w, r)
	if err != nil {
		webError(w, err)
		return
	}
	if action == encodeAction || action == scoreAction {
		b.heavy(w, r, user, path, action, body)
		return
	}
	unlock := b.lockUser(user)
	defer unlock()
	d := b.snapshot()
	if id != "" && d.Owners[id] != user {
		webError(w, upstreamError(404))
		return
	}
	if action != songField && id != "" && d.active(id) {
		webError(w, upstreamError(409))
		return
	}
	if ref, ok := body["reference_id"]; ok && d.Owners[text(ref)] != user {
		webError(w, upstreamError(404))
		return
	}
	if _, ok := body[workspaceField]; action == createAction || ok {
		ws, err := b.workspace(r.Context(), user, body[workspaceField])
		if err != nil {
			webError(w, err)
			return
		}
		body[workspaceField] = ws
	}
	creates := action == createAction || action == retakeAction
	if creates || action == resumeAction {
		body[batchField], body["concurrency"] = 1, 1
		if err = b.reserveWeb(r.Context(), user, action); err != nil {
			webError(w, err)
			return
		}
		defer b.releaseSubmit()
	}
	var out object
	// A browser disconnect must not strand a newly created song without an owner.
	ctx, cancel := context.WithTimeout(b.life, 30*time.Second)
	defer cancel()
	err = b.call(ctx, path, body, &out)
	if err == nil && creates {
		err = b.registerSongs(out, user)
	}
	mapDefault(out, b.snapshot().Defaults[user])
	webResult(w, out, err)
}

func (b *Backend) registerSongs(result object, user string) error {
	ids := append([]any{result["id"]}, list(result[batchField])...)
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.state.clone()
	for _, v := range ids {
		sid := text(v)
		if !idPattern.MatchString(sid) || (d.Owners[sid] != "" && d.Owners[sid] != user) {
			return upstreamError(502)
		}
		d.Owners[sid] = user
	}
	return b.commitLocked(d)
}

func (b *Backend) upload(w http.ResponseWriter, r *http.Request, user string) {
	unlock := b.lockUser(user)
	ws, err := b.defaultWorkspace(r.Context(), user)
	unlock()
	if err != nil {
		webError(w, err)
		return
	}
	req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, b.cfg.URL+"/api/library/upload", http.MaxBytesReader(w, r.Body, 300000000))
	if err != nil {
		webError(w, err)
		return
	}
	req.Header.Set("X-Filename", r.Header.Get("X-Filename"))
	req.Header.Set("X-Workspace", ws)
	req.Header.Set("Content-Type", r.Header.Get("Content-Type"))
	req.ContentLength = r.ContentLength
	resp, err := b.export.Do(req)
	if err != nil {
		webError(w, err)
		return
	}
	defer resp.Body.Close()
	var out object
	if err = readResponse(resp, &out); err == nil {
		err = b.registerSongs(out, user)
	}
	mapDefault(out, ws)
	webResult(w, out, err)
}

var archiveName = regexp.MustCompile(`^archive-[a-fA-F0-9]{32}\.zip$`)

func (b *Backend) archive(w http.ResponseWriter, r *http.Request, user string) {
	body, err := webBody(w, r)
	if err != nil {
		webError(w, err)
		return
	}
	ids := list(body["ids"])
	if len(ids) == 0 {
		webError(w, upstreamError(400))
		return
	}
	d := b.snapshot()
	for _, v := range ids {
		if d.Owners[text(v)] != user {
			webError(w, upstreamError(404))
			return
		}
	}
	var out object
	if err = b.exchange(r.Context(), b.export, "archives", body, &out); err != nil {
		webError(w, err)
		return
	}
	name, ok := strings.CutPrefix(text(out["url"]), "/api/archives/")
	if !ok || !archiveName.MatchString(name) {
		webError(w, upstreamError(502))
		return
	}
	b.mu.Lock()
	d = b.state.clone()
	now := time.Now().UTC()
	b.prune(&d, now)
	d.Archives[name] = archiveReceipt{user, now.Add(archiveTTL)}
	err = b.commitLocked(d)
	b.mu.Unlock()
	webResult(w, out, err)
}

// Only forward media transport headers, never caller identity or credentials.
func (b *Backend) stream(w http.ResponseWriter, r *http.Request, path, query string) {
	addr := b.cfg.URL + "/api/" + path
	if query != "" {
		addr += "?" + query
	}
	req, err := http.NewRequestWithContext(r.Context(), r.Method, addr, r.Body)
	if err != nil {
		webError(w, err)
		return
	}
	req.ContentLength = r.ContentLength
	for _, key := range []string{"Range", "Content-Type", "If-Range"} {
		if v := r.Header.Get(key); v != "" {
			req.Header.Set(key, v)
		}
	}
	resp, err := b.export.Do(req)
	if err != nil {
		webError(w, err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 && resp.StatusCode < 400 {
		webError(w, upstreamError(502))
		return
	}
	for _, key := range []string{"Content-Type", "Content-Length", "Content-Disposition", "Accept-Ranges", "Content-Range", "X-Page-Version"} {
		if v := resp.Header.Get(key); v != "" {
			w.Header().Set(key, v)
		}
	}
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(resp.StatusCode)
	if _, err := io.Copy(w, resp.Body); err != nil {
		panic(http.ErrAbortHandler)
	}
}
