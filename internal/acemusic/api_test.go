package acemusic

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/llm-init/llm-init/internal/config"
)

const (
	generations = "/v1/generations"
	createBody  = `{"delegated_user":"alice","prompt":"a calm piano","music":{"title":"Piano","lyrics":"  [Verse]\nRiver\n "},"output":{"duration_seconds":300,"format":"wav"},"seed":0}`
)

func fixture(t *testing.T, h http.HandlerFunc) *Backend {
	t.Helper()
	upstream := httptest.NewServer(h)
	t.Cleanup(upstream.Close)
	b := New(config.ACEMusicOptions{URL: upstream.URL, MaxQueued: 8, MaxPerUser: 3, MaxWebGPUOps: 1, IdempotencyTTL: 168 * time.Hour}, "music", t.TempDir())
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	b.life = context.Background()
	b.started.Store(true)
	return b
}
func api(b *Backend) http.Handler {
	mux := http.NewServeMux()
	b.RegisterMediaRoutes(mux)
	return mux
}
func perform(h http.Handler, method, path, body, key, user string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	if key != "" {
		r.Header.Set("Idempotency-Key", key)
	}
	if user != "" {
		r.Header.Set("X-BFL-USER", user)
	} else {
		r.Header.Set("X-Caller-Appid", "f3395cd5")
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	return w
}
func check(t *testing.T, w *httptest.ResponseRecorder, status int) object {
	t.Helper()
	if w.Code != status {
		t.Fatalf("want %d got %d %s", status, w.Code, w.Body.String())
	}
	var out object
	if strings.HasPrefix(w.Header().Get("Content-Type"), "application/json") {
		if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
			t.Fatal(err)
		}
	}
	return out
}
func create(t *testing.T, b *Backend) job {
	t.Helper()
	j := check(t, perform(api(b), "POST", generations, createBody, "key", ""), 202)
	return b.snapshot().Jobs[text(j["id"])]
}
func decode(r *http.Request) object {
	var body object
	_ = json.NewDecoder(r.Body).Decode(&body)
	return body
}
func ready(w http.ResponseWriter) {
	writeJSON(w, 200, object{"readiness": "ready", "queued": []string{}, "running": []string{}})
}
func setupWorkspace(w http.ResponseWriter) {
	writeJSON(w, 200, object{"workspaces": []object{{"id": "default"}, {"id": "mine"}}, "playlists": []object{}})
}

func TestValidateLyricsAndDuration(t *testing.T) {
	for _, tc := range []struct {
		prompt, lyrics, flag string
		ok                   bool
	}{
		{" ", "hello", "null", false}, {"p", strings.Repeat("你", 4123), "null", false},
		{strings.Repeat("歌", 4064), "", "null", false}, {strings.Repeat("a", 4060), "", "true", true},
		{"p", "\u200f[Verse]\u200f\r\n [*]", "false", false}, {"p", "\ufeff[Verse]\r\n雨", "false", true},
		{"p", "[Verse]\u3000[Chorus]", "false", false}, {"p", "[Verse]\u00a0[*]", "false", false},
		{"p", "[Verse]\u3000雨", "false", true},
		{"p", "lyrics", "true", false}, {"p", "", "false", true}, {"p", "  ", "false", false}, {"p", "", "null", true},
	} {
		in := request{Prompt: tc.prompt}
		in.Output.Format = "wav"
		in.Music.Lyrics = tc.lyrics
		_ = json.Unmarshal([]byte(tc.flag), &in.Music.Instrumental)
		if ok := in.validate() == ""; ok != tc.ok {
			t.Errorf("prompt length %d, flag %s: %s", len(tc.prompt), tc.flag, in.validate())
		}
	}
}

func TestProbeAndRouterGuard(t *testing.T) {
	var state atomic.Value
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/info" {
			t.Error(r.URL)
		}
		writeJSON(w, 200, state.Load())
	})
	for _, s := range []string{"cold", "warming", "ready", "busy", "failed"} {
		state.Store(object{"readiness": s, "busy": false})
		if b.Probe(context.Background()) != (s == "ready") {
			t.Error(s)
		}
	}
	state.Store(object{"readiness": "ready", "busy": true})
	if !b.Probe(context.Background()) {
		t.Fatal("busy should be ready")
	}
	h := api(b)
	check(t, perform(h, "POST", generations, createBody, "", "alice"), 403)
	check(t, perform(h, "GET", generations+"/id?delegated_user=alice&delegated_user=bob", "", "", ""), 401)
	check(t, perform(h, "GET", "/web-api/info", "", "", ""), 404)
	for _, body := range []string{`{}`, `{"prompt":"a","delegated_user":"../alice"}`} {
		check(t, perform(h, "POST", generations, body, "", ""), 401)
	}
	for _, body := range []string{strings.Replace(createBody, "300", "601", 1), strings.Replace(createBody, "wav", "x", 1), createBody + "{}", strings.Replace(createBody, "seed", "unexpected", 1)} {
		check(t, perform(h, "POST", generations, body, "", ""), 400)
	}
}

func TestConcurrentIdempotencyCapacityAndQueuedCancel(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) { ready(w) })
	h := api(b)
	results := make(chan *httptest.ResponseRecorder, 12)
	for range cap(results) {
		go func() { results <- perform(h, "POST", generations, createBody, "key", "") }()
	}
	var id string
	for range cap(results) {
		out := check(t, <-results, 202)
		if id != "" && id != out["id"] {
			t.Fatal("duplicate receipt")
		}
		id = text(out["id"])
	}
	if id == "" || len(b.state.Jobs) != 1 {
		t.Fatal("duplicate jobs")
	}
	check(t, perform(h, "POST", generations, strings.Replace(createBody, "calm", "loud", 1), "key", ""), 409)
	for range 2 {
		check(t, perform(h, "POST", generations, createBody, "", ""), 202)
	}
	check(t, perform(h, "POST", generations, createBody, "", ""), 429)
	b.cfg.MaxQueued = 3
	check(t, perform(h, "POST", generations, strings.Replace(createBody, "alice", "bob", 1), "key", ""), 429)
	check(t, perform(h, "DELETE", generations+"/"+id+"?delegated_user=bob", "", "", ""), 404)
	out := check(t, perform(h, "DELETE", generations+"/"+id+"?delegated_user=alice", "", "", ""), 200)
	if out["status"] != "canceled" || out["id"] != id || out["usage"] != nil {
		t.Fatal(out)
	}
	if j := create(t, b); j.Phase != canceled {
		t.Fatal(j)
	}
}

func TestCompletionEventsDeletionAndRestart(t *testing.T) {
	var pages, submits, deletes atomic.Int32
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/library":
			if decode(r)["action"] == "delete_song" && deletes.Add(1) == 1 {
				w.WriteHeader(400)
				return
			}
			setupWorkspace(w)
		case "/api/sessions":
			submits.Add(1)
			body := decode(r)
			if body["workspace"] != "mine" || body["lyrics"] != "  [Verse]\nRiver\n " || body["batch"] != 1.0 || body["seed"] != 0.0 || body["concurrency"] != 1.0 || body["streaming"] != true {
				t.Errorf("wrong submission: %v", body)
			}
			writeJSON(w, 200, object{"id": "s", "batch": []string{"s"}})
		case "/api/sessions/s/song":
			if decode(r)["title"] != "Piano" {
				t.Error("missing title")
			}
			writeJSON(w, 200, object{})
		case "/api/sessions/s":
			writeJSON(w, 200, object{"status": "complete"})
		case "/api/sessions/s/events":
			pages.Add(1)
			since, _ := strconv.Atoi(r.URL.Query().Get("since"))
			events := []object{}
			for i := since + 1; i <= min(6271, since+256); i++ {
				event := object{"seq": i, "event": "audio", "end": i}
				if i == 6271 {
					event = object{"seq": i, "event": "status", "status": "complete", "samples": 14378880}
				}
				events = append(events, event)
			}
			writeJSON(w, 200, object{"events": events})
		case "/api/sessions/s/pcm":
			if r.URL.RawQuery != "start=0&end=1&mix=preview" {
				t.Errorf("wrong preview range: %s", r.URL)
			}
			_, _ = io.WriteString(w, "preview")
		case "/api/sessions/s/wav":
			if r.Header.Get("X-Caller-Appid") != "" || r.URL.RawQuery != "" {
				t.Error("forwarded caller data")
			}
			w.Header().Set("Content-Length", "5")
			w.Header().Set("Content-Type", "audio/wav")
			_, _ = io.WriteString(w, "audio")
		default:
			t.Errorf("unexpected %s", r.URL)
		}
	})
	j := create(t, b)
	b.dispatch(context.Background(), j)
	path := generations + "/" + j.ID
	h := api(b)
	check(t, perform(h, "GET", path+"?delegated_user=bob", "", "", ""), 404)
	const preview = "/web-api/sessions/s/pcm?start=0&end=1&mix=preview"
	check(t, perform(b.webHandler(), "GET", preview, "", "", "bob"), 404)
	if p := perform(b.webHandler(), "GET", preview, "", "", "alice"); p.Code != 200 || p.Body.String() != "preview" {
		t.Fatalf("owner preview: %d %s", p.Code, p.Body)
	}
	check(t, perform(b.webHandler(), "POST", "/web-api/sessions/s/retake", "{}", "", "alice"), 409)
	// Cancellation loses a race against completion.
	result := check(t, perform(h, "DELETE", path+"?delegated_user=alice", "", "", ""), 200)
	if result["status"] != "completed" || result["usage"].(object)["seconds"] != 299.56 || list(result["outputs"])[0].(object)["duration_seconds"] != 299.56 || pages.Load() != 25 {
		t.Fatal(result, pages.Load())
	}
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	download := path + "/content?delegated_user=alice&output_id=" + j.ID
	check(t, perform(h, "GET", download+"x", "", "", ""), 404)
	check(t, perform(h, "GET", strings.Replace(download, "alice", "bob", 1), "", "", ""), 404)
	del := func() *httptest.ResponseRecorder {
		return perform(b.webHandler(), "POST", "/web-api/library", `{"action":"delete_song","id":"s"}`, "", "alice")
	}
	check(t, del(), 400)
	resp := perform(h, "GET", download, "", "", "")
	if resp.Code != 200 || resp.Body.String() != "audio" || resp.Header().Get("Content-Length") != "5" {
		t.Fatal(resp)
	}
	check(t, del(), 200)
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	check(t, perform(h, "GET", download, "", "", ""), 404)
	if replay := create(t, b); replay.ID != j.ID || !replay.Deleted || replay.Seconds != 299.56 || submits.Load() != 1 {
		t.Fatal(replay)
	}
}

func TestCancelWhileDispatching(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	defer once.Do(func() { close(release) })
	var stopped atomic.Bool
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/library":
			setupWorkspace(w)
		case "/api/sessions":
			close(entered)
			<-release
			writeJSON(w, 200, object{"id": "s"})
		case "/api/sessions/s/stop":
			stopped.Store(true)
			writeJSON(w, 200, object{"status": "running"})
		case "/api/sessions/s":
			if stopped.Load() {
				writeJSON(w, 200, object{"status": "stopped"})
			} else {
				writeJSON(w, 200, object{"status": "running"})
			}
		default:
			writeJSON(w, 200, object{})
		}
	})
	j := create(t, b)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() { defer close(done); b.worker(ctx) }()
	select {
	case <-entered:
	case <-time.After(2 * time.Second):
		t.Fatal("dispatch never started")
	}
	h := api(b)
	path := generations + "/" + j.ID + "?delegated_user=alice"
	result := make(chan *httptest.ResponseRecorder, 1)
	go func() { result <- perform(h, "DELETE", path, "", "", "") }()
	for deadline := time.Now().Add(time.Second); !b.snapshot().Jobs[j.ID].Cancel; {
		if time.Now().After(deadline) {
			t.Fatal("cancel not recorded")
		}
		time.Sleep(time.Millisecond)
	}
	once.Do(func() { close(release) })
	for range 4 {
		check(t, perform(h, "GET", path, "", "", ""), 200)
	}
	out := check(t, <-result, 200)
	if out["status"] != "canceled" || !stopped.Load() {
		t.Fatal(out)
	}
	cancel()
	<-done
}

func TestCancelPauseAndTimeout(t *testing.T) {
	var status atomic.Value
	status.Store("paused")
	var stops atomic.Int32
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/sessions/s/stop":
			stops.Add(1)
			status.Store("stopped")
			writeJSON(w, 200, object{})
		default:
			writeJSON(w, 200, object{"status": status.Load()})
		}
	})
	b.state.Jobs["j"] = job{ID: "j", User: "alice", Session: "s", Phase: running}
	r := httptest.NewRequest("DELETE", generations+"/j?delegated_user=alice", nil)
	ctx, cancel := context.WithTimeout(r.Context(), 50*time.Millisecond)
	defer cancel()
	r.Header.Set("X-Caller-Appid", "f3395cd5")
	w := httptest.NewRecorder()
	api(b).ServeHTTP(w, r.WithContext(ctx))
	out := check(t, w, 202)
	if out["status"] != "in_progress" || out["id"] != "j" || stops.Load() != 0 {
		t.Fatal(out)
	}
	b.suspect["j"] = observation{acePaused, time.Now().Add(-3 * time.Second)}
	b.reconcile(context.Background(), "j")
	if stops.Load() != 1 || b.state.Jobs["j"].terminal() {
		t.Fatal("stop response must not settle cancellation")
	}
	b.reconcile(context.Background(), "j")
	if b.state.Jobs["j"].Phase != canceled {
		t.Fatal(b.state.Jobs["j"])
	}
}

func TestRecoveryAndExpiry(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) { ready(w) })
	d := b.state.clone()
	now := time.Now()
	for i, p := range []phase{queued, dispatching, completed, completed} {
		id := fmt.Sprint(i)
		j := job{ID: id, Phase: p, User: "alice"}
		if p == completed {
			then := now.Add(-8 * 24 * time.Hour)
			j.Settled = &then
			d.Downloads[id] = artifact{"alice", "s", "wav"}
		}
		d.Jobs[id] = j
	}
	d.Keys["pin"] = receipt{ID: "2", Created: now}
	d.Keys["expired"] = receipt{ID: "3", Created: now.Add(-8 * 24 * time.Hour)}
	if err := b.commitLocked(d); err != nil {
		t.Fatal(err)
	}
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	d = b.state
	if d.Jobs["0"].Code != "generation_interrupted" || d.Jobs["1"].Code != "submission_unknown" || d.Jobs["2"].ID == "" || d.Jobs["3"].ID != "" || len(d.Downloads) != 2 || len(d.Keys) != 1 {
		t.Fatal(d)
	}
}
