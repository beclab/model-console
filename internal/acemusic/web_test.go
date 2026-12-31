package acemusic

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func web(t *testing.T, b *Backend, user, path, body string, status int) object {
	t.Helper()
	method := "GET"
	if body != "" {
		method = "POST"
	}
	return check(t, perform(b.webHandler(), method, "/web-api/"+path, body, "", user), status)
}
func seedLibrary(b *Backend) {
	for _, user := range []string{"alice", "bob"} {
		ws := "ws_" + user
		b.state.Workspaces[ws] = user
		b.state.Defaults[user] = ws
		b.state.Playlists["pl_"+user] = user
		b.state.Owners["s_"+user] = user
	}
}

func TestRetakeBusy(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w) // Another song can start after admission.
		case "/api/sessions/s_alice/retake":
			if decode(r)["seconds"] == -1.0 {
				writeJSON(w, 400, object{errorField: "invalid cut"})
				return
			}
			writeJSON(w, 400, object{errorField: "Pause the running version first"})
		default:
			t.Errorf("unexpected request: %s", r.URL)
		}
	})
	seedLibrary(b)
	const path = "sessions/s_alice/retake"
	web(t, b, "bob", path, "{}", 404)
	w := perform(b.webHandler(), "POST", "/web-api/"+path, "{}", "", "alice")
	if got := check(t, w, 429); got[errorField] != "Wait until the song has finished" || w.Header().Get("Retry-After") != "5" {
		t.Fatal(got, w.Header())
	}
	web(t, b, "alice", path, `{"seconds":-1}`, 400)
}

func TestWebWorkspaceHistoryAndIsolation(t *testing.T) {
	var moved atomic.Bool
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/library":
			if r.Method == "POST" {
				body := decode(r)
				if body["action"] != "delete_workspace" || body["id"] != "extra" || !moved.Load() {
					t.Error("workspace removed before migration", body)
				}
			}
			writeJSON(w, 200, object{
				"workspaces": []object{{"id": "default"}, {"id": "ws_bob"}, {"id": "ws_alice"}},
				"playlists":  []object{{"id": "pl_alice", "songs": []string{"s_alice", "s_bob"}}, {"id": "pl_bob"}},
			})
		case "/api/info":
			writeJSON(w, 200, object{"readiness": "ready", "current": "s_bob", "busy": true, "running": []string{"s_bob"}, "queued": []string{"s_alice", "s_bob"}})
		case "/api/sessions":
			if r.URL.Query().Get("workspace") == "extra" {
				writeJSON(w, 200, object{"sessions": []object{{"id": "s_alice", "workspace": "extra"}}})
				return
			}
			offset, _ := strconv.Atoi(r.URL.Query().Get("offset"))
			rows := []object{}
			for i := offset; i < min(offset+20, 42); i++ {
				user := "alice"
				if i%2 == 1 {
					user = "bob"
				}
				rows = append(rows, object{"id": fmt.Sprint(i), "workspace": "ws_" + user})
			}
			writeJSON(w, 200, object{"sessions": rows, "more": offset+20 < 42})
		case "/api/sessions/s_alice/song":
			body := decode(r)
			if body["workspace"] == "ws_alice" {
				moved.Store(true)
			} else if _, ok := body["workspace"]; ok || body["rating"] != 1.0 {
				t.Error(body)
			}
			writeJSON(w, 200, object{"workspace": "ws_alice"})
		default:
			t.Error("unexpected upstream request", r.URL)
			w.WriteHeader(400)
		}
	})
	seedLibrary(b)
	b.state.Workspaces["extra"] = "alice"
	for i := 0; i < 42; i += 2 {
		b.state.Owners[fmt.Sprint(i)] = "alice"
		b.state.Owners[fmt.Sprint(i+1)] = "bob"
	}
	for _, payload := range []string{
		`{"action":"add_song","id":"pl_alice","song":"s_bob"}`,
		`{"action":"remove_song","id":"pl_bob","song":"s_alice"}`,
		`{"action":"delete_song","id":"s_bob"}`,
		`{"action":"delete_workspace","id":"ws_bob"}`,
	} {
		web(t, b, "alice", "library", payload, 404)
	}
	web(t, b, "alice", "library", `{"action":"delete_workspace","id":"default"}`, 403)
	web(t, b, "alice", "library", `{"action":"delete_workspace","id":"ws_alice"}`, 403)
	web(t, b, "alice", "sessions/s_alice/song", `{"rating":1}`, 200)
	web(t, b, "alice", "sessions/s_alice/song", `{"workspace":"ws_bob"}`, 404)
	web(t, b, "alice", "sessions?workspace=ws_bob", "", 404)
	web(t, b, "alice", "sessions?playlist=pl_bob", "", 404)
	web(t, b, "alice", "sessions/s_bob/mp3", "", 404)
	web(t, b, "alice", "sessions/s_bob/retake", "{}", 404)
	web(t, b, "alice", "sessions", `{"reference_id":"s_bob"}`, 404)
	web(t, b, "alice", "archives", `{"ids":["s_alice","s_bob"]}`, 404)
	web(t, b, "alice", "sessions/s_alice/pictures", "{}", 403)
	web(t, b, "alice", "settings", "{}", 403)
	web(t, b, "alice", "shutdown", "{}", 403)
	web(t, b, "alice", "sessions/s_alice/stems", "{}", 403)
	web(t, b, "../alice", "library", "", 401)
	out := web(t, b, "alice", "library", `{"action":"delete_workspace","id":"extra"}`, 200)
	if b.state.Workspaces["extra"] != "" || !moved.Load() {
		t.Fatal("missing migration")
	}
	if list(out["workspaces"])[0].(object)["id"] != "default" {
		t.Fatal(out)
	}
	for _, result := range []object{out, web(t, b, "alice", "library", "", 200), web(t, b, "alice", "info", "", 200)} {
		raw, _ := json.Marshal(result)
		if strings.Contains(string(raw), "bob") {
			t.Fatalf("leaked another user: %s", raw)
		}
	}
	for i, n := range []int{20, 1} {
		out = web(t, b, "alice", fmt.Sprintf("sessions?workspace=default&offset=%d", i*20), "", 200)
		rows := list(out["sessions"])
		if out["more"] != (i == 0) || len(rows) != n {
			t.Fatal(out)
		}
		for k, v := range rows {
			row := v.(object)
			if row["workspace"] != "default" || row["id"] != fmt.Sprint(2*(i*20+k)) {
				t.Error(row)
			}
		}
	}
}

func TestWebCreatesAndPrompts(t *testing.T) {
	archive := "archive-" + strings.Repeat("e", 32) + ".zip"
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/sessions":
			body := decode(r)
			if body["concurrency"] != 1.0 || body["batch"] != 1.0 || body["workspace"] != "ws_alice" {
				t.Error(body)
			}
			writeJSON(w, 200, object{"id": "created", "batch": []string{"created"}, "song": object{"workspace": "ws_alice"}})
		case "/api/sessions/created/retake":
			writeJSON(w, 200, object{"id": "retaken", "song": object{"workspace": "ws_alice"}})
		case "/api/library/upload":
			if r.Header.Get("X-Workspace") != "ws_alice" {
				t.Error(r.Header)
			}
			writeJSON(w, 200, object{"id": "uploaded"})
		case "/api/archives":
			writeJSON(w, 200, object{"url": "/api/archives/" + archive})
		case "/api/archives/" + archive:
			w.WriteHeader(200)
		default:
			t.Error("unexpected path", r.URL)
		}
	})
	seedLibrary(b)
	h := b.webHandler()
	r := httptest.NewRequest("POST", "/web-api/sessions", nil)
	r.Header.Set("X-BFL-USER", "alice")
	r.Header.Set("Origin", "https://foreign.invalid")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, r)
	check(t, w, 403)
	out := web(t, b, "alice", "sessions", `{"concurrency":3,"batch":4,"workspace":"default"}`, 200)
	if out["song"].(object)["workspace"] != "default" {
		t.Fatal(out)
	}
	web(t, b, "alice", "sessions/created/retake", "{}", 200)
	web(t, b, "alice", "library/upload", "raw-test", 200)
	b.state.Archives["expired"] = archiveReceipt{"alice", time.Now().Add(-time.Second)}
	web(t, b, "alice", "archives/expired", "", 404)
	web(t, b, "alice", "archives", `{"ids":["created","uploaded","retaken"]}`, 200)
	if _, ok := b.snapshot().Archives["expired"]; ok {
		t.Fatal("expired archive owner retained")
	}
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	web(t, b, "alice", "archives/"+archive, "", 200)
	web(t, b, "bob", "archives/"+archive, "", 404)
	for _, id := range []string{"created", "retaken", "uploaded"} {
		web(t, b, "bob", "sessions/"+id, "", 404)
	}
	prompt := web(t, b, "alice", "prompts", `{"action":"save","caption":"Early morning"}`, 200)
	id := text(prompt["id"])
	if id == "" || len(list(web(t, b, "bob", "prompts", "", 200)["prompts"])) > 0 {
		t.Fatal(prompt)
	}
	update := fmt.Sprintf(`{"action":"update","id":"%s","caption":"After dark"}`, id)
	web(t, b, "bob", "prompts", update, 404)
	web(t, b, "alice", "prompts", update, 200)
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	if list(web(t, b, "alice", "prompts", "", 200)["prompts"])[0].(object)["caption"] != "After dark" {
		t.Fatal("prompt not persisted")
	}
	web(t, b, "alice", "prompts", fmt.Sprintf(`{"action":"delete","id":"%s"}`, id), 200)
	if len(list(web(t, b, "alice", "prompts", "", 200)["prompts"])) != 0 {
		t.Fatal("delete failed")
	}
}

func TestLegacyArchiveExpires(t *testing.T) {
	d := newDB()
	now := time.Now()
	if err := json.Unmarshal([]byte(`{"Archives":{"old.zip":"alice"}}`), &d); err != nil {
		t.Fatal(err)
	}
	entry := d.Archives["old.zip"]
	if entry.User != "alice" || entry.Expires.Before(now.Add(time.Hour)) || entry.Expires.After(time.Now().Add(time.Hour)) {
		t.Fatal(entry)
	}
	b := Backend{}
	b.prune(&d, entry.Expires)
	if len(d.Archives) != 0 {
		t.Fatal(d.Archives)
	}
}

func TestGPUAdmissionAndDisconnect(t *testing.T) {
	for _, action := range []string{"score", "encode"} {
		t.Run(action, func(t *testing.T) {
			var busy atomic.Bool
			entered, release := make(chan struct{}), make(chan struct{})
			var once sync.Once
			defer once.Do(func() { close(release) })
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					writeJSON(w, 200, object{"readiness": "ready", "busy": busy.Load()})
				case "/api/sessions/s_alice/" + action:
					close(entered)
					select {
					case <-release:
					case <-r.Context().Done():
						t.Error("released before ACE finished")
					}
					writeJSON(w, 200, object{})
				case "/api/sessions":
					writeJSON(w, 200, object{"id": "api"})
				case "/api/sessions/api/song":
					writeJSON(w, 200, object{})
				default:
					t.Error(r.URL)
				}
			})
			seedLibrary(b)
			busy.Store(true)
			web(t, b, "alice", "sessions/s_alice/score", "{}", 429)
			busy.Store(false)
			ctx, cancel := context.WithCancel(context.Background())
			r := httptest.NewRequest("POST", "/web-api/sessions/s_alice/"+action, strings.NewReader("{}")).WithContext(ctx)
			r.Header.Set("X-BFL-USER", "alice")
			done := make(chan struct{})
			go func() { defer close(done); b.webHandler().ServeHTTP(httptest.NewRecorder(), r) }()
			select {
			case <-entered:
			case <-time.After(2 * time.Second):
				cancel()
				t.Fatal("operation not started")
			}
			cancel()
			web(t, b, "bob", "sessions/s_bob/score", "{}", 429)
			web(t, b, "bob", "sessions/s_bob/encode", "{}", 429)
			if action == "score" {
				for _, path := range []string{"sessions", "sessions/s_bob/resume", "sessions/s_bob/retake"} {
					web(t, b, "bob", path, "{}", 429)
				}
			}
			j := create(t, b)
			b.dispatch(context.Background(), j)
			if b.snapshot().Jobs[j.ID].Phase != queued || !time.Now().Before(b.snapshot().Cooldown) {
				t.Fatal("lost GPU reservation")
			}
			once.Do(func() { close(release) })
			<-done
			web(t, b, "bob", "sessions/s_bob/encode", "{}", 429)
			b.dispatch(context.Background(), j)
			if b.snapshot().Jobs[j.ID].Phase != running {
				t.Fatal("web operation starved API queue")
			}
		})
	}
}

func TestYieldWindowConsumedOnce(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/sessions/s":
			writeJSON(w, 200, object{"status": "complete"})
		case "/api/sessions/s/events":
			writeJSON(w, 200, object{"events": []object{{"event": "audio", "end": 48000}}})
		case "/api/sessions/s_bob/encode":
			writeJSON(w, 200, object{})
		default:
			t.Error(r.URL)
		}
	})
	seedLibrary(b)
	j := create(t, b)
	b.state.Jobs["active"] = job{ID: "active", Session: "s", Phase: running, User: "alice", Format: "wav"}
	b.reconcile(context.Background(), "active")
	if !time.Now().Before(b.yieldUntil) || b.state.Jobs["active"].Seconds != 1 {
		t.Fatal("missing yield or audio fallback")
	}
	b.dispatch(context.Background(), j)
	web(t, b, "bob", "sessions/s_bob/encode", "{}", 200)
	web(t, b, "bob", "sessions/s_bob/encode", "{}", 429)
	if !b.yieldUntil.IsZero() {
		t.Fatal("yield not consumed")
	}
}
