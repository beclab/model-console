package acemusic

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

const autoSong = `{"delegated_user":"alice","prompt":"中文摇滚","music":{"instrumental":false}}`

func nativeWriter(w http.ResponseWriter) {
	writeJSON(w, 200, object{"chosen": object{"server": "acemusic", "model": "qwen3.5-9b"}})
}

func writerAnswer(idea, answer string) object {
	return object{"state": "", "messages": []object{{"role": "user", "text": idea}, {"role": "assistant", "text": answer}}}
}

func TestNativeWriterToAudio(t *testing.T) {
	for _, supplied := range []string{"", "  [Verse]\r\n原词  \n"} {
		t.Run(supplied, func(t *testing.T) {
			const idea = "中文摇滚\n\nTarget duration: 90 seconds."
			const caption = "Rock with live drums"
			lyrics, answer := supplied, caption
			if supplied == "" {
				lyrics = "[Verse]\n迎着风"
				answer = "**Description:** Rock with live drums\r\n---\r\n**Lyrics:**\r\n" + lyrics
			}
			var writes, clears, sessions atomic.Int32
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					ready(w)
				case "/api/language":
					nativeWriter(w)
				case "/api/assistant":
					if r.Method == "GET" {
						if r.URL.Query().Get("place") != "write" {
							t.Error(r.URL)
						}
						writeJSON(w, 200, writerAnswer(idea, answer))
						return
					}
					body := decode(r)
					if body["place"] != "write" {
						t.Error(body)
					}
					if body["clear"] == true {
						clears.Add(1)
						writeJSON(w, 200, object{})
						return
					}
					if clears.Load() != 1 {
						t.Error("orphaned writer not reset")
					}
					writes.Add(1)
					if body["text"] != idea || (supplied == "" && (body["want"] != nil || body["lyrics"] != nil)) || (supplied != "" && (body["want"] != "description" || body["lyrics"] != supplied)) {
						t.Error(body)
					}
					writeJSON(w, 200, object{"state": "thinking", "draft": "unfinished"})
				case "/api/library":
					setupWorkspace(w)
				case "/api/sessions":
					sessions.Add(1)
					if body := decode(r); body["lyrics"] != lyrics || body["caption"] != caption || body["duration"] != 90.0 {
						t.Error(body)
					}
					writeJSON(w, 200, object{"id": "s"})
				case "/api/sessions/s":
					writeJSON(w, 200, object{"status": "complete"})
				case "/api/sessions/s/events":
					writeJSON(w, 200, object{"events": []object{{"seq": 1, "event": "status", "status": "complete", "samples": 48000}}})
				default:
					t.Error(r.URL)
				}
			})
			body, _ := json.Marshal(object{"delegated_user": "alice", "prompt": "中文摇滚", "music": object{"instrumental": false, "lyrics": supplied}, "output": object{"duration_seconds": 90}})
			h := api(b)
			submit := func() string {
				return text(check(t, perform(h, "POST", generations, string(body), "key", ""), 202)["id"])
			}
			id := submit()
			b.dispatch(context.Background(), b.snapshot().Jobs[id])
			if j := b.snapshot().Jobs[id]; j.Phase != prepared || j.Input.Music.Lyrics != supplied || j.Input.Prompt != "中文摇滚" {
				t.Fatal(j)
			}
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			if submit() != id {
				t.Fatal("lost receipt")
			}
			b.dispatch(context.Background(), b.snapshot().Jobs[id])
			path := generations + "/" + id + "?delegated_user="
			check(t, perform(h, "GET", path+"bob", "", "", ""), 404)
			result := check(t, perform(h, "GET", path+"alice", "", "", ""), 200)
			if result["status"] != "completed" || result["effective_prompt"] != caption || result["effective_lyrics"] != lyrics || sessions.Load() != 1 || writes.Load() != 1 || clears.Load() != 2 {
				t.Fatal(result)
			}
			check(t, perform(b.webHandler(), "POST", "/web-api/library", `{"action":"delete_song","id":"s"}`, "", "alice"), 200)
			if j := b.snapshot().Jobs[id]; !j.Deleted || j.Song != nil {
				t.Fatal("deleted song retained its text")
			}
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			for _, out := range []object{
				check(t, perform(h, "GET", path+"alice", "", "", ""), 200),
				check(t, perform(h, "POST", generations, string(body), "key", ""), 202),
			} {
				if out["id"] != id || out["status"] != "completed" || out["effective_prompt"] != nil || out["effective_lyrics"] != nil || out["usage"].(object)["seconds"] != 1.0 {
					t.Fatal(out)
				}
			}
		})
	}
}

func TestWriterSnapshotRecovery(t *testing.T) {
	for _, tc := range []struct {
		name          string
		before, after phase
		cancel        bool
		code          string
	}{
		{"interrupted", writing, failed, false, interrupted},
		{"cancel persisted", writing, canceled, true, ""},
		{"resume", prepared, prepared, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) { ready(w) })
			id := text(check(t, perform(api(b), "POST", generations, autoSong, "key", ""), 202)["id"])
			d := b.snapshot().clone()
			j := d.Jobs[id]
			j.Phase, j.Cancel = tc.before, tc.cancel
			if tc.before == prepared {
				j.Song = &songText{Caption: "Rock", Lyrics: "唱"}
			}
			d.Jobs[id] = j
			if err := b.commitLocked(d); err != nil {
				t.Fatal(err)
			}
			// An older worker only recovers queued jobs without a session.
			data, err := os.ReadFile(filepath.Join(b.dir, "library.json"))
			if err != nil {
				t.Fatal(err)
			}
			var disk struct {
				Jobs map[string]struct{ Phase string }
			}
			if err := json.Unmarshal(data, &disk); err != nil || disk.Jobs[id].Phase != "queued" {
				t.Errorf("incompatible snapshot phase %q: %v", disk.Jobs[id].Phase, err)
			}
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			got := b.snapshot().Jobs[id]
			if got.Phase != tc.after || got.Code != tc.code || got.terminal() != (tc.after != prepared) {
				t.Fatal(got)
			}
		})
	}
}

func TestRecoveryScrubsPreviouslyDeletedSong(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) { ready(w) })
	d := b.snapshot().clone()
	j := job{ID: "deleted", Deleted: true, Song: &songText{Caption: "Rock", Lyrics: "唱"}}
	j.finish(completed, "")
	d.Jobs[j.ID] = j
	if err := b.commitLocked(d); err != nil {
		t.Fatal(err)
	}
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	if got := b.snapshot().Jobs[j.ID]; !got.Deleted || got.Song != nil {
		t.Fatal(got)
	}
}

func TestInlineLyricsHeading(t *testing.T) {
	song, ok := parseSong("Rock\n---\n**Lyrics:** [Verse]\n迎着风", "")
	if !ok || song.Lyrics != "[Verse]\n迎着风" {
		t.Fatal(song)
	}
}

func TestWriterFailureNeverSubmitsAudio(t *testing.T) {
	for _, tc := range []struct {
		name, code string
		reply      object
	}{
		{"external", "music_writer_unavailable", nil},
		{"missing lyrics", "music_writer_invalid", writerAnswer("中文摇滚", "Rock")},
		{"empty lyrics heading", "music_writer_invalid", writerAnswer("中文摇滚", "Rock\n---\n**Lyrics:**")},
		{"no vocals", "music_writer_invalid", writerAnswer("中文摇滚", "Rock\n---\n[Instrumental]")},
		{"inline instrumental", "music_writer_invalid", writerAnswer("中文摇滚", "Rock\n---\n**Lyrics:** [Instrumental]")},
		{"inline tags", "music_writer_invalid", writerAnswer("中文摇滚", "Rock\n---\nLyrics: [Verse]\n[Chorus]")},
		{"stale", "music_writer_failed", writerAnswer("other", "Rock\n---\n唱")},
		{"error", "music_writer_failed", object{"state": "", "error": "failed", "draft": "unfinished"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					ready(w)
				case "/api/language":
					if tc.reply == nil {
						writeJSON(w, 200, object{"chosen": object{"server": "external", "model": "qwen3.5-9b"}})
						return
					}
					nativeWriter(w)
				case "/api/assistant":
					writeJSON(w, 200, tc.reply)
				default:
					t.Error(r.URL)
				}
			})
			id := text(check(t, perform(api(b), "POST", generations, autoSong, "key", ""), 202)["id"])
			b.dispatch(context.Background(), b.snapshot().Jobs[id])
			if j := b.snapshot().Jobs[id]; j.Phase != failed || j.Code != tc.code || j.Song != nil {
				t.Fatal(j)
			}
		})
	}
}

func TestCancelNativeWriter(t *testing.T) {
	started := make(chan struct{})
	var cleared atomic.Bool
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/language":
			nativeWriter(w)
		case "/api/assistant":
			if r.Method == "POST" {
				if decode(r)["clear"] == true {
					cleared.Store(true)
				} else {
					cleared.Store(false)
					close(started)
				}
			}
			writeJSON(w, 200, object{"state": "thinking"})
		default:
			t.Error(r.URL)
		}
	})
	h := api(b)
	id := text(check(t, perform(h, "POST", generations, autoSong, "key", ""), 202)["id"])
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() { defer close(done); b.dispatch(ctx, b.snapshot().Jobs[id]) }()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("writer not started")
	}
	path := generations + "/" + id + "?delegated_user="
	check(t, perform(h, "DELETE", path+"bob", "", "", ""), 404)
	result := check(t, perform(h, "DELETE", path+"alice", "", "", ""), 200)
	<-done
	if result["status"] != "canceled" || !cleared.Load() {
		t.Fatal(result)
	}
}

func TestInstrumentalAndLegacyRequestsSkipWriter(t *testing.T) {
	for _, body := range []string{
		`{"delegated_user":"alice","prompt":"piano","music":{"instrumental":true}}`,
		`{"delegated_user":"alice","prompt":"piano"}`,
	} {
		t.Run(body, func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					ready(w)
				case "/api/library":
					setupWorkspace(w)
				case "/api/sessions":
					if input := decode(r); input["caption"] != "piano" || input["lyrics"] != "" {
						t.Error(input)
					}
					writeJSON(w, 200, object{"id": "s"})
				default:
					t.Error(r.URL)
				}
			})
			id := text(check(t, perform(api(b), "POST", generations, body, "key", ""), 202)["id"])
			b.dispatch(context.Background(), b.snapshot().Jobs[id])
			if j := b.snapshot().Jobs[id]; j.Session != "s" || j.Song != nil {
				t.Fatal(j)
			}
		})
	}
}
