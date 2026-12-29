package acemusic

import (
	"context"
	"errors"
	"net"
	"net/http"
	"strconv"
	"testing"
	"time"
)

func TestRecoveryChecksTwice(t *testing.T) {
	for _, status := range []string{"paused", "queued", "missing"} {
		t.Run(status, func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					ready(w)
				case "/api/sessions/s":
					if status == "missing" {
						w.WriteHeader(404)
						return
					}
					writeJSON(w, 200, object{"status": status})
				case "/api/sessions":
					writeJSON(w, 200, object{"sessions": []object{{"id": "s", "orphaned": true}}})
				default:
					t.Error(r.URL)
				}
			})
			d := b.state.clone()
			d.Jobs["j"] = job{ID: "j", User: "alice", Phase: running, Session: "s"}
			if err := b.commitLocked(d); err != nil {
				t.Fatal(err)
			}
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			b.reconcile(context.Background(), "j")
			if b.state.Jobs["j"].terminal() {
				t.Fatal("premature failure")
			}
			b.suspect["j"] = observation{status, time.Now().Add(-3 * time.Second)}
			b.reconcile(context.Background(), "j")
			if b.state.Jobs["j"].Code != "generation_interrupted" {
				t.Fatal(b.state.Jobs["j"])
			}
		})
	}
}

func TestPendingDeleteAfterRestart(t *testing.T) {
	for _, code := range []int{200, 404, 503} {
		t.Run(strconv.Itoa(code), func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(code) })
			d := b.state.clone()
			d.Owners["s"] = "alice"
			d.PendingDeletes["s"] = "alice"
			d.Downloads["j"] = artifact{"alice", "s", "ogg"}
			if err := b.commitLocked(d); err != nil {
				t.Fatal(err)
			}
			if err := b.open(); err != nil {
				t.Fatal(err)
			}
			b.recoverDeletion(context.Background(), "s", "alice")
			d = b.snapshot()
			if (d.Downloads["j"].Session == "") != (code == 404) || (d.PendingDeletes["s"] != "") != (code == 503) {
				t.Fatal(d)
			}
		})
	}
}

func TestAmbiguousSubmitIsNotRepeated(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/info":
			ready(w)
		case "/api/library":
			setupWorkspace(w)
		case "/api/sessions":
			w.WriteHeader(502)
		default:
			t.Error(r.URL)
		}
	})
	j := create(t, b)
	b.dispatch(context.Background(), j)
	if err := b.open(); err != nil {
		t.Fatal(err)
	}
	if replay := create(t, b); replay.ID != j.ID || replay.Code != "submission_unknown" || !replay.terminal() {
		t.Fatal(replay)
	}
}

func TestHistoryFallbackAndPrivateModelList(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/sessions/s_alice/events" {
			writeJSON(w, 200, object{"events": []any{}})
			return
		}
		if r.URL.Query().Get("offset") == "0" {
			writeJSON(w, 200, object{"sessions": []object{{"id": "s_bob", "source": object{"model": "private"}}}, "more": true})
			return
		}
		writeJSON(w, 200, object{"sessions": []object{{"id": "s_alice", "source": object{"model": "flash"}, "seconds": 299.56}}})
	})
	seedLibrary(b)
	sec, err := b.duration(context.Background(), "s_alice")
	if err != nil || sec != 299.56 {
		t.Fatal(sec, err)
	}
	page := web(t, b, "alice", "sessions?media=1", "", 200)
	models := list(page["models"])
	if len(models) != 1 || models[0].(object)["key"] != "flash" {
		t.Fatal(page)
	}
}

func TestCompletionWithMissingEvents(t *testing.T) {
	for _, seconds := range []float64{299.56, 0} {
		t.Run(strconv.FormatFloat(seconds, 'f', -1, 64), func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/api/info":
					ready(w)
				case "/api/sessions/s":
					writeJSON(w, 200, object{"status": "complete"})
				case "/api/sessions/s/events":
					// An audio event on an incomplete first page must not be billed.
					if r.URL.Query().Get("since") == "0" {
						events := make([]object, 256)
						events[255] = object{"seq": 256, "event": "audio", "end": 48000}
						writeJSON(w, 200, object{"events": events})
						return
					}
					w.WriteHeader(500)
				case "/api/sessions":
					writeJSON(w, 200, object{"sessions": []object{{"id": "s", "seconds": seconds}}})
				default:
					t.Error(r.URL)
				}
			})
			b.state.Jobs["j"] = job{ID: "j", Session: "s", User: "alice", Format: "wav", Phase: running}
			next := create(t, b)
			b.reconcile(context.Background(), "j")
			if seconds == 0 {
				if b.state.Jobs["j"].terminal() {
					t.Fatal("missing duration was not retried")
				}
				b.suspect["j"] = observation{aceComplete, time.Now().Add(-31 * time.Second)}
				b.reconcile(context.Background(), "j")
			}
			head, active, _ := b.state.queue()
			if active.ID != "" || head.ID != next.ID || b.state.Downloads["j"].Session != "s" {
				t.Fatal("completion blocked the queue or lost the download")
			}
			out := check(t, perform(api(b), "GET", generations+"/j?delegated_user=alice", "", "", ""), 200)
			output := list(out["outputs"])[0].(object)
			if seconds == 0 {
				if out["usage"] != nil || output["duration_seconds"] != nil {
					t.Fatal("unexpected estimate", out)
				}
			} else if out["usage"].(object)["seconds"] != seconds || output["duration_seconds"] != seconds {
				t.Fatal("missing saved duration", out)
			}
		})
	}
}

func TestGPUFailureCooldown(t *testing.T) {
	for _, outcome := range []string{"unreachable", "rejected", "disconnected"} {
		t.Run(outcome, func(t *testing.T) {
			b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/api/info" {
					ready(w)
					return
				}
				if outcome == "disconnected" {
					panic(http.ErrAbortHandler)
				}
				w.WriteHeader(400)
			})
			seedLibrary(b)
			want := 502
			switch outcome {
			case "unreachable":
				b.long.Transport.(*http.Transport).DialContext = func(context.Context, string, string) (net.Conn, error) {
					return nil, &net.OpError{Op: "dial", Err: net.ErrClosed}
				}
			case "rejected":
				want = 400
			}
			web(t, b, "alice", "sessions/s_alice/score", "{}", want)
			remaining := time.Until(b.snapshot().Cooldown)
			if (remaining > 0) != (outcome == "disconnected") || remaining > 30*time.Second {
				t.Fatalf("unexpected cooldown %v", remaining)
			}
			err := b.reserveWeb(context.Background(), "bob", "create")
			if outcome == "disconnected" {
				if !errors.Is(err, errFull) {
					t.Fatalf("expected cooldown, got %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestGPUReservationSurvivesRestart(t *testing.T) {
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) { ready(w) })
	if err := b.reserveWeb(context.Background(), "alice", "score"); err != nil {
		t.Fatal(err)
	}
	restarted := New(b.cfg, b.name, "")
	restarted.dir = b.dir
	if err := restarted.open(); err != nil {
		t.Fatal(err)
	}
	if remaining := time.Until(restarted.snapshot().Cooldown); remaining <= 0 || remaining > 30*time.Second {
		t.Fatalf("restart cooldown %v", remaining)
	}
	for _, action := range []string{"create", "resume", "retake", "score", "encode"} {
		if err := restarted.reserveWeb(context.Background(), "alice", action); err == nil {
			t.Fatal(action)
		}
	}
}

func TestCancelEightSecondLimit(t *testing.T) {
	if testing.Short() {
		t.Skip("uses the full cancellation budget")
	}
	t.Parallel()
	b := fixture(t, func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, 200, object{"status": "running"})
	})
	b.state.Jobs["j"] = job{ID: "j", User: "alice", Session: "s", Phase: running}
	start := time.Now()
	out := check(t, perform(api(b), "DELETE", generations+"/j?delegated_user=alice", "", "", ""), 202)
	if time.Since(start) < 8*time.Second || out["id"] != "j" || out["status"] != "in_progress" || b.state.Jobs["j"].Phase != stopping {
		t.Fatal(out)
	}
}
