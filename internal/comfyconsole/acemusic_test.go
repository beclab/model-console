package comfyconsole

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/llm-init/llm-init/internal/config"
)

func TestMusicStartsWithoutStudioWorkflows(t *testing.T) {
	var ready atomic.Bool
	ace := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/info" {
			t.Errorf("unexpected probe %s", r.URL)
			w.WriteHeader(404)
			return
		}
		state := "warming"
		if ready.Load() {
			state = "ready"
		}
		fmt.Fprintf(w, `{"readiness":%q,"busy":true}`, state)
	}))
	defer ace.Close()
	dir := t.TempDir()
	app := filepath.Join(dir, "app-config.json")
	model := `{"models":[{"dir":"base","name":"weight","size":3,"url":"http://127.0.0.1:1/weight","sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}]}`
	if err := os.WriteFile(app, []byte(model), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "base"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "base", "weight"), []byte("abc"), 0600); err != nil {
		t.Fatal(err)
	}
	env := map[string]string{"ENGINE_KIND": "comfyui", "MODEL_MODE": "music_generation", "MODEL_NAME": "music", "RUN_DIR": dir, "ACEMUSIC_URL": ace.URL, "COMFY_APP_CONFIG": app, "COMFY_MODELS_DIR": dir}
	cfg, err := config.Load(func(key string) string { return env[key] })
	if err != nil {
		t.Fatal(err)
	}
	// Bind an ephemeral loopback port for the in-process test.
	cfg.Comfy.Music.WebAddr = "127.0.0.1:0"
	c, err := NewAdapter(cfg)
	if err != nil {
		t.Fatal(err)
	}
	var spec struct {
		Endpoints  []struct{ Path, Method string }
		Extensions struct {
			Creative struct {
				Media  string
				Fields []string `json:"canonical_fields"`
			}
		}
	}
	if err = json.Unmarshal(c.EngineSpec(), &spec); err != nil || spec.Extensions.Creative.Media != "music" || len(spec.Extensions.Creative.Fields) != 7 || len(spec.Endpoints) != 4 || spec.Endpoints[3].Method != "DELETE" {
		t.Fatal(spec, err)
	}
	c.opts.ProbeInterval = 10 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { defer close(done); c.Run(ctx) }()
	defer func() { cancel(); <-done }()
	wait := func(check func() bool) {
		t.Helper()
		for until := time.Now().Add(3 * time.Second); !check(); {
			if time.Now().After(until) {
				t.Fatal(c.Status())
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	wait(func() bool { return c.Status().Models.State == StateDone })
	if s := c.Status(); s.Ready || len(s.Models.Items) != 1 {
		t.Fatal(s)
	}
	ready.Store(true)
	wait(func() bool { return c.Status().Ready })
	rec := httptest.NewRecorder()
	c.OpenAIHandler(cfg).ServeHTTP(rec, httptest.NewRequest("POST", "/v1/generations", nil))
	if rec.Code != 403 {
		t.Fatal(rec.Code)
	}
}
