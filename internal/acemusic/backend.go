// Package acemusic connects the shared music console to a local ACE daemon.
package acemusic

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/llm-init/llm-init/internal/config"
	"github.com/llm-init/llm-init/internal/moderoutes"
)

// Names shared across the ACE daemon protocol and the web proxy.
const (
	retakeAction = "retake"
	oggFormat    = "ogg"
	inProgress   = "in_progress"
	modelField   = "model"
	moreField    = "more"
	resumeAction = "resume"
	acePaused    = "paused"

	aceReady          = "ready"
	interrupted       = "generation_interrupted"
	aceComplete       = "complete"
	statusField       = "status"
	errorField        = "error"
	secondsField      = "seconds"
	audioEvent        = "audio"
	eventsPath        = "events"
	encodeAction      = "encode"
	scoreAction       = "score"
	coverAction       = "cover"
	createAction      = "create"
	batchField        = "batch"
	defaultID         = "default"
	workspaceList     = "workspaces"
	playlistList      = "playlists"
	deleteWorkspace   = "delete_workspace"
	deleteSongAction  = "delete_song"
	workspaceField    = "workspace"
	sessionsPath      = "sessions"
	promptsPath       = "prompts"
	lyricsField       = "lyrics"
	createdField      = "created"
	defaultFormat     = "mp3"
	wavFormat         = "wav"
	songField         = "song"
	submissionUnknown = "submission_unknown"
)

type object = map[string]any

// Backend has one writer for the persistent library and queue. mu also
// protects GPU reservations. Never hold it during an upstream HTTP call.
type Backend struct {
	cfg                   config.ACEMusicOptions
	name, dir             string
	control, export, long *http.Client
	started               atomic.Bool
	life                  context.Context
	wake                  chan struct{}
	mu                    sync.Mutex
	state                 database
	checking              map[string]bool
	suspect               map[string]observation
	cancelWriter          context.CancelFunc // sole active writing job, guarded by mu
	webSubmit             string
	webEpoch              uint64
	lastWeb               bool
	yieldUntil            time.Time
	uncertainUntil        time.Time
	activeOps             int
	scoring               bool
	lastStop              time.Time
	// Serialize workspace membership changes per user, including delete + move.
	users [64]sync.Mutex
}

const longTimeout = 10 * time.Minute

func client(total, header time.Duration) *http.Client {
	return &http.Client{
		Timeout:       total,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		Transport: &http.Transport{
			DialContext:           (&net.Dialer{Timeout: 2 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			ResponseHeaderTimeout: header,
			IdleConnTimeout:       90 * time.Second,
			DisableCompression:    true,
		},
	}
}

// New has no disk or network side effects, including during --print-config.
func New(cfg config.ACEMusicOptions, name, runDir string) *Backend {
	return &Backend{
		cfg: cfg, name: name, dir: filepath.Join(runDir, "acemusic"),
		control:  client(30*time.Second, 30*time.Second),
		export:   client(0, 180*time.Second),
		long:     client(0, longTimeout),
		wake:     make(chan struct{}, 1),
		checking: map[string]bool{},
		suspect:  map[string]observation{},
	}
}

// EngineSpec describes the canonical music routes before warmup completes.
func (b *Backend) EngineSpec() json.RawMessage {
	routes := []struct{ capability, method, path string }{
		{"generations", http.MethodPost, moderoutes.PathMediaGenerations},
		{"generation_status", http.MethodGet, moderoutes.PathMediaGeneration},
		{"generation_content", http.MethodGet, moderoutes.PathMediaContent},
		{"generation_cancel", http.MethodDelete, moderoutes.PathMediaGeneration},
	}
	caps := make([]string, len(routes))
	endpoints := make([]object, len(routes))
	for i, r := range routes {
		caps[i] = r.capability
		endpoints[i] = object{"capability": r.capability, "path": r.path, "method": r.method, "available": true}
	}
	creative := object{
		"media":            "music",
		"operations":       []string{"generate"},
		"canonical_fields": []string{"prompt", "seed", "music.lyrics", "music.instrumental", "music.title", "output.duration_seconds", "output.format"},
	}
	raw, _ := json.Marshal(object{
		"schema_version": 1, modelField: b.name, "base": "comfyui",
		"implements": caps, "declares": caps, "serves": caps,
		"endpoints": endpoints, "extensions": object{"creative": creative},
	})
	return raw
}

// Run serves the loopback web proxy and drives the durable API queue.
func (b *Backend) Run(ctx context.Context) {
	if err := b.open(); err != nil {
		slog.Error("music state unavailable", "err", err)
		return
	}
	ln, err := net.Listen("tcp", b.cfg.WebAddr)
	if err != nil {
		slog.Error("music web listener unavailable", "err", err)
		return
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	b.life = ctx
	srv := &http.Server{Handler: b.webHandler(), ReadHeaderTimeout: 10 * time.Second, IdleTimeout: time.Minute, BaseContext: func(net.Listener) context.Context { return ctx }}
	b.started.Store(true)
	defer b.started.Store(false)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			slog.Error("music web listener stopped", "err", err)
			cancel()
		}
	}()
	b.worker(ctx)
	_ = srv.Close()
}

// Probe accepts a warmed daemon even when its GPU is busy.
func (b *Backend) Probe(ctx context.Context) bool {
	if !b.started.Load() {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	info, err := b.info(ctx)
	return err == nil && info.Readiness == aceReady
}

type engineInfo struct {
	Readiness       string `json:"readiness"`
	Busy            bool   `json:"busy"`
	Running, Queued []string
}

func (i engineInfo) idle() bool { return !i.Busy && len(i.Running)+len(i.Queued) == 0 }

func (b *Backend) info(ctx context.Context) (engineInfo, error) {
	var info engineInfo
	err := b.call(ctx, "info", nil, &info)
	return info, err
}

type upstreamError int

var errRetakeBusy = fmt.Errorf("retake busy: %w", upstreamError(http.StatusTooManyRequests))

func (e upstreamError) Error() string { return fmt.Sprintf("ACE HTTP %d", e) }

func (b *Backend) call(ctx context.Context, path string, body, out any) error {
	return b.exchange(ctx, b.control, path, body, out)
}

func (b *Backend) exchange(ctx context.Context, c *http.Client, path string, body, out any) error {
	var reader io.Reader
	method := http.MethodGet
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return err
		}
		reader = bytes.NewReader(data)
		method = http.MethodPost
	}
	req, err := http.NewRequestWithContext(ctx, method, b.cfg.URL+"/api/"+path, reader)
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	// ACE also uses 400 for invalid edits. Only its explicit running-song
	// conflict is retryable, even if the engine was idle at admission.
	if resp.StatusCode == http.StatusBadRequest && strings.HasSuffix(path, "/"+retakeAction) {
		var reply struct{ Error string }
		if json.NewDecoder(io.LimitReader(resp.Body, 4096)).Decode(&reply) == nil && reply.Error == "Pause the running version first" {
			return errRetakeBusy
		}
	}
	return readResponse(resp, out)
}

func readResponse(resp *http.Response, out any) error {
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return upstreamError(resp.StatusCode)
	}
	if out == nil {
		_, err := io.Copy(io.Discard, resp.Body)
		return err
	}
	dec := json.NewDecoder(io.LimitReader(resp.Body, 32<<20))
	dec.UseNumber()
	return dec.Decode(out)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (b *Backend) notify() {
	select {
	case b.wake <- struct{}{}:
	default:
	}
}
