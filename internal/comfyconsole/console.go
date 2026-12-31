package comfyconsole

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	"github.com/llm-init/llm-init/internal/fetch"
	"github.com/llm-init/llm-init/internal/progress"
)

// Model states reported by /api/status.
const (
	StatePending     = "pending"
	StateDownloading = "downloading"
	StateVerifying   = "verifying"
	StateDone        = "done"
	StateError       = "error"
)

// Backend states reported by /api/status.
const (
	BackendDown = "down"
	BackendUp   = "up"
)

// markerDir holds one file per verified model under the models root, so a
// restart does not re-hash tens of GB. A marker only counts while the
// model's size and mtime still match what was hashed.
const markerDir = ".llm-init-verified"
const studioRequestTimeout = 30 * time.Second

// ExternalMediaBackend lets a sibling engine share the weight downloader
// without needing Studio workflows or its health endpoints.
type ExternalMediaBackend interface {
	Probe(context.Context) bool
	EngineSpec() json.RawMessage
	RegisterMediaRoutes(*http.ServeMux)
	Run(context.Context)
}

// Options wires a Console. Zero intervals take the defaults below.
type Options struct {
	Config        *AppConfig
	Media         *MediaConfig
	ExternalMedia ExternalMediaBackend
	ModelsDir     string
	ComfyURL      string // e.g. http://127.0.0.1:8188
	Headers       http.Header
	Downloader    fetch.RangeDownloader
	Client        *http.Client // for the /system_stats probe
	StudioClient  *http.Client

	// Selected are the groups to keep (LoadSelection); SelectionFile is
	// rewritten when they change.
	Selected      []string
	SelectionFile string

	// Models of at least ParallelMin bytes are fetched over Connections
	// concurrent byte ranges through DownloadClient; smaller ones, or an
	// upstream without range support, use Downloader.
	Connections    int
	ParallelMin    int64
	SegmentRetries int
	DownloadClient *http.Client

	ProbeInterval  time.Duration
	RecheckEvery   time.Duration // how often finished models are re-stat'ed
	RetryBackoff   time.Duration
	RetryBackoffMx time.Duration
	Logger         *slog.Logger
}

// Console tracks the models and the ComfyUI backend.
type Console struct {
	opts       Options
	mu         sync.Mutex
	items      []*itemState
	selected   map[string]bool
	passCancel context.CancelFunc
	// passMu is held while a pass over the models runs, so RemoveGroup can
	// delete files only once no download writes them.
	passMu  sync.Mutex
	kick    chan struct{}
	backend atomic.Bool
}

type itemState struct {
	model      Model
	groups     []string // empty: shared
	state      string
	downloaded int64
	err        string
}

// New returns a Console with defaults applied.
func New(opts Options) *Console {
	if opts.Downloader == nil {
		opts.Downloader = fetch.New(nil)
	}
	if opts.Client == nil {
		opts.Client = &http.Client{Timeout: 3 * time.Second}
	}
	if opts.StudioClient == nil {
		opts.StudioClient = &http.Client{
			Timeout:       studioRequestTimeout,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		}
	}
	if opts.Connections <= 0 {
		opts.Connections = 8
	}
	if opts.ParallelMin <= 0 {
		opts.ParallelMin = 64 << 20
	}
	if opts.SegmentRetries <= 0 {
		opts.SegmentRetries = 30
	}
	if opts.DownloadClient == nil {
		// No overall timeout: a range of a 20 GB file streams for minutes.
		// HTTP/1.1 only: over HTTP/2 every range shares one TCP connection,
		// which the CDN throttles as a single stream.
		opts.DownloadClient = &http.Client{Transport: &http.Transport{
			Proxy:                 http.ProxyFromEnvironment,
			DialContext:           (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
			TLSHandshakeTimeout:   15 * time.Second,
			ResponseHeaderTimeout: 60 * time.Second,
			IdleConnTimeout:       90 * time.Second,
			MaxIdleConnsPerHost:   32,
			TLSNextProto:          map[string]func(string, *tls.Conn) http.RoundTripper{},
		}}
	}
	if opts.ProbeInterval <= 0 {
		opts.ProbeInterval = 2 * time.Second
	}
	if opts.RecheckEvery <= 0 {
		opts.RecheckEvery = time.Minute
	}
	if opts.RetryBackoff <= 0 {
		opts.RetryBackoff = 10 * time.Second
	}
	if opts.RetryBackoffMx <= 0 {
		opts.RetryBackoffMx = 5 * time.Minute
	}
	if opts.Logger == nil {
		opts.Logger = slog.Default()
	}
	c := &Console{opts: opts, selected: map[string]bool{}, kick: make(chan struct{}, 1)}
	for _, m := range opts.Config.Models {
		c.items = append(c.items, &itemState{model: m, state: StatePending})
	}
	byPath := map[string]*itemState{}
	for _, g := range opts.Config.Groups {
		for _, m := range g.Models {
			it := byPath[m.RelPath()]
			if it == nil {
				it = &itemState{model: m, state: StatePending}
				byPath[m.RelPath()] = it
				c.items = append(c.items, it)
			}
			it.groups = append(it.groups, g.ID)
		}
	}
	for _, id := range opts.Selected {
		c.selected[id] = true
	}
	return c
}

// Run drives downloads and the backend probe until ctx ends.
func (c *Console) Run(ctx context.Context) {
	var wg sync.WaitGroup
	if backend := c.opts.ExternalMedia; backend != nil {
		wg.Add(1)
		go func() { defer wg.Done(); backend.Run(ctx) }()
	}
	wg.Add(2)
	go func() { defer wg.Done(); c.probeLoop(ctx) }()
	go func() { defer wg.Done(); c.modelLoop(ctx) }()
	wg.Wait()
}

func (c *Console) probeLoop(ctx context.Context) {
	t := time.NewTicker(c.opts.ProbeInterval)
	defer t.Stop()
	for {
		up := c.probe(ctx)
		if prev := c.backend.Swap(up); prev != up {
			c.opts.Logger.Info("comfyui backend state changed", "up", up)
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (c *Console) probe(ctx context.Context) bool {
	if c.opts.ExternalMedia != nil {
		return c.opts.ExternalMedia.Probe(ctx)
	}
	if !c.probePath(ctx, "/system_stats") {
		return false
	}
	return c.opts.Media == nil || c.probePath(ctx, "/studio/api/health")
}

func (c *Console) probePath(ctx context.Context, path string) bool {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.opts.ComfyURL+path, nil)
	if err != nil {
		return false
	}
	resp, err := c.opts.Client.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

// modelLoop ensures every wanted model in order, then keeps re-checking so
// a model deleted or moved from the ComfyUI side is fetched again. A group
// change cancels the pass and starts the next one at once.
func (c *Console) modelLoop(ctx context.Context) {
	failures := 0
	for {
		failed := c.pass(ctx)
		if ctx.Err() != nil {
			return
		}
		wait := c.opts.RecheckEvery
		if failed {
			wait = min(c.opts.RetryBackoff<<min(failures, 8), c.opts.RetryBackoffMx)
			failures++
		} else {
			failures = 0
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		case <-c.kick:
			failures = 0
		}
	}
}

func (c *Console) pass(ctx context.Context) (failed bool) {
	c.passMu.Lock()
	defer c.passMu.Unlock()
	pctx, cancel := context.WithCancel(ctx)
	defer cancel()
	c.mu.Lock()
	c.passCancel = cancel
	c.mu.Unlock()
	for _, it := range c.items {
		if pctx.Err() != nil {
			return failed
		}
		c.mu.Lock()
		want := c.wanted(it)
		c.mu.Unlock()
		if !want {
			continue
		}
		if err := c.ensure(pctx, it); err != nil {
			if pctx.Err() != nil {
				return failed
			}
			failed = true
			c.opts.Logger.Error("model ensure failed", "model", it.model.RelPath(), "err", err)
			c.set(it, StateError, -1, err.Error())
		}
	}
	return failed
}

func (c *Console) ensure(ctx context.Context, it *itemState) error {
	m := it.model
	dest := filepath.Join(c.opts.ModelsDir, filepath.FromSlash(m.RelPath()))
	marker := filepath.Join(c.opts.ModelsDir, markerDir, filepath.FromSlash(m.RelPath())+".json")

	if info, err := os.Stat(dest); err == nil && info.Size() == m.Size {
		if markerMatches(marker, m, info) {
			c.set(it, StateDone, m.Size, "")
			return nil
		}
		if err := c.verify(ctx, it, dest, marker); err == nil {
			return nil
		} else if !errors.Is(err, fetch.ErrSHA256Mismatch) {
			return err
		}
		// Corrupt file: drop it and download again.
		c.opts.Logger.Warn("model failed verification, re-downloading", "model", m.RelPath())
		_ = os.Remove(dest)
	}
	_ = os.Remove(marker)

	if err := c.download(ctx, it, dest); err != nil {
		return fmt.Errorf("download: %w", err)
	}
	if err := c.verify(ctx, it, dest, marker); err != nil {
		if errors.Is(err, fetch.ErrSHA256Mismatch) {
			_ = os.Remove(dest)
		}
		return err
	}
	return nil
}

func (c *Console) download(ctx context.Context, it *itemState, dest string) error {
	m := it.model
	if c.opts.Connections > 1 && m.Size >= c.opts.ParallelMin {
		c.set(it, StateDownloading, 0, "")
		err := c.downloadParallel(ctx, m, dest, func(n int64) { c.set(it, StateDownloading, n, "") })
		if !errors.Is(err, errNoRanges) {
			return err
		}
		c.opts.Logger.Warn("upstream ignored Range, downloading in one stream", "model", m.RelPath())
		_ = os.Remove(dest + ".part.json")
		_ = os.Remove(dest + ".part")
	}
	var have int64
	if info, err := os.Stat(dest + ".part"); err == nil {
		have = info.Size()
	}
	c.set(it, StateDownloading, have, "")
	return c.opts.Downloader.Download(ctx, fetch.RangeOptions{
		URL:          m.URL,
		DestPath:     dest,
		ExpectedSize: m.Size,
		Headers:      c.opts.Headers,
	}, &bytesSink{c: c, it: it})
}

func (c *Console) verify(ctx context.Context, it *itemState, dest, marker string) error {
	m := it.model
	c.set(it, StateVerifying, m.Size, "")
	if err := c.opts.Downloader.Verify(ctx, dest, m.Size, m.SHA256); err != nil {
		return fmt.Errorf("verify: %w", err)
	}
	info, err := os.Stat(dest)
	if err != nil {
		return fmt.Errorf("verify: %w", err)
	}
	if err := writeMarker(marker, m, info); err != nil {
		// Only costs a re-hash on the next start.
		c.opts.Logger.Warn("write verify marker", "model", m.RelPath(), "err", err)
	}
	c.set(it, StateDone, m.Size, "")
	c.opts.Logger.Info("model ready", "model", m.RelPath())
	return nil
}

// set updates an item. downloaded < 0 keeps the current byte count.
func (c *Console) set(it *itemState, state string, downloaded int64, errMsg string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	it.state = state
	if downloaded >= 0 {
		it.downloaded = downloaded
	}
	it.err = errMsg
}

type bytesSink struct {
	progress.NopSink
	c  *Console
	it *itemState
}

func (s *bytesSink) OnBytes(delta int64) {
	s.c.mu.Lock()
	s.it.downloaded += delta
	s.c.mu.Unlock()
}

type markerFile struct {
	SHA256  string `json:"sha256"`
	Size    int64  `json:"size"`
	ModTime int64  `json:"mtime_unix_nano"`
}

func markerMatches(file string, m Model, info os.FileInfo) bool {
	raw, err := os.ReadFile(file)
	if err != nil {
		return false
	}
	var mk markerFile
	if json.Unmarshal(raw, &mk) != nil {
		return false
	}
	return mk.SHA256 == m.SHA256 && mk.Size == info.Size() && mk.ModTime == info.ModTime().UnixNano()
}

func writeMarker(file string, m Model, info os.FileInfo) error {
	if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
		return err
	}
	raw, err := json.Marshal(markerFile{SHA256: m.SHA256, Size: info.Size(), ModTime: info.ModTime().UnixNano()})
	if err != nil {
		return err
	}
	tmp := file + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, file)
}
