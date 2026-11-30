package comfyconsole

import (
	"context"
	"encoding/json"
	"net/http"
	"path"
	"slices"
	"strings"
	"time"

	"github.com/llm-init/llm-init/internal/adapter"
	"github.com/llm-init/llm-init/internal/config"
	"github.com/llm-init/llm-init/internal/moderoutes"
	"github.com/llm-init/llm-init/internal/progress"
)

func NewAdapter(cfg config.Config) (*Console, error) {
	return newConfiguredConsole(cfg.Comfy, cfg.HFEndpoint, cfg.HFToken, cfg.Model.Name, cfg.Model.Type)
}

// NewDownloader is the engine-free comfyui subcommand.
func NewDownloader(opts config.ComfyOptions, mirror, token string) (*Console, error) {
	return newConfiguredConsole(opts, mirror, token, "", "")
}

func newConfiguredConsole(opts config.ComfyOptions, mirror, token, name string, mode config.ModelType) (*Console, error) {
	app, err := LoadConfig(opts.AppConfigPath)
	if err != nil {
		return nil, err
	}
	if _, err := app.UseMirror(mirror); err != nil {
		return nil, err
	}
	selected, err := LoadSelection(app, opts.SelectionFile, opts.Groups)
	if err != nil {
		return nil, err
	}
	var headers http.Header
	if token != "" {
		headers = http.Header{"Authorization": {"Bearer " + token}}
	}
	var media *MediaConfig
	if mode != "" {
		media, err = NewMediaConfig(app, name, mode)
		if err != nil {
			return nil, err
		}
	}
	return New(Options{
		Config: app, Media: media, ModelsDir: opts.ModelsDir, ComfyURL: opts.URL,
		Headers: headers, Connections: opts.Connections, Selected: selected, SelectionFile: opts.SelectionFile,
	}), nil
}

func (c *Console) Kind() config.EngineKind { return config.EngineComfyUI }
func (c *Console) AliveBeforeBoot() bool   { return true }

// DownloadConfig reports the weight configuration selected at startup.
func (c *Console) DownloadConfig() (int, []string) {
	return len(c.opts.Config.Models), slices.Clone(c.opts.Selected)
}

func (c *Console) WaitAlive(ctx context.Context) error {
	ticker := time.NewTicker(c.opts.ProbeInterval)
	defer ticker.Stop()
	for !c.probe(ctx) {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
	c.backend.Store(true)
	return nil
}

func (c *Console) Ready(context.Context) (adapter.ReadyState, error) {
	status := c.Status()
	return adapter.ReadyState{Alive: status.Backend.State == BackendUp, ModelExists: status.modelsReady}, nil
}

func (c *Console) OpenAIHandler(config.Config) http.Handler {
	mux := http.NewServeMux()
	c.registerMedia(mux)
	return mux
}

func (c *Console) AnthropicHandler(config.Config) http.Handler { return http.NotFoundHandler() }

func (c *Console) EngineNativeStats(context.Context) (adapter.NativeStats, error) {
	return adapter.NativeStats{GPU: adapter.GPUResidencyHints{Mode: adapter.GPUModeUnknown}}, nil
}

// EngineSpec reports the operations implemented by the app's workflows.
func (c *Console) EngineSpec() json.RawMessage {
	media := c.opts.Media
	fields := []string{"prompt", "seed", "output.aspect_ratio", "output.resolution"}
	if media.mode == config.ModelVideoGeneration {
		fields = append(fields, "output.duration_seconds")
	} else {
		fields = append(fields, "n", "output.size")
	}
	maxImages := 0
	for operation, flow := range media.workflows {
		if operation != operationGenerate {
			maxImages = max(maxImages, flow.imageLimit())
		}
	}
	if maxImages > 0 {
		fields = append(fields, "inputs.images")
	}
	if _, ok := media.workflows[operationEdit]; ok {
		fields = append(fields, "inputs.mask")
	}
	if _, ok := media.workflows[operationReference]; ok {
		fields = append(fields, "inputs.video", "inputs.audio")
	}
	creative := map[string]any{
		"media":            strings.TrimSuffix(string(media.mode), "_generation"),
		"operations":       media.operations,
		"canonical_fields": fields,
	}
	if maxImages > 0 {
		creative["inputs"] = map[string]any{"reference_images": map[string]int{"max": maxImages}}
	}
	capabilities := []string{"generations", "generation_status", "generation_content"}
	raw, _ := json.Marshal(map[string]any{
		"schema_version": 1, "model": media.name, "base": string(c.Kind()),
		"implements": capabilities, "declares": capabilities, "serves": capabilities,
		"endpoints": []map[string]any{
			{"capability": capabilities[0], "method": http.MethodPost, "path": moderoutes.PathMediaGenerations, "available": true},
			{"capability": capabilities[1], "method": http.MethodGet, "path": moderoutes.PathMediaGeneration, "available": true},
			{"capability": capabilities[2], "method": http.MethodGet, "path": moderoutes.PathMediaContent, "available": true},
		},
		"extensions": map[string]any{"creative": creative},
	})
	return raw
}

func (c *Console) Progress() progress.State {
	status := c.Status()
	state := progress.State{Phase: progress.PhaseDownload, FilesTotal: len(status.Models.Items)}
	switch {
	case status.Ready:
		state.Phase = progress.PhaseReady
	case status.modelsReady:
		state.Phase = progress.PhaseLoading
	case status.Models.State == StateError:
		state.Phase = progress.PhaseDegraded
	}
	for _, item := range status.Models.Items {
		file := progress.FileProgress{Path: path.Join(item.Dir, item.Name), BytesTotal: item.Size, BytesCompleted: item.Downloaded, Status: progress.FileWaiting}
		switch item.State {
		case StateDone:
			file.Status = progress.FileDone
			state.FilesCompleted++
		case StateDownloading, StateVerifying:
			file.Status = progress.FileDownloading
			state.CurrentFile = file.Path
		case StateError:
			state.LastError = item.Error
		}
		state.BytesTotal += item.Size
		state.BytesCompleted += item.Downloaded
		state.Files = append(state.Files, file)
	}
	return state
}
