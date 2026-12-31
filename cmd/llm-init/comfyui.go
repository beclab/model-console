package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/llm-init/llm-init/internal/adapter/factory"
	"github.com/llm-init/llm-init/internal/comfyconsole"
	"github.com/llm-init/llm-init/internal/config"
	"github.com/llm-init/llm-init/internal/controlplane"
	"github.com/llm-init/llm-init/internal/dataplane"
	"github.com/llm-init/llm-init/internal/obs"
	"github.com/llm-init/llm-init/internal/progress"
	"github.com/llm-init/llm-init/internal/runtimecfg"
	"github.com/llm-init/llm-init/internal/version"
)

func runComfyDownload(getenv config.Getenv, stderr, configOutput *os.File) int {
	opts, err := config.LoadComfyOptions(getenv)
	if err != nil {
		fmt.Fprintf(stderr, "config error: %v\n", err)
		return exitConfig
	}
	logger := newLogger(getenv("LOG_LEVEL"), getenv("LOG_FORMAT"), stderr)
	slog.SetDefault(logger)
	console, err := comfyconsole.NewDownloader(opts, strings.TrimSpace(getenv("HF_ENDPOINT")), strings.TrimSpace(getenv("HF_TOKEN")))
	if err != nil {
		fmt.Fprintf(stderr, "config error: %v\n", err)
		return exitConfig
	}
	port := strings.TrimSpace(getenv("PORT"))
	if port == "" {
		port = strconv.Itoa(config.ComfyDefaultPort)
	}
	if configOutput != nil {
		return printComfyConfig(configOutput, stderr, console, map[string]any{"engine_kind": config.EngineComfyUI, "port": port})
	}
	return serveComfy(console.Run, console.Handler(), port, logger, stderr)
}

func runComfyModel(cfg config.Config, logger *slog.Logger, stderr, configOutput *os.File) int {
	if configOutput == nil {
		if err := config.ReconcileModelSpecFile(&cfg); err != nil {
			fmt.Fprintf(stderr, "config error: %v\n", err)
			return exitConfig
		}
	}
	metrics := obs.NewMetrics()
	ad, err := factory.New(cfg, metrics)
	if err != nil {
		fmt.Fprintf(stderr, "adapter init: %v\n", err)
		return exitConfig
	}
	console := ad.(*comfyconsole.Console)
	port := strconv.Itoa(cfg.Runtime.Port)
	if configOutput != nil {
		return printComfyConfig(configOutput, stderr, console, map[string]any{
			"engine_kind": cfg.Engine.Kind, "port": port, "model_name": cfg.Model.Name, "model_mode": cfg.Model.Type,
		})
	}
	mgr := progress.New(time.Now())
	server := controlplane.NewServer(controlplane.Options{
		Manager: mgr, Metrics: metrics, Config: runtimecfg.New(cfg, nil), Version: version.Get(),
		EngineSpec: console.EngineSpec(), UI: console.UIHandler(),
		Readiness: func() controlplane.Readiness {
			state, _ := ad.Ready(context.Background())
			return controlplane.Readiness{
				Phase: mgr.Snapshot().Phase, EngineAlive: state.Alive, ModelExists: state.ModelExists,
				Ready: state.Alive && state.ModelExists,
			}
		},
		DataPlane: func(m *http.ServeMux) {
			console.MountManagement(m)
			dataplane.Mount(m, dataplane.Options{
				Ready: func() bool {
					state, _ := ad.Ready(context.Background())
					return state.Alive && (cfg.Model.Type != config.ModelMusicGeneration || state.ModelExists)
				},
				Manager: mgr, Adapter: ad, Config: cfg, Metrics: metrics,
			})
		},
	})
	run := func(ctx context.Context) {
		go refreshComfyProgress(ctx, console, mgr)
		console.Run(ctx)
	}
	return serveComfy(run, server.Handler(), port, logger, stderr)
}

func printComfyConfig(out, stderr *os.File, console *comfyconsole.Console, summary map[string]any) int {
	summary["model_count"], summary["selected_groups"] = console.DownloadConfig()
	if err := json.NewEncoder(out).Encode(summary); err != nil {
		fmt.Fprintf(stderr, "print config: %v\n", err)
		return exitConfig
	}
	return exitOK
}

func refreshComfyProgress(ctx context.Context, console *comfyconsole.Console, mgr progress.Manager) {
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		snapshot := console.Progress()
		mgr.Update(func(state *progress.State) {
			snapshot.StartedAt = state.StartedAt
			*state = snapshot
		})
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
		}
	}
}

func serveComfy(run func(context.Context), handler http.Handler, port string, logger *slog.Logger, stderr *os.File) int {
	ctx, stop := signalContext()
	defer stop()
	addr := net.JoinHostPort("", port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintf(stderr, "listen %s: %v\n", addr, err)
		return exitControlPlane
	}
	server := buildHTTPServer(addr, handler)
	go func() {
		if err := server.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("ComfyUI server", "err", err)
			stop()
		}
	}()
	logger.Info("ComfyUI console started", "addr", addr)
	run(ctx)
	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownGracePeriod)
	defer cancel()
	_ = server.Shutdown(shutdownCtx)
	return exitOK
}
