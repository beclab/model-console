package config

import (
	"testing"
	"time"
)

func TestMusicSettings(t *testing.T) {
	env := map[string]string{"ENGINE_KIND": "comfyui", "MODEL_NAME": "music", "MODEL_MODE": "music_generation", "COMFY_MODELS_DIR": "/models", "ACEMUSIC_URL": "http://127.0.0.1:23765/"}
	read := func(k string) string { return env[k] }
	cfg, err := Load(read)
	if err != nil {
		t.Fatal(err)
	}
	opts := cfg.Comfy.Music
	if opts.URL != "http://127.0.0.1:23765" || opts.WebAddr != "127.0.0.1:8091" || opts.IdempotencyTTL != 7*24*time.Hour || opts.MaxQueued != 8 || opts.MaxPerUser != 3 || opts.MaxWebGPUOps != 1 {
		t.Fatal(opts)
	}
	for key, values := range map[string][]string{
		"ACEMUSIC_LEGACY_OWNER":         {"alice"},
		"ACEMUSIC_LEGACY_DIR":           {"/versions"},
		"ACEMUSIC_URL":                  {"", "file:///tmp", "http://user@localhost", "http://localhost/api", "http://localhost?query", "http://localhost#fragment"},
		"ACEMUSIC_WEB_PROXY_ADDR":       {"0.0.0.0:8091", "127.0.0.1:0", "127.0.0.1:99999"},
		"ACEMUSIC_IDEMPOTENCY_TTL":      {"0", "-1h", "1d"},
		"ACEMUSIC_MAX_API_QUEUED":       {"-1", "a"},
		"ACEMUSIC_MAX_PER_USER_PENDING": {"0"},
		"ACEMUSIC_MAX_WEB_GPU_OPS":      {"-1"},
	} {
		prev := env[key]
		for _, v := range values {
			env[key] = v
			if _, err := Load(read); err == nil {
				t.Errorf("accepted %s=%q", key, v)
			}
		}
		env[key] = prev
	}
	env["ACEMUSIC_LEGACY_OWNER"] = "alice"
	for _, path := range []string{"versions", "/", "/data/../versions"} {
		env["ACEMUSIC_LEGACY_DIR"] = path
		if _, err := Load(read); err == nil {
			t.Errorf("accepted legacy directory %q", path)
		}
	}
	env["ACEMUSIC_LEGACY_DIR"] = "/data/versions"
	cfg, err = Load(read)
	if err != nil || cfg.Comfy.Music.LegacyOwner != "alice" || cfg.Comfy.Music.LegacyDir != "/data/versions" {
		t.Fatal(cfg.Comfy.Music, err)
	}
}
