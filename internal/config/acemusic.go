package config

import (
	"fmt"
	"net"
	"net/url"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// ACEMusicOptions is only loaded in the full music console.
type ACEMusicOptions struct {
	URL, WebAddr                        string
	LegacyOwner, LegacyDir              string
	IdempotencyTTL                      time.Duration
	MaxQueued, MaxPerUser, MaxWebGPUOps int
}

func loadACEMusic(g Getenv) (ACEMusicOptions, error) {
	var opts ACEMusicOptions
	u, err := url.Parse(strings.TrimSpace(g("ACEMUSIC_URL")))
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || (u.Path != "" && u.Path != "/") || u.RawPath != "" || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" {
		return opts, fmt.Errorf("ACEMUSIC_URL must be an HTTP(S) origin")
	}
	opts.URL = u.Scheme + "://" + u.Host
	opts.LegacyOwner = strings.TrimSpace(g("ACEMUSIC_LEGACY_OWNER"))
	opts.LegacyDir = strings.TrimSpace(g("ACEMUSIC_LEGACY_DIR"))
	if !opts.validLegacySource() {
		return opts, fmt.Errorf("ACEMUSIC_LEGACY_OWNER and an absolute ACEMUSIC_LEGACY_DIR must be set together")
	}
	opts.WebAddr = stringDefault(g, "ACEMUSIC_WEB_PROXY_ADDR", "127.0.0.1:8091")
	host, port, err := net.SplitHostPort(opts.WebAddr)
	n, e := strconv.Atoi(port)
	if err != nil || host != "127.0.0.1" || e != nil || n < 1 || n > 65535 {
		return opts, fmt.Errorf("ACEMUSIC_WEB_PROXY_ADDR must specify 127.0.0.1 and a valid port")
	}
	opts.IdempotencyTTL, err = time.ParseDuration(stringDefault(g, "ACEMUSIC_IDEMPOTENCY_TTL", "168h"))
	if err != nil || opts.IdempotencyTTL <= 0 {
		return opts, fmt.Errorf("ACEMUSIC_IDEMPOTENCY_TTL must be a positive duration")
	}
	for _, limit := range []struct {
		key, fallback string
		dest          *int
	}{
		{"ACEMUSIC_MAX_API_QUEUED", "8", &opts.MaxQueued},
		{"ACEMUSIC_MAX_PER_USER_PENDING", "3", &opts.MaxPerUser},
		{"ACEMUSIC_MAX_WEB_GPU_OPS", "1", &opts.MaxWebGPUOps},
	} {
		*limit.dest, err = strconv.Atoi(stringDefault(g, limit.key, limit.fallback))
		if err != nil || *limit.dest < 1 {
			return opts, fmt.Errorf("%s must be a positive integer", limit.key)
		}
	}
	return opts, nil
}

func (opts ACEMusicOptions) validLegacySource() bool {
	if opts.LegacyOwner == "" {
		return opts.LegacyDir == ""
	}
	dir := opts.LegacyDir
	return filepath.IsAbs(dir) && dir != "/" && filepath.Clean(dir) == dir
}
