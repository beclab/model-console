package config

import (
	"fmt"
	"strings"
)

// ComfyDefaultPort is the default HTTP port in both ComfyUI modes.
const ComfyDefaultPort = 8090

// ComfyOptions configures the app's grouped weights and sibling Studio.
type ComfyOptions struct {
	Music         ACEMusicOptions
	AppConfigPath string
	ModelsDir     string
	URL           string
	Groups        string
	SelectionFile string
	Connections   int
}

// LoadComfyOptions also serves the download-only comfyui subcommand.
func LoadComfyOptions(g Getenv) (ComfyOptions, error) {
	options := ComfyOptions{
		AppConfigPath: stringDefault(g, "COMFY_APP_CONFIG", "/etc/comfy-app/app-config.json"),
		ModelsDir:     strings.TrimSpace(g("COMFY_MODELS_DIR")),
		Groups:        strings.TrimSpace(g("COMFY_GROUPS")),
		SelectionFile: strings.TrimSpace(g("COMFY_SELECTION_FILE")),
	}
	if options.ModelsDir == "" {
		return options, fmt.Errorf("COMFY_MODELS_DIR is required")
	}
	url, err := parseHTTPURL("COMFYUI_URL", stringDefault(g, "COMFYUI_URL", "http://127.0.0.1:8188"))
	if err != nil {
		return options, err
	}
	options.URL = strings.TrimRight(url, "/")
	if raw := strings.TrimSpace(g("COMFY_DOWNLOAD_CONNECTIONS")); raw != "" {
		options.Connections, err = parseInt("COMFY_DOWNLOAD_CONNECTIONS", raw, 0)
		if err != nil || options.Connections < 1 {
			return options, fmt.Errorf("COMFY_DOWNLOAD_CONNECTIONS must be a positive integer")
		}
	}
	return options, nil
}
