package comfyconsole

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/llm-init/llm-init/internal/config"
	"github.com/llm-init/llm-init/internal/moderoutes"
)

const (
	operationGenerate   = "generate"
	operationEdit       = "edit"
	operationFirstFrame = "first_last_frame"
	operationReference  = "reference"
	generationQueued    = "queued"
	generationCompleted = "completed"
	generationFailed    = "failed"
)

var (
	modelNamePattern  = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)
	studioUserPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_.-]{0,63}$`)
	studioIDPattern   = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)
)

// APIWorkflow describes the text-driven workflow exposed by this app.
type APIWorkflow struct {
	MaxImages        int              `json:"maxImages,omitempty"`
	ID               string           `json:"id"`
	Operation        string           `json:"operation,omitempty"`
	AspectRatios     []string         `json:"aspectRatios"`
	DefaultAspect    string           `json:"defaultAspect"`
	Resolution       string           `json:"resolution"`
	Resolutions      []string         `json:"resolutions,omitempty"`
	ResolutionPixels map[string]int64 `json:"resolutionPixels,omitempty"`
	Duration         *videoDuration   `json:"durationSeconds,omitempty"`
}

type videoDuration struct {
	Default int `json:"default"`
	Min     int `json:"min"`
	Max     int `json:"max"`
}

// MediaConfig binds an installed model to its Studio workflow.
type MediaConfig struct {
	name       string
	mode       config.ModelType
	workflows  map[string]APIWorkflow
	operations []string
}

// NewMediaConfig validates the settings used to publish a model to Router.
func NewMediaConfig(cfg *AppConfig, name string, mode config.ModelType) (*MediaConfig, error) {
	if !modelNamePattern.MatchString(name) {
		return nil, errors.New("MODEL_NAME must be a stable model identifier")
	}
	if mode != config.ModelImageGeneration && mode != config.ModelVideoGeneration {
		return nil, errors.New("MODEL_MODE must be image_generation or video_generation")
	}
	media := &MediaConfig{name: name, mode: mode, workflows: make(map[string]APIWorkflow)}
	seenIDs := make(map[string]bool)
	for _, flow := range cfg.APIWorkflows {
		if flow.Operation == "" {
			flow.Operation = operationGenerate
		}
		if err := flow.validate(mode); err != nil {
			return nil, err
		}
		if _, exists := media.workflows[flow.Operation]; exists || seenIDs[flow.ID] {
			return nil, errors.New("apiWorkflows must have distinct workflow IDs and operations")
		}
		media.workflows[flow.Operation] = flow
		media.operations = append(media.operations, flow.Operation)
		seenIDs[flow.ID] = true
	}
	if _, exists := media.workflows[operationGenerate]; !exists {
		return nil, errors.New("apiWorkflows must publish a generate workflow")
	}
	return media, nil
}

func (flow APIWorkflow) validate(mode config.ModelType) error {
	switch flow.Operation {
	case operationGenerate, operationReference:
		if flow.Operation == operationReference && mode != config.ModelVideoGeneration {
			return errors.New("the reference workflow requires a video model")
		}
		if !slices.Contains(flow.AspectRatios, flow.DefaultAspect) || flow.DefaultAspect == "" {
			return errors.New("the workflow requires a supported default aspect ratio")
		}
	case operationEdit:
		if mode != config.ModelImageGeneration {
			return errors.New("the edit workflow requires an image model")
		}
	case operationFirstFrame:
		if mode != config.ModelVideoGeneration {
			return errors.New("the frame workflow requires a video model")
		}
	default:
		return fmt.Errorf("unsupported Studio workflow operation %q", flow.Operation)
	}
	if flow.MaxImages < 0 || flow.MaxImages > 10 ||
		(flow.Operation == operationFirstFrame && flow.MaxImages > 2) ||
		(flow.Operation == operationGenerate && flow.MaxImages != 0) {
		return errors.New("invalid maxImages for the Studio workflow")
	}
	if !groupIDRe.MatchString(flow.ID) || flow.Resolution == "" {
		return errors.New("apiWorkflows entry requires a valid ID and resolution")
	}
	if len(flow.Resolutions) != 0 && !slices.Contains(flow.Resolutions, flow.Resolution) {
		return errors.New("the default resolution must be one of the declared resolutions")
	}
	if mode == config.ModelVideoGeneration {
		duration := flow.Duration
		if duration == nil || duration.Min <= 0 || duration.Default < duration.Min || duration.Default > duration.Max {
			return errors.New("the video workflow requires valid durationSeconds limits and default")
		}
	}
	return nil
}

// Olares uses the first eight hex digits of MD5("router") as the Market app ID.
const routerAppID = "f3395cd5"

func (c *Console) registerMedia(mux *http.ServeMux) {
	mux.HandleFunc("POST "+moderoutes.PathMediaGenerations, requireMediaRouter(c.createGeneration))
	mux.HandleFunc("GET "+moderoutes.PathMediaGeneration, requireMediaRouter(requireMediaUser(c.getGeneration)))
	mux.HandleFunc("GET "+moderoutes.PathMediaContent, requireMediaRouter(requireMediaUser(c.getGenerationContent)))
}

// The shared gateway clears incoming caller IDs before injecting its verified ID.
func requireMediaRouter(handler http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		callers := r.Header.Values("X-Caller-Appid")
		if len(callers) != 1 || callers[0] != routerAppID {
			mediaError(w, http.StatusForbidden, "media_router_required", "A verified Router caller is required")
			return
		}
		handler(w, r)
	}
}

func requireMediaUser(handler func(http.ResponseWriter, *http.Request, string)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		query, err := url.ParseQuery(r.URL.RawQuery)
		users := query["delegated_user"]
		if err != nil || len(users) != 1 || !studioUserPattern.MatchString(users[0]) {
			mediaUserRequired(w)
			return
		}
		handler(w, r, users[0])
	}
}

func mediaUserRequired(w http.ResponseWriter) {
	mediaError(w, http.StatusUnauthorized, "user_identity_required", "An authenticated Olares user is required")
}

type generationRequest struct {
	DelegatedUser string            `json:"delegated_user"`
	Model         string            `json:"model,omitempty"`
	Operation     string            `json:"operation,omitempty"`
	Prompt        string            `json:"prompt"`
	Inputs        *generationInputs `json:"inputs,omitempty"`
	N             *int              `json:"n,omitempty"`
	Seed          *uint64           `json:"seed,omitempty"`
	Output        struct {
		AspectRatio string   `json:"aspect_ratio,omitempty"`
		Resolution  string   `json:"resolution,omitempty"`
		Size        string   `json:"size,omitempty"`
		Duration    *float64 `json:"duration_seconds,omitempty"`
	} `json:"output,omitempty"`
}

type generation struct {
	ID           string             `json:"id"`
	Status       string             `json:"status"`
	Outputs      []generationOutput `json:"outputs,omitempty"`
	ErrorMessage string             `json:"errorMessage,omitempty"`
}

type generationOutput struct {
	ID string `json:"id"`
}

type studioJob struct {
	ID      string   `json:"id"`
	Status  string   `json:"status"`
	Outputs []string `json:"outputs"`
}

func (c *Console) createGeneration(w http.ResponseWriter, r *http.Request) {
	var in generationRequest
	decoder := json.NewDecoder(http.MaxBytesReader(w, r.Body, studioMediaBodyLimit))
	decoder.DisallowUnknownFields()
	err := decoder.Decode(&in)
	if err == nil {
		if trailingErr := decoder.Decode(new(any)); trailingErr != io.EOF {
			err = trailingErr
			if err == nil {
				err = errors.New("multiple JSON values")
			}
		}
	}
	if err != nil {
		var oversized *http.MaxBytesError
		if errors.As(err, &oversized) {
			mediaError(w, http.StatusRequestEntityTooLarge, "payload_too_large", "Generation request exceeds 28 MiB")
			return
		}
		mediaError(w, http.StatusBadRequest, "invalid_request", "Invalid generation request")
		return
	}
	user := in.DelegatedUser
	if !studioUserPattern.MatchString(user) {
		mediaUserRequired(w)
		return
	}
	media := c.opts.Media
	if in.Model != "" && in.Model != media.name {
		mediaError(w, http.StatusNotFound, "model_not_found", "The requested model is unavailable")
		return
	}
	if in.N != nil && *in.N != 1 {
		mediaError(w, http.StatusUnprocessableEntity, "invalid_request", "A generation returns one result")
		return
	}
	operation := in.Operation
	if operation == "" {
		operation = operationGenerate
	}
	flow, ok := media.workflows[operation]
	if !ok || strings.TrimSpace(in.Prompt) == "" {
		mediaError(w, http.StatusBadRequest, "invalid_request", "A supported operation and a prompt are required")
		return
	}
	params, err := flow.generationParams(in, media.mode)
	if err != nil {
		mediaError(w, http.StatusBadRequest, "invalid_params", err.Error())
		return
	}
	if !c.Status().Ready {
		mediaError(w, http.StatusServiceUnavailable, "model_not_ready", "Model weights or Studio are still starting")
		return
	}
	inputs, err := prepareGenerationInputs(in.Inputs, flow)
	if err != nil {
		mediaError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	job := map[string]any{"mode": flow.ID, "prompt": in.Prompt, "params": params}
	if len(inputs) != 0 {
		assets, ok := c.uploadGenerationInputs(w, r, user, inputs)
		if !ok {
			return
		}
		job["assets"] = assets
	}
	body, err := json.Marshal(job)
	if err != nil {
		mediaError(w, http.StatusInternalServerError, "generation_failed", "Could not encode Studio request")
		return
	}
	var result struct {
		Jobs []studioJob `json:"jobs"`
	}
	if !c.studioJSON(w, r, user, http.MethodPost, "/jobs", body, &result) {
		return
	}
	if len(result.Jobs) != 1 {
		mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Studio did not return one job")
		return
	}
	if gen, ok := result.Jobs[0].generation(w); ok {
		writeJSON(w, http.StatusAccepted, gen)
	}
}

func (flow APIWorkflow) generationParams(in generationRequest, mode config.ModelType) (map[string]any, error) {
	aspect := in.Output.AspectRatio
	resolution := in.Output.Resolution
	if size := in.Output.Size; size != "" && size != "auto" {
		if mode != config.ModelImageGeneration || flow.Operation != operationGenerate || resolution != "" || aspect != "" {
			return nil, errors.New("size requires image generation without an aspect ratio or resolution")
		}
		var err error
		aspect, resolution, err = flow.geometryForSize(size)
		if err != nil {
			return nil, err
		}
	}
	if aspect == "" {
		aspect = flow.DefaultAspect
	}
	if resolution == "" {
		resolution = flow.Resolution
	}
	resolutionOK := resolution == flow.Resolution
	if len(flow.Resolutions) != 0 {
		resolutionOK = slices.Contains(flow.Resolutions, resolution)
	}
	if (aspect != "" && !slices.Contains(flow.AspectRatios, aspect)) || !resolutionOK {
		return nil, errors.New("the requested aspect ratio or resolution is unsupported")
	}
	params := map[string]any{"resolution": resolution}
	if aspect != "" {
		params["aspect"] = aspect
	}
	if mode == config.ModelVideoGeneration {
		duration := float64(flow.Duration.Default)
		if in.Output.Duration != nil {
			duration = *in.Output.Duration
		}
		if duration < float64(flow.Duration.Min) || duration > float64(flow.Duration.Max) || duration != float64(int(duration)) {
			return nil, errors.New("the requested duration is unsupported")
		}
		params["duration"] = int(duration)
	} else if in.Output.Duration != nil {
		return nil, errors.New("duration is only supported for video")
	}
	if in.Seed != nil {
		params["seed"] = *in.Seed
	}
	return params, nil
}

func (flow APIWorkflow) geometryForSize(size string) (string, string, error) {
	aspect, pixels, err := sizeGeometry(size)
	if err != nil {
		return "", "", err
	}
	resolutions := flow.Resolutions
	if len(resolutions) == 0 {
		resolutions = []string{flow.Resolution}
	}
	for _, resolution := range resolutions {
		if flow.ResolutionPixels[resolution] == pixels {
			return aspect, resolution, nil
		}
	}
	return "", "", errors.New("the requested pixel size does not match a resolution tier; use aspect ratio and resolution")
}

func sizeGeometry(size string) (string, int64, error) {
	width, height, found := strings.Cut(size, "x")
	w, wErr := strconv.ParseInt(width, 10, 32)
	h, hErr := strconv.ParseInt(height, 10, 32)
	if !found || wErr != nil || hErr != nil || w <= 0 || h <= 0 {
		return "", 0, errors.New("size must be WIDTHxHEIGHT")
	}
	a, b := w, h
	for b != 0 {
		a, b = b, a%b
	}
	return fmt.Sprintf("%d:%d", w/a, h/a), w * h, nil
}

func (c *Console) getGeneration(w http.ResponseWriter, r *http.Request, user string) {
	if gen, ok := c.readGeneration(w, r, user); ok {
		writeJSON(w, http.StatusOK, gen)
	}
}

func (c *Console) getGenerationContent(w http.ResponseWriter, r *http.Request, user string) {
	gen, ok := c.readGeneration(w, r, user)
	if !ok {
		return
	}
	id := r.URL.Query().Get("output_id")
	if !slices.Contains(gen.Outputs, generationOutput{ID: id}) {
		mediaError(w, http.StatusNotFound, "not_found", "No matching generation output")
		return
	}
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	client := *c.opts.StudioClient
	idleTimeout := client.Timeout
	if idleTimeout <= 0 {
		idleTimeout = studioRequestTimeout
	}
	client.Timeout = 0
	timer := time.AfterFunc(idleTimeout, cancel)
	defer timer.Stop()
	resp := c.doStudioRequest(&client, w, r.WithContext(ctx), user, http.MethodGet, "/media/"+id, "application/json", nil)
	if resp == nil {
		return
	}
	defer resp.Body.Close()
	for _, key := range []string{"Content-Type", "Content-Length", "Content-Disposition"} {
		if value := resp.Header.Get(key); value != "" {
			w.Header().Set(key, value)
		}
	}
	w.Header().Set("Cache-Control", "private, no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	if _, err := io.Copy(w, studioMediaReader{resp.Body, timer, idleTimeout}); err != nil && r.Context().Err() == nil {
		// Make an interrupted response a transport error even if its size was unknown.
		panic(http.ErrAbortHandler)
	}
}

type studioMediaReader struct {
	body    io.Reader
	timer   *time.Timer
	timeout time.Duration
}

func (r studioMediaReader) Read(p []byte) (int, error) {
	n, err := r.body.Read(p)
	if n > 0 {
		r.timer.Reset(r.timeout)
	}
	return n, err
}

func (c *Console) readGeneration(w http.ResponseWriter, r *http.Request, user string) (generation, bool) {
	var job studioJob
	id := r.PathValue("id")
	if !studioIDPattern.MatchString(id) {
		mediaError(w, http.StatusNotFound, "not_found", "No matching generation")
		return generation{}, false
	}
	if !c.studioJSON(w, r, user, http.MethodGet, "/jobs/"+id, nil, &job) {
		return generation{}, false
	}
	if job.ID != id {
		mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Studio returned a different job ID")
		return generation{}, false
	}
	return job.generation(w)
}

func (job studioJob) generation(w http.ResponseWriter) (generation, bool) {
	if !studioIDPattern.MatchString(job.ID) {
		mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Studio returned an invalid job ID")
		return generation{}, false
	}
	gen := generation{ID: job.ID}
	switch job.Status {
	case generationQueued:
		gen.Status = generationQueued
	case "running":
		gen.Status = "in_progress"
	case "done":
		gen.Status = generationCompleted
		for _, id := range job.Outputs {
			if !studioIDPattern.MatchString(id) {
				mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Studio returned an invalid output ID")
				return generation{}, false
			}
			gen.Outputs = append(gen.Outputs, generationOutput{ID: id})
		}
	case "cancelled":
		gen.Status = "canceled"
	case generationFailed, "interrupted":
		gen.Status = generationFailed
		gen.ErrorMessage = "Studio generation failed"
	default:
		mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Studio returned an unknown job status")
		return generation{}, false
	}
	return gen, true
}

func (c *Console) studioJSON(w http.ResponseWriter, r *http.Request, user, method, path string, body []byte, result any) bool {
	resp := c.studioCall(w, r, user, method, path, body)
	if resp == nil {
		return false
	}
	defer resp.Body.Close()
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(result); err != nil {
		mediaError(w, http.StatusBadGateway, "invalid_studio_response", "Could not read Studio response")
		return false
	}
	return true
}

func (c *Console) studioCall(w http.ResponseWriter, r *http.Request, user, method, path string, body []byte) *http.Response {
	return c.studioRequest(w, r, user, method, path, "application/json", bytes.NewReader(body))
}

func (c *Console) studioRequest(w http.ResponseWriter, r *http.Request, user, method, path, contentType string, body io.Reader) *http.Response {
	return c.doStudioRequest(c.opts.StudioClient, w, r, user, method, path, contentType, body)
}

func (c *Console) doStudioRequest(client *http.Client, w http.ResponseWriter, r *http.Request, user, method, path, contentType string, body io.Reader) *http.Response {
	req, err := http.NewRequestWithContext(r.Context(), method, c.opts.ComfyURL+"/studio/api"+path, body)
	if err != nil {
		mediaError(w, http.StatusBadGateway, "studio_unavailable", "Could not prepare Studio request")
		return nil
	}
	req.Header.Set("X-Bfl-User", user)
	req.Header.Set("Content-Type", contentType)
	if body == nil && method == http.MethodGet {
		req.Header.Set("Accept-Encoding", "identity")
	}
	resp, err := client.Do(req)
	if err != nil {
		mediaError(w, http.StatusBadGateway, "studio_unavailable", "Could not reach Studio")
		return nil
	}
	if resp.StatusCode == http.StatusOK {
		return resp
	}
	resp.Body.Close()
	status := resp.StatusCode
	if status < 400 || status >= 500 {
		status = http.StatusBadGateway
	}
	mediaError(w, status, "studio_rejected", fmt.Sprintf("Studio returned HTTP %d", resp.StatusCode))
	return nil
}

func mediaError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, map[string]any{"error": map[string]string{"code": code, "message": message}})
}
