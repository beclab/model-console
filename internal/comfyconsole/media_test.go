package comfyconsole

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/llm-init/llm-init/internal/config"
)

func TestStudioMediaGeneration(t *testing.T) {
	cfg := &AppConfig{
		Models: []Model{{Name: "model.safetensors", Size: 1}},
		APIWorkflows: []APIWorkflow{{
			ID: "t2i", AspectRatios: []string{"1:1", "16:9"}, DefaultAspect: "1:1", Resolution: "2K",
		}},
	}
	media, err := NewMediaConfig(cfg, "h3-image", config.ModelImageGeneration)
	if err != nil {
		t.Fatal(err)
	}
	var creates atomic.Int32
	var studioReady atomic.Bool
	studio := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/system_stats":
			w.WriteHeader(http.StatusOK)
			return
		case "/studio/api/health":
			if !studioReady.Load() {
				w.WriteHeader(http.StatusServiceUnavailable)
			}
			return
		}
		if r.Header.Get("X-Bfl-User") != "alice" {
			http.NotFound(w, r)
			return
		}
		switch r.URL.Path {
		case "/studio/api/jobs":
			creates.Add(1)
			var body struct {
				Mode   string
				Prompt string
				Params map[string]any
				Assets json.RawMessage
			}
			if r.Method != http.MethodPost || json.NewDecoder(r.Body).Decode(&body) != nil ||
				body.Mode != "t2i" || body.Prompt != "cat" ||
				body.Params["aspect"] != "16:9" || body.Params["resolution"] != "2K" ||
				body.Params["seed"] != float64(5) || body.Assets != nil {
				t.Errorf("unexpected Studio request: %+v", body)
			}
			_, _ = io.WriteString(w, `{"jobs":[{"id":"job-1","status":"queued"}]}`)
		case "/studio/api/jobs/job-1":
			_, _ = io.WriteString(w, `{"id":"job-1","status":"done","outputs":["image-1"]}`)
		case "/studio/api/jobs/unrecognized":
			_, _ = io.WriteString(w, `{"id":"unrecognized","status":"something-new"}`)
		case "/studio/api/media/image-1":
			w.Header().Set("Content-Type", "image/png")
			_, _ = io.WriteString(w, "image bytes")
		default:
			t.Errorf("unexpected Studio request: %s %s", r.Method, r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer studio.Close()

	console := New(Options{Config: cfg, Media: media, ComfyURL: studio.URL})
	handler := console.Handler()
	request := func(method, path, user, body string, status int, contains string) *httptest.ResponseRecorder {
		t.Helper()
		req := newStudioMediaRequest(t, method, path, user, body)
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, req)
		if response.Code != status || !strings.Contains(response.Body.String(), contains) {
			t.Errorf("%s %s as %s: got %d %s, want %d and %q", method, path, user, response.Code, response.Body, status, contains)
		}
		return response
	}

	const create = "/v1/generations"
	const content = create + "/job-1/content?output_id="
	const body = `{"operation":"generate","prompt":"cat","seed":5,"output":{"aspect_ratio":"16:9"}}`
	if phase := console.Progress().Phase; phase != "download" {
		t.Fatalf("initial phase = %s", phase)
	}
	request("POST", create, "alice", body, 503, "model_not_ready")
	console.items[0].state = StateDone
	console.backend.Store(console.probe(context.Background()))
	if phase := console.Progress().Phase; phase != "loading" {
		t.Fatalf("phase = %s; want loading", phase)
	}
	request("POST", create, "alice", body, 503, "model_not_ready")
	studioReady.Store(true)
	console.backend.Store(console.probe(context.Background()))
	if phase := console.Progress().Phase; phase != "ready" {
		t.Fatalf("phase = %s; want ready", phase)
	}
	request("GET", "/v1/workflows", "", "", 404, "")
	request("POST", create, "bad user", body, 401, "user_identity_required")
	request("POST", create, "", body, 401, "user_identity_required")
	request("POST", create, "alice", strings.Replace(body, "16:9", "4:5", 1), 400, "invalid_params")
	request("POST", create, "alice", strings.Replace(body, `"aspect_ratio":"16:9"`, `"resolution":"4K"`, 1), 400, "invalid_params")
	request("POST", create, "alice", strings.Replace(body, `"seed":5`, `"seed":-1`, 1), 400, "invalid_request")
	request("POST", create, "alice", strings.Replace(body, `"output"`, `"inputs":[],"output"`, 1), 400, "invalid_request")
	request("POST", create, "alice", body, 202, `"id":"job-1"`)
	request("GET", create+"/job-1", "alice", "", 200, `"outputs":[{"id":"image-1"}]`)
	request("GET", create+"/job-1", "bob", "", 404, "studio_rejected")
	request("GET", create+"/job-1", "", "", 401, "user_identity_required")
	request("GET", create+"/job-1?delegated_user=alice&delegated_user=bob", "", "", 401, "user_identity_required")
	request("GET", create+"/job-1?delegated_user=alice&delegated_user=%zz", "", "", 401, "user_identity_required")
	request("GET", create+"/unrecognized", "alice", "", 502, "invalid_studio_response")
	request("GET", create+"/unrecognized/content?output_id=image-1", "alice", "", 502, "invalid_studio_response")
	request("GET", content+"different-image", "alice", "", 404, "not_found")
	request("GET", content+"image-1", "bob", "", 404, "studio_rejected")
	image := request("GET", content+"image-1", "alice", "", 200, "image bytes")
	if image.Header().Get("Content-Type") != "image/png" || creates.Load() != 1 {
		t.Fatalf("content type = %q, Studio creates = %d", image.Header().Get("Content-Type"), creates.Load())
	}
}

func newStudioMediaRequest(t *testing.T, method, path, user, body string) *http.Request {
	t.Helper()
	if method == http.MethodPost && user != "" {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal([]byte(body), &fields); err != nil {
			t.Fatal(err)
		}
		fields["delegated_user"], _ = json.Marshal(user)
		data, err := json.Marshal(fields)
		if err != nil {
			t.Fatal(err)
		}
		body = string(data)
	}

	req := httptest.NewRequest(method, path, strings.NewReader(body))
	req.Header.Set("X-Caller-Appid", routerAppID)
	if method == http.MethodGet && user != "" {
		query := req.URL.Query()
		query.Set("delegated_user", user)
		req.URL.RawQuery = query.Encode()
	}
	return req
}

func TestStudioMediaRequiresVerifiedRouter(t *testing.T) {
	mux := http.NewServeMux()
	(&Console{}).registerMedia(mux)
	for _, route := range []struct {
		method, path, body string
	}{
		{http.MethodPost, "/v1/generations", `{"delegated_user":"alice"}`},
		{http.MethodGet, "/v1/generations/job?delegated_user=alice", ""},
		{http.MethodGet, "/v1/generations/job/content?delegated_user=alice", ""},
	} {
		for _, callers := range [][]string{nil, {"other-app"}, {routerAppID, routerAppID}} {
			req := httptest.NewRequest(route.method, route.path, strings.NewReader(route.body))
			req.Header.Set("X-BFL-USER", "alice")
			for _, caller := range callers {
				req.Header.Add("X-Caller-Appid", caller)
			}
			rec := httptest.NewRecorder()
			mux.ServeHTTP(rec, req)
			if rec.Code != http.StatusForbidden || !strings.Contains(rec.Body.String(), "media_router_required") {
				t.Errorf("%s %s with callers %v: got %d %s", route.method, route.path, callers, rec.Code, rec.Body)
			}
		}
	}
}

func TestStudioPixelSizesSelectAResolutionTier(t *testing.T) {
	flow := APIWorkflow{
		Operation: operationGenerate, DefaultAspect: "1:1", AspectRatios: []string{"1:1"},
		Resolution: "1K", Resolutions: []string{"1K", "2K"},
		ResolutionPixels: map[string]int64{"1K": 1024 * 1024, "2K": 2048 * 2048},
	}
	var request generationRequest
	for _, tc := range []struct {
		size string
		tier string
	}{{"1024x1024", "1K"}, {"2048x2048", "2K"}, {"1536x1536", ""}} {
		request.Output.Size = tc.size
		params, err := flow.generationParams(request, config.ModelImageGeneration)
		if tc.tier == "" {
			if err == nil {
				t.Fatal("unsupported size was accepted")
			}
			continue
		}
		if err != nil || params["resolution"] != tc.tier {
			t.Fatalf("size %s: got %v, %v; want resolution %s", tc.size, params, err, tc.tier)
		}
	}
}

func TestStudioDownloadWaitsForProgressAndRejectsTruncation(t *testing.T) {
	studio := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/studio/api/jobs/job":
			_, _ = io.WriteString(w, `{"id":"job","status":"done","outputs":["slow","short"]}`)
		case "/studio/api/media/slow":
			w.Header().Set("Content-Length", "4")
			for i := 0; i < 4; i++ {
				time.Sleep(80 * time.Millisecond)
				_, _ = io.WriteString(w, "x")
				w.(http.Flusher).Flush()
			}
		case "/studio/api/media/short":
			w.Header().Set("Content-Length", "4")
			_, _ = io.WriteString(w, "x")
		default:
			http.NotFound(w, r)
		}
	}))
	defer studio.Close()
	console := New(Options{Config: &AppConfig{}, ComfyURL: studio.URL, StudioClient: &http.Client{Timeout: 250 * time.Millisecond}})
	proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.SetPathValue("id", "job")
		console.getGenerationContent(w, r, "alice")
	}))
	defer proxy.Close()
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get(proxy.URL + "?output_id=slow")
	if err != nil {
		t.Fatal(err)
	}
	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil || resp.StatusCode != http.StatusOK || string(body) != "xxxx" {
		t.Fatalf("slow download: status %d, body %q, error %v", resp.StatusCode, body, err)
	}
	resp, err = client.Get(proxy.URL + "?output_id=short")
	if err == nil {
		_, err = io.ReadAll(resp.Body)
		resp.Body.Close()
	}
	if err == nil {
		t.Fatal("download reported success for incomplete content")
	}
}

func TestStudioVideoGeneration(t *testing.T) {
	cfg := &AppConfig{APIWorkflows: []APIWorkflow{{
		ID: "t2v", AspectRatios: []string{"16:9", "9:16"}, DefaultAspect: "16:9",
		Resolution: "480p", Resolutions: []string{"480p", "720p"},
		Duration: &videoDuration{Default: 5, Min: 2, Max: 15},
	}}}
	media, err := NewMediaConfig(cfg, "minimax-h3", config.ModelVideoGeneration)
	if err != nil {
		t.Fatal(err)
	}
	var calls atomic.Int32
	studio := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/system_stats", "/studio/api/health":
			w.WriteHeader(http.StatusOK)
		case "/studio/api/jobs":
			calls.Add(1)
			var job struct {
				Mode   string
				Params map[string]any
			}
			err := json.NewDecoder(r.Body).Decode(&job)
			if err != nil || r.Method != http.MethodPost || r.Header.Get("X-Bfl-User") != "alice" ||
				job.Mode != "t2v" || job.Params["aspect"] != "16:9" ||
				job.Params["resolution"] != "720p" || job.Params["duration"] != float64(8) {
				t.Errorf("unexpected video job: %+v, %v", job, err)
			}
			_, _ = io.WriteString(w, `{"jobs":[{"id":"video-job","status":"queued"}]}`)
		case "/studio/api/jobs/video-job":
			_, _ = io.WriteString(w, `{"id":"video-job","status":"done","outputs":["mp4"]}`)
		case "/studio/api/media/mp4":
			w.Header().Set("Content-Type", "video/mp4")
			_, _ = io.WriteString(w, "mp4 bytes")
		default:
			t.Errorf("unexpected Studio request %s", r.URL.Path)
			http.NotFound(w, r)
		}
	}))
	defer studio.Close()

	console := New(Options{Config: cfg, Media: media, ComfyURL: studio.URL})
	console.backend.Store(console.probe(context.Background()))
	handler := console.Handler()
	request := func(method, path, body string, code int, contains string) *httptest.ResponseRecorder {
		t.Helper()
		req := newStudioMediaRequest(t, method, path, "alice", body)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != code || !strings.Contains(rec.Body.String(), contains) {
			t.Fatalf("%s %s: status %d, body %s", method, path, rec.Code, rec.Body)
		}
		return rec
	}
	const create = "/v1/generations"
	const body = `{"operation":"generate","prompt":"cat","output":{"resolution":"720p","duration_seconds":8}}`
	request("POST", create, strings.Replace(body, ":8", ":1", 1), 400, "invalid_params")
	request("POST", create, strings.Replace(body, ":8", ":5.5", 1), 400, "invalid_params")
	request("POST", create, strings.Replace(body, "720p", "1080p", 1), 400, "invalid_params")
	request("POST", create, strings.Replace(body, "generate", "edit", 1), 400, "invalid_request")
	request("POST", create, body, 202, `"id":"video-job"`)
	request("GET", create+"/video-job", "", 200, `"outputs":[{"id":"mp4"}]`)
	out := request("GET", create+"/video-job/content?output_id=mp4", "", 200, "mp4 bytes")
	if calls.Load() != 1 || out.Header().Get("Content-Type") != "video/mp4" {
		t.Fatalf("Studio creates = %d, download headers = %v", calls.Load(), out.Header())
	}
}

func TestStudioJobStates(t *testing.T) {
	for studio, want := range map[string]string{
		"queued": "queued", "running": "in_progress", "done": "completed",
		"cancelled": "canceled", "failed": "failed", "interrupted": "failed",
	} {
		job := studioJob{ID: "job-1", Status: studio, Outputs: []string{"output-1"}}
		got, ok := job.generation(httptest.NewRecorder())
		if !ok || got.Status != want || (got.ErrorMessage != "") != (want == "failed") ||
			(len(got.Outputs) == 1) != (want == "completed") {
			t.Errorf("Studio state %q: got %+v, ok=%t; want %q", studio, got, ok, want)
		}
	}
}
