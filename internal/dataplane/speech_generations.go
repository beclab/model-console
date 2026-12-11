package dataplane

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"regexp"
	"strings"
)

const routerCallerAppID = "f3395cd5"

var speechGenerationUser = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$`)
var speechGenerationID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)

// SpeechGenerationsProxy forwards Router speech jobs to the local Voice service.
type SpeechGenerationsProxy struct {
	target *url.URL
	token  string
}

// NewSpeechGenerationsProxy validates the Voice origin and its service token.
// When both settings are empty, speech job forwarding is disabled.
func NewSpeechGenerationsProxy(address, token string) (*SpeechGenerationsProxy, error) {
	if address == "" && token == "" {
		return nil, nil
	}
	target, err := url.Parse(address)
	if err != nil || target.Host == "" || (target.Scheme != "http" && target.Scheme != "https") ||
		target.User != nil || target.RawQuery != "" || target.Fragment != "" ||
		(target.Path != "" && target.Path != "/") || token == "" {
		return nil, errors.New("VOICE_GENERATIONS_URL must be an HTTP origin and VOICE_GENERATIONS_TOKEN must be configured")
	}
	return &SpeechGenerationsProxy{target: target, token: token}, nil
}

// Mount registers the speech job submission, status, and content routes.
func (p *SpeechGenerationsProxy) Mount(mux *http.ServeMux) {
	mux.Handle("POST /v1/generations", p)
	mux.Handle("GET /v1/generations/{id}", p)
	mux.Handle("GET /v1/generations/{id}/content", p)
}

func (p *SpeechGenerationsProxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	callers := r.Header.Values("X-Caller-Appid")
	if len(callers) != 1 || callers[0] != routerCallerAppID {
		writeOpenAIError(w, http.StatusForbidden, "media_router_required", "A verified Router caller is required.")
		return
	}
	if r.Method != http.MethodPost && !speechGenerationID.MatchString(r.PathValue("id")) {
		writeOpenAIError(w, http.StatusNotFound, "not_found", "Speech generation was not found.")
		return
	}
	query := r.URL.Query()
	users := query["delegated_user"]
	if r.Method == http.MethodPost {
		var payload map[string]json.RawMessage
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
		if err != nil || json.Unmarshal(body, &payload) != nil || payload == nil {
			writeOpenAIError(w, http.StatusBadRequest, "invalid_request", "Invalid speech generation request.")
			return
		}
		var user string
		if json.Unmarshal(payload["delegated_user"], &user) != nil {
			user = ""
		}
		users = []string{user}
		delete(payload, "delegated_user")
		raw, err := json.Marshal(payload)
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "invalid_request", "Invalid speech generation request.")
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(raw))
		r.ContentLength = int64(len(raw))
	}
	if len(users) != 1 || !speechGenerationUser.MatchString(users[0]) {
		writeOpenAIError(w, http.StatusUnauthorized, "user_identity_required", "An authenticated Olares user is required.")
		return
	}
	query.Del("delegated_user")
	proxy := &httputil.ReverseProxy{
		Rewrite: func(req *httputil.ProxyRequest) {
			req.SetURL(p.target)
			req.Out.URL.Path = "/v1/internal" + strings.TrimPrefix(r.URL.Path, "/v1")
			req.Out.URL.RawPath = ""
			req.Out.URL.RawQuery = query.Encode()
			req.Out.Header.Set("Authorization", "Bearer "+p.token)
			req.Out.Header.Set("X-BFL-USER", users[0])
			req.Out.Header.Del("X-Caller-Appid")
		},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			writeOpenAIError(w, http.StatusBadGateway, "voice_unavailable", "The voice workspace is unavailable.")
		},
	}
	proxy.ServeHTTP(w, r)
}

func writeOpenAIError(w http.ResponseWriter, status int, code, message string) {
	type errorDetail struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	}
	response := struct {
		Error errorDetail `json:"error"`
	}{Error: errorDetail{Code: code, Message: message}}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(response)
}
