# Model Console

Model Console is a lightweight Go sidecar for running local AI models behind
one stable network interface. It coordinates model acquisition, engine startup,
API compatibility, and Router discovery without tying callers to a particular
inference runtime.

## Core responsibilities

### 1. Model download

Model Console downloads full Hugging Face repositories, individual GGUF files,
Ollama Library tags, and direct HTTPS resources. Downloads support resuming,
integrity verification, shared caches, progress reporting, and explicit retry
or re-download operations.

For Ollama, set `MODEL_SOURCE` to a model reference such as
`ollama://team/qwen3.5:1.5b`. Include the tag for a dotted registry host,
as in `ollama://registry.example.com:5000/team/model:1.5b`.
Untagged paths ending in `.gguf` such as `ollama://mirror/model.gguf`
remain HTTPS downloads. Append `:latest` to pull a model with that suffix.
Use an explicit scheme (e.g. `ollama://https://mirror/model.bin`) to force
a direct download when a path also looks like a model reference.

### 2. Standardized APIs

Applications use one port instead of addressing an engine directly. Model
Console exposes OpenAI-compatible `/v1/*` routes, Anthropic Messages, selected
Ollama-native routes, and capability-specific Audio, OCR, Translate, Embedding,
Rerank, and Music endpoints. Requests are translated or proxied to Ollama,
vLLM, llama.cpp, SGLang, FreeToken, or a sibling capability engine as appropriate.

For streaming Ollama chat completions, set `stream_options.include_usage` to
`true` to receive Ollama's prompt, completion, and total token counts in the
last JSON chunk before `[DONE]`.

### 3. Engine lifecycle

The sidecar gates engine startup until model files are ready, publishes engine
arguments and wrapper helpers, supervises restarts, and combines download and
runtime health into `/livez`, `/readyz`, `/healthz`, progress, diagnostics, and
the built-in dashboard at `/`.

### 4. Router metadata

`GET /api/model-spec` exposes model identity, capability flags, pricing,
parameter rules, and engine configuration before the data plane becomes ready.
Additional control-plane endpoints report available operations, effective
engine capacity, configuration, and runtime diagnostics for Router discovery.

## Quick start

For local development, copy the example environment and start one of the
provided engine stacks:

```sh
cp deploy/compose/.env.example .env
# Set MODEL_NAME, MODEL_MODE, and MODEL_SOURCE in .env.
docker compose -f deploy/compose/ollama.yml --env-file .env up
```

Then open `http://127.0.0.1:8080/` or query the service:

```sh
curl -s http://127.0.0.1:8080/readyz
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/api/model-spec
```

The `deploy/compose/` and `deploy/k8s/` directories contain engine-specific
examples. Production deployments should pin an explicit image version instead
of using `latest`.

### FreeToken

Set `ENGINE_KIND=freetoken` to use the shared OpenAI proxy with the sibling
service `http://freetoken:1919`. FreeToken `ft serve` flags are accepted through
`ENGINE_ARGS`, including MoE placement flags and `--max-running-requests`.
Unknown flags are preserved. `--kv-reserve-tokens` does not declare a context
window or a fixed KV pool capacity.

### Strata

Set `ENGINE_KIND=strata` to proxy the sibling service `http://strata:8080`.
`ENGINE_ARGS` contains Strata **setup.py** options; `--context` and `--parallel`
declare context and concurrency. KV pool capacity remains unknown. The wrapper
uses the downloaded GGUF directory, prepares Strata's pack/MTP cache, and
relaunches the API server when Model Console changes engine arguments.

The NVIDIA manual-test chart and build instructions are in
[strataqwen38iq4xsv3/README.md](strataqwen38iq4xsv3/README.md).

### ComfyUI Studio image and video

To publish H3 Image, start `llm-init` with `ENGINE_KIND=comfyui`,
`MODEL_MODE=image_generation`, and `MODEL_NAME=h3-image`. Set `COMFY_MODELS_DIR` to the
ComfyUI weights directory. In the JSON file selected by `COMFY_APP_CONFIG`, declare
a text `apiWorkflows` entry with the Studio flow `id` (H3 uses `t2i`), its supported
`aspectRatios`, a `defaultAspect` from that list, and its `resolution` (`2K`).
For Qwen Image 2.1 use `MODEL_NAME=qwen-image-2.1`. For MiniMax H3 and FastH3
use `MODEL_MODE=video_generation`, `MODEL_NAME=minimax-h3` or `fast-h3`, and the `t2v`
flow. Declare the supported `resolutions`, the default `resolution`, and
`durationSeconds` with whole-second `default`, `min`, and `max` values.

On Olares, use the platform's internal shared API entrance for this API.
It accepts the trusted
`X-BFL-USER` context for the user who owns the task and its assets.
The model's media capabilities come from the configured workflows.

Additional `apiWorkflows` entries declare an `operation` and the Studio flow
`id`. The Chart sets `maxImages` from the selected workflow.
`edit` uses `inputs.images` and an optional `inputs.mask`. `first_last_frame`
uses ordered `inputs.images`, starting with the first frame. `reference`
uses reference `inputs.images` or one `inputs.video`, with optional
`inputs.audio`. Use Base64 data URLs. Inputs may total up to 20 MiB decoded,
with a 10 MiB limit per image. The video workflows apply their own clip
duration limits.

llm-init merges the workflow capabilities from `GET /api/engine-spec` into
`GET /api/model-spec` and reports readiness at `GET /api/progress`. The internal
`POST /v1/generations` route accepts the canonical media request and returns
HTTP 202 with the task ID. Router polls `GET /v1/generations/{id}` and streams
the result from `GET /v1/generations/{id}/content?output_id=…`. Easy UI shows
the same job.

For a weight-download console, start `llm-init comfyui`. This entrypoint
serves download progress and model-group management.

### ACE Music

Start `llm-init` with `ENGINE_KIND=comfyui`, `MODEL_MODE=music_generation`,
`MODEL_NAME=ace-music-v1-flash` and `ACEMUSIC_URL=http://127.0.0.1:23765`.
Set `COMFY_APP_CONFIG` and `COMFY_MODELS_DIR` for the weight downloader.
Music uses the file list without requiring Studio workflows. The daemon can
start once `GET /api/status` reports a nonempty `models.items` and
`models.state == "done"`. The console reports ready once the weights and
the daemon are ready. An active generation leaves readiness unchanged.

Use one console per daemon. Persist `RUN_DIR` alongside the daemon's library.
The console keeps ownership, generation receipts and download mappings in
`RUN_DIR/acemusic`. Restore both stores together. Songs without a recorded
owner stay hidden. Keep the following listeners separate.

* The internal API on port 8090 accepts Router requests with a trusted
  `X-Caller-Appid`. Send `delegated_user` in the body of `POST /v1/generations`
  and in the query for status, content and cancellation. Retrying a submission
  with the same `Idempotency-Key` and payload returns the original ID.
  Poll `GET /v1/generations/{id}` until terminal, including after a
  `DELETE` that returned HTTP 202. Stream audio from
  `GET /v1/generations/{id}/content`. The default format is MP3.
* The browser proxy listens on `ACEMUSIC_WEB_PROXY_ADDR` (default
  `127.0.0.1:8091`). Route browser `/api/` requests to its `/web-api/`
  prefix. The gateway must overwrite `X-BFL-USER` with the authenticated
  user. Rewrite a verified same-origin browser Origin to the daemon's
  origin and reject foreign origins. Keep the daemon private.

| Setting | Default | Meaning |
| --- | --- | --- |
| `ACEMUSIC_IDEMPOTENCY_TTL` | `168h` | Keep at least as long as Router retains requests |
| `ACEMUSIC_MAX_API_QUEUED` | `8` | Waiting API jobs |
| `ACEMUSIC_MAX_PER_USER_PENDING` | `3` | Unfinished generation jobs per user across both interfaces |
| `ACEMUSIC_MAX_WEB_GPU_OPS` | `1` | Concurrent browser GPU operations. Score transcription always runs exclusively |
| `ACEMUSIC_LEGACY_OWNER` | unset | Trusted account that owned the personal installation |
| `ACEMUSIC_LEGACY_DIR` | unset | Absolute path to that installation's ACE `outputs/versions` directory |

Keep both options set together across installs, scaling and upgrades. The
console indexes retained personal songs, workspaces and playlists once. On
first library or history access, ACE moves the owner's old default songs into
their private workspace by updating metadata. Audio stays in place.

Back up `RUN_DIR/acemusic` and the ACE library together, including the hidden
`.acemusic-shared` marker. An existing index takes precedence. If only the
marker remains, the console stops instead of assigning shared songs to one
account. Restore the backup. A shared library predating the marker needs its
original index to distinguish it from personal data.

If the console restarts mid-submission without a confirmed session ID, the
job fails with `submission_unknown` to avoid automatic duplicate generation.
Check the library before submitting with a new key. If the connection drops
after an encode or transcription request is sent, the console pauses new GPU
work for 30 seconds. After a restart, the remaining pause is capped at 30 seconds.

If ACE confirms completion but neither events nor history provide a measured
duration after 30 seconds of retries, the download remains available and
the console omits audio seconds from the result.

## Development

Go 1.23 or newer is required by the module. The release and security checks use
the Go version pinned in CI.

```sh
make build          # build bin/llm-init
make test           # race-enabled unit tests
make test-download  # offline download matrix
make test-wrappers  # wrapper tests
make lint           # golangci-lint
make verify         # local release gates
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributor workflow and testing
details.

## License

Model Console is licensed under the
[GNU Affero General Public License v3.0](LICENSE).
