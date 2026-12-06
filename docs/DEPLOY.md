# Deploying with Docker

```
git clone https://github.com/carwilki/CS410_Project && cd CS410_Project
docker compose up
# open http://localhost:8000 once the `app` container logs "Serving"
```

The browser shows the same Textual TUI as `uv run python main.py`, served by
[textual-serve](https://github.com/Textualize/textual-serve). Each browser tab starts its own
`python main.py`. The indexes are a prebuilt 200,000-narrative sample of the CFPB complaint database
([CFPB](https://www.consumerfinance.gov/data-research/consumer-complaints/)), downloaded on first start.
Facts and measurements are in `docs/DECISIONS.md` DP1–DP9, checked 2026-12-06.

## Services (`docker-compose.yml`)
| Service | Runs | Notes |
|---|---|---|
| `ollama` | [ollama/ollama](https://hub.docker.com/r/ollama/ollama), CPU only | Models in volume `cfpb_ollama_models`. Healthcheck: `ollama list` |
| `models` | one-shot `docker/models.py` | Downloads the nomic-embed-text-v1.5 Q4_K_M GGUF from [Hugging Face](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF), checks its sha256, and creates `nomic-embed-v1.5-q4` with the [Ollama create API](https://docs.ollama.com/api/create) (num_ctx 2048). Then pulls [gemma4](https://ollama.com/library/gemma4) generator/judge |
| `assets` | one-shot `main.py bootstrap --fetch` | Downloads the release asset, checks its sha256, extracts it safely and verifies the counts. Writes into volume `cfpb_data` |
| `app` | `docker/serve.py` on port 8000 | Starts after `models` and `assets` [complete successfully](https://docs.docker.com/compose/how-tos/startup-order/) |
| `models-judge26b`, `app-judge26b` | profile `judge26b` | Pull `gemma4:26b-a4b`; app with that judge (replaces `app`) |
| `app-hostgpu` | profile `hostgpu` | App only, pointed at a host model server (replaces `ollama`, `models`, `app`) |

Volumes: `cfpb_data` holds the indexes and can be replaced. `cfpb_state` holds what you keep: `admin/` ratings,
`hyde_logs/`, `logs/` and the cached GGUF. To re-fetch the indexes: `docker compose down && docker volume rm cfpb410_cfpb_data`.

## Profiles ([Compose profiles](https://docs.docker.com/compose/how-tos/profiles/))
`.env` sets `COMPOSE_PROFILES=cpu`. A `--profile` flag replaces it (observed, DP6).
- `cpu` (default): Ollama in Docker with `gemma4:e2b` as generator and judge.
- `judge26b`: as `cpu`, but the judge is `gemma4:26b-a4b` (about 18 GB download; needs a much larger memory allowance).
  `docker compose --profile judge26b up`
- `hostgpu` (developer option): no Ollama container. The app uses a GPU model server on the host (e.g. LM Studio or a native Ollama).
  For a host Ollama: `CFPB_PROVIDER_NAME=ollama CFPB_PROVIDER_URL=http://host.docker.internal:11434/v1 docker compose --profile hostgpu up`.
  The host Ollama must have an embedder created from the same GGUF (see `docker/models.py`). Without these variables,
  the profile targets the developer's LM Studio at `http://host.docker.internal:1234/v1` with the `config.yaml` model ids
  (README Appendix). A hybrid search took about 6.4 s with the host GPU (DP8).

## Environment variables
| Variable | Default | Effect |
|---|---|---|
| `CFPB_GENERATOR` | `gemma4:e2b` | HyDE generator. `gemma4:e4b` is opt-in (needs ≥12 GiB for Docker) |
| `CFPB_JUDGE` | `gemma4:e2b` | LLM judge (`:judge` in the TUI) |
| `COMPOSE_PROFILES` | `cpu` (`.env`) | Profile to start |
| `CFPB_EMBEDDER` | preset | `hostgpu` only. Query embedder id. It must serve the index's weights (DP1) |
| `CFPB_PROVIDER_NAME` / `CFPB_PROVIDER_URL` | `lmstudio` / `http://host.docker.internal:1234/v1` | `hostgpu` only (`cpu` and `judge26b` always use `ollama` / `http://ollama:11434/v1`). OpenAI-compatible server; the name selects `provider.presets` in `config.yaml` |
| `CFPB_ASSET_URL` | `deploy.asset_url` (GitHub release v1.0) | Index asset: http(s), `file://` or a path. The `.sha256` file is expected at `<url>.sha256` |
| `CFPB_ASSET_DIR` | `./docker/no-asset` | Host dir mounted read-only at `/asset`, for a local asset: `CFPB_ASSET_DIR=$PWD/artifacts/release CFPB_ASSET_URL=file:///asset/cfpb_sample200k.tar.gz` |
| `CFPB_DATA_ROOT` | `/data` in the image | Root for every `paths:` entry |
| `CFPB_PORT` | `8000` | Host port (also sets the page's websocket URL) |
| `OLLAMA_NUM_PARALLEL` | `5` | Concurrent requests per model; HyDE sends 5 at once ([Ollama FAQ](https://docs.ollama.com/faq)) |
| `OLLAMA_CONTEXT_LENGTH` | `2048` | Per-request context. The 4096 default × 5 slots got the runner OOM-killed next to one tab (DP9) |
| `CFPB_EXTRA_MODELS` | empty | Comma-separated extra Ollama models for `models` to pull |

The same `CFPB_*` overrides work natively (`cfpb_hyde/config.py`). Gemma 4 thinking is turned off with
`reasoning_effort: "none"`, which [Ollama supports](https://docs.ollama.com/api/openai-compatibility) (DP2).

## First start, disk and memory (measured on an M5 Max, Docker VM 7.7 GiB / 18 CPUs; DP7, DP8)
- Downloads: app image build (~3.3 GB image; the CPU-only torch comes from the [PyTorch CPU index](https://docs.astral.sh/uv/guides/integration/pytorch/)),
  `ollama/ollama`, `gemma4:e2b` 4.6 GB, GGUF 84 MB, index asset 622 MiB (737 MB extracted). Allow about 12 GB of free disk.
- Time: dominated by the downloads. Once downloaded, fetch + verify takes about 15 s, and each tab loads the indexes in about 4 s.
- Query latency on CPU (gemma4:e2b, DP9): BM25 about 0.01 s; HyDE median 11.8 s (9.1–15.7 s); hybrid median 11.8 s (8.2–16.9 s); the first HyDE after a model load about 23 s. gemma4:e4b: 20–28 s per HyDE (DP7).
- Fresh clone to a running app: 107 s with a warm build cache and a fast connection (DP9). Without a build cache, expect roughly 10–30 min, dominated by the image build, the model pulls and the 622 MiB index download.
- RAM: Ollama with e2b about 4.6 GiB; each open browser tab about 2 GiB. Use **one tab** with Docker Desktop's
  default allowance. For more tabs or `gemma4:e4b`, raise the memory to ≥12 GiB
  ([Docker Desktop settings](https://docs.docker.com/desktop/settings-and-maintenance/settings/), Resources).

## Troubleshooting
- **Page loads but the terminal stays blank or disconnects.** The container ran out of memory; close other tabs or raise
  Docker's memory. Check with `docker stats`.
- **Searches fail with HTTP 500 from `ollama:11434`.** The Ollama runner was OOM-killed
  (`docker inspect cfpb410-ollama-1 --format '{{.State.OOMKilled}}'`). Keep one tab open. If memory stays high
  after closing tabs, a tab process may have lingered (seen once, DP9): `docker compose restart app`.
- **`app` never starts.** One of the one-shots failed: `docker compose logs models assets`. A sha256 mismatch means a
  corrupt or partial download; rerun `docker compose up`.
- **"Search failed … 500" on `hostgpu`.** The host server returned an error (seen with LM Studio while it was
  swapping models); retry, or check that the models are loaded.
- **Embedder mismatch warning in the TUI.** `CFPB_EMBEDDER` names a model not listed in `models.embedder_aliases`.
  The library `nomic-embed-text` (F16) is intentionally not accepted (DP1).
- **Port 8000 busy.** Run `CFPB_PORT=8080 docker compose up` and open http://localhost:8080.
- **Building from the full data instead.** Mount `data/` (CCDB_Export_*.zip) and run
  `main.py bootstrap --sample N` (embeds N narratives on CPU; slow). `complaints.csv.zip` has no narrative
  column and is refused (DP4).

## Health check without a browser
`docker compose exec app python docker/smoke_ws.py` opens a tab over the websocket, runs one hybrid search,
and exits 0 on success.

## References
- [textual-serve](https://github.com/Textualize/textual-serve), version 1.1.3 on [PyPI](https://pypi.org/project/textual-serve/)
- [Ollama OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility), [thinking](https://docs.ollama.com/capabilities/thinking), [create API](https://docs.ollama.com/api/create), [FAQ](https://docs.ollama.com/faq)
- [ollama/ollama image](https://hub.docker.com/r/ollama/ollama); [gemma4 tags](https://ollama.com/library/gemma4)
- [nomic-embed-text-v1.5-GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)
- [uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/); [uv in Docker](https://docs.astral.sh/uv/guides/integration/docker/)
- [openjdk-21-jre-headless (Debian trixie)](https://packages.debian.org/trixie/openjdk-21-jre-headless)
- [Compose profiles](https://docs.docker.com/compose/how-tos/profiles/); [Compose startup order](https://docs.docker.com/compose/how-tos/startup-order/)
- [Docker Desktop settings](https://docs.docker.com/desktop/settings-and-maintenance/settings/)
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
