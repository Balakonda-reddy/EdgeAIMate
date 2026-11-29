# EdgeAIMate

**Meet EdgeAIMate, your private AI assistant that runs entirely on your own machine.**

EdgeAIMate is a chat and code assistant built with Streamlit and [Ollama](https://ollama.com). The model runs locally, so your prompts are not sent to a cloud AI service. It needs no GPU: it is built and tested on a 2 vCPU, 8 GiB RAM, CPU-only Linux server using small quantized models.

> Status: early release (v0.1). EdgeAIMate is a chat assistant with a Code mode. It does not read your files, run code or edit projects.

![EdgeAIMate demo](docs/demo.gif)

## Why EdgeAIMate

- **Private by default:** the app and the model both run on your machine, and the app listens on `127.0.0.1` only.
- **Runs on modest hardware:** works on a CPU-only server with small models.
- **Swappable backend:** the UI talks to a small `ModelProvider` interface, so another backend (for example vLLM) can be added without changing the UI.
- **Simple to read:** a few small Python files and mocked-HTTP tests.

## Quick start

Prerequisites: Linux, Python 3.10+ with `venv`, and Ollama running locally.

```bash
ollama pull qwen2.5:0.5b
git clone https://github.com/Balakonda-reddy/EdgeAIMate.git
cd EdgeAIMate
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Then open `http://127.0.0.1:8501`.

## Features

- **Chat and Code modes:** a toggle at the top of the sidebar. Each mode sends a short system prompt (general assistant, or programming assistant) with the conversation.
- **Separate history per mode:** the sidebar lists past conversations for the selected mode only. "New chat" starts a fresh conversation in that mode. History is kept in the browser session and is lost on page refresh.
- **Model selector:** below the message box. `Auto` uses `OLLAMA_MODEL`; the other entries are the models installed in Ollama.
- **Streaming replies** with clear errors when Ollama is down, the model is missing, or a request times out.

## Architecture

```
Browser -> Streamlit (app.py) -> ModelProvider interface (providers/base.py)
                                      -> OllamaProvider -> Ollama HTTP API (127.0.0.1:11434)
```

```
EdgeAIMate/
├── app.py                       # Streamlit UI and styling (no backend-specific code)
├── providers/
│   ├── __init__.py              # get_provider(): reads env vars, picks backend
│   ├── base.py                  # ModelProvider interface and error types
│   └── ollama_provider.py       # Ollama HTTP client (health, list models, streaming chat)
├── tests/test_ollama_provider.py  # mocked-HTTP tests, no live Ollama needed
├── docs/demo.gif                # demo shown at the top of this README
├── .env.example
├── requirements.txt
├── LICENSE
└── README.md
```

## Prerequisites

- Linux with Python 3.10+ (tested with Python 3.14), `python3-venv` and `python3-pip`
- Ollama installed and running on `127.0.0.1:11434`
- A pulled model. Default: `qwen2.5:0.5b` (about 400 MB on disk)

```bash
ollama --version
ollama pull qwen2.5:0.5b
curl http://127.0.0.1:11434/api/tags
```

## Setup

Run from the repository root (`EdgeAIMate/`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. On a remote machine, use an SSH tunnel instead of opening the port:

```bash
ssh -L 8501:127.0.0.1:8501 <user>@<host>
```

Stop with `Ctrl+C`, or `pkill -f "streamlit run app.py"` if it runs in the background.

Health check: `curl http://127.0.0.1:8501/_stcore/health` returns `ok`.

## Configuration

Environment variables (see `.env.example`). Streamlit does not load `.env` by itself; export the values or run `set -a; . ./.env; set +a` first.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | Backend to use |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama API address |
| `OLLAMA_MODEL` | `qwen2.5:0.5b` | Model name |
| `REQUEST_TIMEOUT_SECONDS` | `120` | Read timeout for Ollama requests (connect timeout is fixed at 5 s) |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests mock all HTTP calls and cover health, model-not-installed, unavailable backend, timeout, invalid responses, streaming and config parsing.

## Verified

Checked on Ubuntu with Python 3.14, Streamlit 1.67 and `qwen2.5:0.5b`:

- 18 unit tests pass (mocked HTTP).
- Streamlit starts on `127.0.0.1:8501` and `/_stcore/health` returns `ok`.
- Chat through the UI returns a reply, and history survives reruns (headless `streamlit.testing` runs).
- Chat and Code histories are separate: switching modes hides the other mode's conversations and switching back shows them again.
- Picking a specific model in the selector works and returns a reply.
- Unreachable Ollama (wrong URL) and a missing model each show a clear error when a message is sent.

Not tested: a real read timeout, stopping the Ollama service while the app runs, and automated browser tests. The layout (mode toggle, selectors inside the message box) is custom CSS and may shift after a Streamlit upgrade.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Cannot reach Ollama" error after sending a message | `systemctl status ollama`; check `OLLAMA_BASE_URL` |
| `TypeError` or other odd errors after editing files in `providers/` | Restart Streamlit; it reloads `app.py` but not imported modules |
| Page refused to connect from another machine | The app listens on `127.0.0.1` only; use the SSH tunnel above |
| "Model ... is not installed" | `ollama pull <model>` and make sure `OLLAMA_MODEL` matches `ollama list` |
| "did not respond in time" | Raise `REQUEST_TIMEOUT_SECONDS` or use a smaller model |
| Port 8501 in use | `ss -ltn \| grep 8501`, stop the other process or use another `--server.port` |
| `ensurepip is not available` | `sudo apt install python3-venv python3-pip` |

## Limitations (CPU-only, 2 vCPU, 8 GiB RAM)

- CPU-only inference is slow. Only small quantized models (roughly 0.5B to 3B parameters) are practical.
- The first request after idle is slower because the model must load into RAM.
- There is no swap; a model that is too large risks being killed for lack of memory.
- Streamlit and Ollama share the two vCPUs, so replies slow down when both are busy.
- No measured benchmarks are recorded here yet.
- Conversation history is kept in memory for the browser session only; nothing is saved to disk.
- It is a chat assistant, not an autonomous coding agent: it cannot access files or run commands.

## Upcoming improvements

EdgeAIMate is being taken from a personal project toward production level. The next versions focus on the **operations side** (how the app is packaged, deployed, scaled and run) rather than on new app features. None of these are in the current release:

**Platform and operations (priority)**
- [ ] **Docker:** containerize the app and run Ollama as a separate service with Docker Compose, so setup is one command.
- [ ] **Kubernetes:** deploy and scale the app on Kubernetes to handle more traffic.
- [ ] **vLLM:** serve models with vLLM as an optimized inference backend, behind the existing provider interface.
- [ ] **Production readiness:** the supporting pieces needed to run it reliably, such as health checks, resource limits, monitoring and deployment automation. Details to be decided as the work progresses.

**App features (later)**
- [ ] **UI:** a richer front end, for example with React.
- [ ] **Saved history:** keep conversations across page refreshes.

Plans may change. Progress is tracked in this list and in the repository's issues.

## License

MIT. See [LICENSE](LICENSE).
