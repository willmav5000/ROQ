# Security Policy

## Supported Versions

ROQ is under active development. Security fixes are applied to the latest commit on the `main` branch.

| Version / Branch | Supported |
|---|---|
| `main` (latest) | Yes |
| Older commits / snapshots | No (please update to `main`) |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Instead, please report them privately using one of the following channels:

1. **GitHub Private Vulnerability Reporting (Preferred)**: Open a draft security advisory at [https://github.com/willmav5000/ROQ/security/advisories/new](https://github.com/willmav5000/ROQ/security/advisories/new).
2. **Email**: Send a detailed report to `willmav5000@gmail.com` with the subject prefix `[ROQ Security]`.

Please include:
- A clear description of the vulnerability and its potential impact.
- Exact reproduction steps, minimal proof-of-concept input (e.g., crafted HTTP request, malformed `.roq` header, or media payload), and affected file paths if known.
- Your environment details (OS, ROCm version, GPU model, build flags, and `roq-serve` / `roq-cli` arguments).

### Response Expectations

- **Initial acknowledgement**: Within 72 hours.
- **Triage & severity assessment**: Within 7 days.
- **Fix & coordinated disclosure**: We aim to ship fixes on `main` promptly and will coordinate disclosure timing and reporter credit with you before publishing an advisory.

---

## Scope

### In Scope

- **`roq-serve` HTTP/SSE Server (`src/engine/main_serve.cpp`)**: Request parsing, chunked transfer handling, Bearer API key validation (`--api-key` / `--api-key-file`), SSE streaming, and denial-of-service / resource exhaustion bugs.
- **Binary Container & Model Parsers**: `.roq` container parsing (`src/common/format_io.cpp`), SafeTensors reader (`src/common/safetensors_reader.cpp`), JSON parser (`include/roq/json.h`), and tokenizer loaders (`src/engine/tokenizer.cpp`, `src/engine/tekken_tokenizer.cpp`) when handling untrusted files.
- **Media Decoders & Fetchers (`src/engine/media_codec.cpp`, `third_party/stb_image.h`)**: Image, audio, and video decoding, path/URL/data-URI handling, and external decoder invocations (`ffmpeg`, `curl`, etc.) — including path traversal, SSRF, command injection, or memory corruption.
- **GPU Kernel Memory Safety**: Out-of-bounds VRAM/GTT reads or writes triggered by crafted prompt lengths, batch inputs, or tensor shapes.

### Out of Scope

- Content, accuracy, alignment, or hallucinated outputs produced by third-party LLM checkpoints served through ROQ.
- Vulnerabilities requiring prior local root access or arbitrary code execution on the host machine.
- Performance regressions or hardware instability caused by overclocking, undervolting, or unsupported drivers.

---

## Security Hardening Recommendations

When deploying `roq-serve`:

- **Bind locally by default**: Use `--host 127.0.0.1` unless you intentionally expose the API across a trusted network or behind a TLS-terminating reverse proxy.
- **Require authentication on network interfaces**: Always enable `--api-key` or `--api-key-file` when binding to `0.0.0.0`.
- **Treat `.roq` checkpoints and media inputs from untrusted sources carefully**: Validate file provenance and restrict outbound network access if serving untrusted image/video/audio URLs.
- **Isolate untrusted workloads**: Run `roq-serve` under an unprivileged system user with access limited to the model directory and GPU render nodes (`/dev/kfd`, `/dev/dri`).
