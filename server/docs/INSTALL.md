<h1 align="center">Server Installation Guide (ROCm)</h1>
<p align="center">From environment setup to a running service, in five steps, on an AMD Radeon RX 9070 XT.</p>
<p align="center"><strong>English</strong> · <a href="INSTALL.zh-CN.md">简体中文</a> (upstream NVIDIA guide)</p>
<p align="center"><a href="../../README.md#quick-start">Quick start</a> · <a href="../README.md">Server</a> · <a href="CONFIGURATION.md">Configuration</a> · <a href="../../client/docs/INSTALL.md">Client installation</a></p>

> **ROCm-only fork.** This server runs on AMD RDNA4 GPUs (gfx1200 / gfx1201) through ROCm, and has been adapted for the **Radeon RX 9070 XT**. The NVIDIA paths (Hopper FA3, Blackwell CuTe DSL prefill, two-GPU tensor parallelism) have been removed.

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="20%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Check</strong></a><br><sub>GPU</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Install</strong></a><br><sub>Python</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>Model</strong></a><br><sub>Weights</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>04</sub><br><a href="#step-4"><strong>Start</strong></a><br><sub>Warmup</sub></p></td>
    <td width="20%" align="center" valign="top"><p align="center"><sub>05</sub><br><a href="#step-5"><strong>Verify</strong></a><br><sub>HTTP</sub></p></td>
  </tr>
</table>

> By default, the game and Client run on Windows, with Server in WSL2 on the same PC. Run these commands from `server/` in the **WSL2 Ubuntu terminal**.

<a id="script-install"></a>

<details>
<summary>Quick installation: use the script (recommended)</summary>

Set up WSL2, the AMD Adrenalin driver and ROCm for WSL ([step 1](#step-1)) and download the complete checkpoint ([step 3](#step-3)), then run from `server/` in WSL2:

```bash
bash install.sh --model-path /path/to/model
bash start.sh --idle-reset-secs 3600
```

`install.sh` installs the environment and `start.sh` starts Server; continue to [step 5](#step-5) to verify it. See [step 2 notes](#installer-notes) for installer options and [step 4 notes](#launch-notes) for checkpoint changes, memory issues and logs.

</details>

<a id="step-1"></a>

## 1. Check Environment

| Item | Requirement |
|---|---|
| OS | Linux `x86_64`; the default same-PC setup uses WSL2 (Ubuntu 24.04) on Windows 11 |
| GPU | AMD Radeon RX 9070 XT (RDNA4, `gfx1201`); other RDNA4 cards (`gfx1200`) may work but are untested |
| Driver | A recent AMD Software: Adrenalin Edition driver on Windows with WSL support |
| ROCm | ROCm for WSL installed inside WSL2 (`/opt/rocm`, with `rocminfo`) |
| Python | 3.12 (installed by `install.sh`) |
| Build tools | C compiler (Triton builds a small launcher per kernel) |
| VRAM | 16 GB on the RX 9070 XT, shared with the game; see the memory notes below |

```bash
uname -sm
cat /opt/rocm/.info/version
rocminfo | grep -E 'Marketing Name|gfx'
```

> **Completion check**
>
> `rocminfo` lists `gfx1201` and `AMD Radeon RX 9070 XT`.

<details>
<summary>Notes: ROCm on WSL2, hardware and memory</summary>

**ROCm on WSL2**

Follow AMD's [ROCm on Radeon and Ryzen](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/) WSL installation guide: install the Adrenalin driver on Windows, then install the ROCm WSL runtime inside Ubuntu (`amdgpu-install -y --usecase=wsl,rocm --no-dkms`). Do not install a Linux `amdgpu` kernel driver inside WSL2: ROCm reaches the GPU through the Windows driver (`/dev/dxg`). Check the [WSL support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html) for the ROCm and PyTorch versions AMD supports for your card.

The PyTorch ROCm wheels bundle their own HSA runtime, which cannot reach the GPU through `/dev/dxg`. As AMD's guide describes, `install.sh` removes `torch/lib/libhsa-runtime64.so*` on WSL2 so that the ROCm WSL runtime is used (set `KEEP_TORCH_HSA=1` to skip this).

**Share resources with the game**

The game and inference share the GPU and its 16 GB of VRAM. The model weights (FP8) take most of the server's memory; the KV cache grows with `MAX_LEN`. Start with `MAX_LEN=65536` (or lower) when a game is running, and lower in-game texture settings if the game runs out of memory. Check `/health` and the game's VRAM use during warmup and play.

**Backends**

- **Attention**: PyTorch `scaled_dot_product_attention` (`ATTENTION_BACKEND=sdpa`, default). `ATTENTION_BACKEND=fa2` uses the ROCm Triton build of flash-attn if you install it.
- **FP8 GEMMs**: `torch._scaled_mm` through hipBLASLt. Each scaling mode is checked once at startup; a mode that hipBLASLt does not support on this GPU falls back to a BF16 matmul (correct, slower). `python -m sash.check_install --smoke` reports the path in `fp8_mm`.
- **KV cache**: paged FP8 (`e4m3fn`, the OCP format RDNA4 supports natively) with Triton decode kernels. `KV_CACHE_DTYPE=bf16` doubles KV memory.
- **Kernels**: Triton (`pytorch-triton-rocm`). Block sizes were tuned on NVIDIA GPUs and are being retuned for RDNA4.

Related settings are in [appendix G: KV cache and compute backends](CONFIGURATION.md#hardware).

</details>

<a id="data-drive"></a>
<a id="storage"></a>

<details>
<summary>Notes: project paths, caches and WSL storage</summary>

**Project and model paths**

Windows and WSL use different path formats; run `wslpath 'absolute Windows path'` in Ubuntu to obtain the corresponding Linux path. Keep the server's `.venv` and caches on the WSL filesystem when possible: files under `/mnt/c/...` are much slower to read from WSL2.

**Environments and caches**

The installer keeps downloaded Python runtimes, uv / pip caches and temporary files in `server/.install-cache/`, with the virtual environment in `server/.venv/`. The startup script also defaults Hugging Face, Triton and MIOpen caches to `server/.install-cache/`; environment variables can override these paths.

**Custom WSL storage (optional)**

To move an existing distribution, save your work and exit WSL programs, then run in Windows PowerShell with an unused destination:

```powershell
wsl --update
wsl --shutdown
wsl --manage Ubuntu-24.04 --move "<destination>"
```

</details>

<a id="step-2"></a>

## 2. Install Dependencies

**Create the environment**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging
```

**Install PyTorch for ROCm and the project dependencies**

Use the PyTorch ROCm index that matches your ROCm version (for example `rocm7.1` for ROCm 7.1). The ROCm torch wheel brings `pytorch-triton-rocm`; do not also install the NVIDIA `triton` wheel, which provides the same module.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.1
python -m pip install -e .
# WSL2 only: use the ROCm WSL runtime instead of the HSA runtime bundled in the wheel.
rm -f "$(python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent / "lib")')"/libhsa-runtime64.so*
```

**Check the installation**

Check dependencies and GPU kernels. Model weights are not needed yet:

```bash
python -m sash.check_install --smoke
```

> **Completion check**
>
> The command exits successfully and its output includes `"gfx": "gfx1201"` and `"gpu_smoke": "passed"`.

<a id="installer-notes"></a>

<details>
<summary>Notes: installer options and behavior</summary>

The script checks the ROCm runtime and that `rocminfo` reports an RDNA4 GPU, installs build tools on Ubuntu 22.04 / 24.04 `x86_64`, creates a Python 3.12 environment, installs PyTorch for ROCm and the pinned dependencies, and runs the GPU smoke test. It does not install ROCm itself. System package installation requires `sudo` privileges.

| Variable | Effect |
|---|---|
| `ROCM_PATH` | ROCm installation (default `/opt/rocm`) |
| `TORCH_INDEX_URL` | PyTorch wheel index (default `https://download.pytorch.org/whl/rocm<major.minor>` from `/opt/rocm/.info/version`) |
| `TORCH_VERSION` | Pin a torch version |
| `PYTHON_VERSION` | Python for `server/.venv` (default `3.12`) |
| `KEEP_TORCH_HSA=1` | On WSL2, keep the HSA runtime bundled in the torch wheel |

Model and ROCm paths are saved in `.install-cache/launch.env`, excluded from version control. A failed step stops the installer; fix the issue and rerun. Existing environments are not deleted.

</details>

<details>
<summary>Notes: GPU checks</summary>

`--smoke` requires the GPU but does not load model weights. It reports which path each FP8 GEMM mode takes (`fp8_mm`), checks SDPA attention against a float32 reference, appends to and decodes from the paged FP8 KV cache with the Triton kernels (and compares the result to a reference), runs the causal convolution, and captures and replays a HIP graph.

In a build environment without a GPU, use `--imports-only` to check dependency imports:

```bash
python -m sash.check_install --imports-only
```

</details>

<a id="step-3"></a>

## 3. Prepare Model

**Model download:** [Lumine2](https://huggingface.co/LumineResearch/Lumine2) or [Lumine2-EN](https://huggingface.co/LumineResearch/Lumine2-EN) on Hugging Face. Both use the same server; see the model notes in the [README](../../README.md#prepare). For example:

```bash
hf download LumineResearch/Lumine2 --local-dir ~/models/Lumine2
```

Replace the path with your local model checkpoint directory. It must contain `config.json`, safetensors weights and tokenizer/processor files.

```bash
export MODEL_PATH=/path/to/local/model
ls "$MODEL_PATH/config.json"
```

> **Completion check**
>
> The command prints the path to `config.json`, and all model files have finished downloading. For automatic downloads, use the alternative in this step's notes.

<details>
<summary>Notes: model downloads, prompts and draft vocabulary</summary>

**Automatic download**

After step 2, `start.sh` can download a checkpoint from Hugging Face and start the server, replacing steps 3 and 4. Replace `owner/repo` with an accessible model repository:

```bash
env -u MODEL_PATH MODEL_REPO=owner/repo bash start.sh --port 8000
```

Set `MODEL_REVISION` (revision) and `MODEL_CHECKPOINT` (checkpoint subdirectory) if needed. Wait for download, loading and warmup to finish; continue to step 5 once the listening message described in step 4 appears.

**System prompt**

Clients must send the system prompt themselves; `sash/assets/default_prompt.txt` is the template used during training. See the [API request example](API.md#using-the-server) for usage.

**Draft vocabulary**

The shortlist defaults to `sash/assets/draft_vocab.json`. Override it with `DRAFT_VOCAB`, or set `DRAFT_VOCAB=0` to use the full vocabulary.

See [appendix A](CONFIGURATION.md#model) for model paths and capacity, and [appendix D](CONFIGURATION.md#mtp) for draft vocabularies.

**Other settings**

The full list of runtime environment variables, defaults and descriptions is in the [configuration appendix](CONFIGURATION.md).

</details>

<a id="step-4"></a>

## 4. Start Server

Run in the same terminal, using the default configuration for the first launch:

```bash
bash start.sh --port 8000
```

Startup checks dependencies, loads the model and runs warmup. Warmup still needs to finish after `Model ready.` appears.

> **Completion check**
>
> The terminal shows `Uvicorn running on ...:8000`. Leave this terminal running.

<a id="launch-notes"></a>

<details>
<summary>Notes: later sessions, checkpoint changes, memory and logs</summary>

For later sessions, run `bash start.sh --idle-reset-secs 3600` in this directory. Stop and restart any running service after changing checkpoints. Rerun the installer to save a different checkpoint, or temporarily override it with `MODEL_PATH=/new/path bash start.sh`; an explicit `MODEL_REPO` still supports checkpoint downloads.

The game and model share the RX 9070 XT's 16 GB on one PC. Start with `MAX_LEN=65536 bash start.sh --idle-reset-secs 3600`; if startup or the game runs out of memory, try `MAX_LEN=32768`, then run Client with Python on Windows to connect to that service. Server output appears in the current terminal; when launched from `client/`, Client saves logs in `client/execution_data/`.

</details>

<details>
<summary>Notes: operating modes and direct startup</summary>

**Python interpreter**

`start.sh` uses `.venv/bin/python` when available, otherwise `python3`. Set `VENV_DIR=/path/to/venv` to select another environment, or `PYTHON_BIN=/path/to/python` to select the interpreter directly; `PYTHON_BIN` takes precedence.

**Defaults**

Context capacity is `131072` tokens with `T=4` Multi-Token Prediction (MTP). `--reasoning` is enabled by default.

| Parameter | Default |
|---|---|
| `--reasoning-history-rounds` | `15` |
| `--action-window-frames` | `120` |
| `--force-thinking-steps` | `120` |

**Reasoning mode**

Each new thought clears the action frames and is folded into the reasoning prefix. The defaults produce sawtooth window growth and reset. Set `--force-thinking-steps -1` to disable forced thinking and evict action frames with a sliding window when its capacity is exceeded. To specify the defaults explicitly:

```bash
MODEL_PATH=/path/to/local/model bash start.sh \
  --reasoning-history-rounds 15 \
  --action-window-frames 120 \
  --force-thinking-steps 120
```

**Action-only mode**

`--no-reasoning` disables thoughts, generates actions only and keeps a sliding window of the most recent 135 frames:

```bash
MODEL_PATH=/path/to/local/model bash start.sh \
  --no-reasoning --action-window-frames 135
```

**Direct startup**

After checking dependencies and preparing the local model, you can also run the server module directly:

```bash
MODEL_PATH=/path/to/local/model python -m sash.server --port 8000
```

Look up [context and reasoning history](CONFIGURATION.md#context), [sampling](CONFIGURATION.md#sampling) or [command-line flags](CONFIGURATION.md#command-line) in the appendix.

</details>

<a id="step-5"></a>

## 5. Check Service

Open a **second terminal on the same machine** and run:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

> **Completion check**
>
> The response is JSON containing `"status": "ok"` and `"engine": "sash"`.

Installation is complete. Send your first request using the [API example](API.md#using-the-server), or explore the [configuration appendix](CONFIGURATION.md).

<details>
<summary>Notes: extended verification and developer tests</summary>

These extended checks are optional. Stop the server first, then run the checks you need in the Python environment from step 2. Dependency import and GPU smoke-test coverage is described in the step 2 notes.

Diagnostic switches and their meanings are in [appendix I: diagnostics and auditing](CONFIGURATION.md#diagnostics).

**Zero-JIT warmup check**

Requires a GPU and model weights. `--verify-warmup` loads the model, runs warmup and checks that no new Triton compilation occurs afterward:

```bash
MODEL_PATH=/path/to/local/model STRICT_NO_POST_WARMUP_JIT=1 \
  python -m sash.check_install --verify-warmup
```

**Unit tests**

No model weights are required. Leave `MODEL_PATH` unset, or test discovery also loads the model for `tests/test_server.py`:

```bash
env -u MODEL_PATH python -m unittest discover -s tests -v
```

These cover configuration, special tokens, action grammar and validation, reasoning history and cache bookkeeping, HTTP endpoints and decode retries on CPU fakes, plus Triton kernel tests when the corresponding GPU is available.

**Triton kernel self-tests and server-logic smoke test with the full model**

Require a GPU and `MODEL_PATH`:

```bash
MODEL_PATH=/path/to/local/model python -m unittest tests.test_kernels -v
MODEL_PATH=/path/to/local/model MAX_LEN=131072 \
  python tests/test_server.py
```

</details>

## If a Step Fails

| Step | Problem | What to check |
|:---:|---|---|
| [01](#step-1) | `rocminfo` fails or lists no GPU | Update the Adrenalin driver on Windows, reinstall the ROCm WSL runtime, then run `wsl --shutdown` and reopen Ubuntu |
| [02](#step-2) | `torch.cuda.is_available()` is `False` | Check that torch is a ROCm build (`torch.version.hip`), that `libhsa-runtime64.so*` was removed from `torch/lib` on WSL2, and that `HIP_VISIBLE_DEVICES` does not hide the GPU |
| [02](#step-2) | Triton errors such as `out of resource: shared memory` | A kernel's block sizes do not fit RDNA4's 64 KB of LDS; report the kernel name from the traceback |
| [02](#step-2) | `fp8_mm` reports `fallback` | hipBLASLt lacks that FP8 scaling mode for this GPU in your ROCm version; Server still runs, more slowly. A newer ROCm / PyTorch may add it |
| [04](#step-4) | out of GPU memory | Free GPU memory and close the game first; try `MAX_LEN=32768 bash start.sh --port 8000` to reduce context capacity |
| [05](#step-5) | connection failure | Check that step 4 reached the listening message, the server is still running and the port matches |
