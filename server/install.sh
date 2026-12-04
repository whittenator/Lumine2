#!/usr/bin/env bash
# 服务端安装（ROCm 版）：在 Linux / WSL2 终端执行，面向 AMD Radeon RX 9070 XT（gfx1201）。
# Server installation (ROCm fork): run in a Linux / WSL2 terminal; targets the AMD Radeon RX 9070 XT (gfx1201).
# Steps: GPU and build tools → ROCm runtime → Python and dependencies → verify and save.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
MODEL_DIR=${MODEL_PATH:-}
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
usage() {
    cat <<'EOF'
Usage: bash server/install.sh [--model-path /path/to/checkpoint]
Installs build tools, Python and the server dependencies on top of an existing ROCm
installation (ROCm for WSL2 on Windows, or native ROCm on Linux).
Automatic system setup supports Ubuntu 22.04/24.04 x86_64 (including WSL2).
ROCm itself is not installed by this script; follow AMD's "ROCm on WSL" guide first.
Environment overrides:
  ROCM_PATH=/opt/rocm         ROCm installation to use (default /opt/rocm)
  TORCH_INDEX_URL=<url>       PyTorch wheel index (default: PyTorch's ROCm index for the
                              installed ROCm major.minor, e.g. .../whl/rocm7.1)
  TORCH_VERSION=<ver>         Pin torch (and install the matching torchvision yourself)
  PYTHON_VERSION=3.12         Python for server/.venv
  KEEP_TORCH_HSA=1            On WSL2, keep the HSA runtime bundled in the torch wheel
                              (by default it is removed so the WSL ROCm runtime is used)
Prompts for a local Lumine 2 checkpoint if no path was supplied or saved.
After installation, run bash start.sh from server/ to start the service.
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done
trap 'printf "Installation failed at line %s. Fix the error above and rerun install.sh.\n" "$LINENO" >&2' ERR
# Before installation: check the OS and resolve the model path; arguments override saved settings.
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script in Linux x86_64 / WSL2, not Windows PowerShell.'
cd "$APP_DIR"
if [[ -f "$CACHE_DIR/launch.env" ]]; then
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
fi
if [[ -z "$MODEL_DIR" ]]; then
    [[ -t 0 ]] || fail 'Supply --model-path /path/to/Lumine-2/checkpoint. Download weights from https://huggingface.co/LumineResearch/Lumine2 or https://huggingface.co/LumineResearch/Lumine2-EN.'
    read -r -p '模型目录 / Local Lumine 2 checkpoint directory (Linux path): ' MODEL_DIR
fi
[[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the complete Lumine 2 checkpoint first."
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)

# Keep Python, downloads and build caches beside the project.
export UV_PYTHON_INSTALL_DIR="$CACHE_DIR/python"
export UV_MANAGED_PYTHON=1
export UV_CACHE_DIR="$CACHE_DIR/uv-cache"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export XDG_CACHE_HOME="$CACHE_DIR/xdg"
export TMPDIR="$CACHE_DIR/tmp"
export TRITON_CACHE_DIR="$CACHE_DIR/triton"
mkdir -p "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" \
    "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"

IS_WSL=0
[[ -e /dev/dxg ]] && IS_WSL=1

# 1/4 · Check build tools
printf '\n[1/4] 检查编译工具 / Checking build tools\n'
ID= VERSION_ID=
[[ ! -f /etc/os-release ]] || source /etc/os-release
AUTO_UBUNTU=0
if [[ "$ID" == ubuntu && ( "$VERSION_ID" == 22.04 || "$VERSION_ID" == 24.04 ) ]]; then
    AUTO_UBUNTU=1
fi
as_root() {
    if ((EUID == 0)); then "$@"; else sudo "$@"; fi
}
if ((AUTO_UBUNTU)); then
    as_root apt-get update
    # Triton compiles a small C launcher per kernel, so a C compiler is required.
    as_root apt-get install -y build-essential curl ca-certificates git pkg-config
else
    for tool in cc curl git; do command -v "$tool" >/dev/null || fail "Install $tool with your distribution's package manager first."; done
fi

# 2/4 · Check the ROCm runtime and the GPU
# ROCm on WSL2 talks to the Windows Adrenalin driver through /dev/dxg; do not install a
# Linux amdgpu kernel driver inside WSL2.
printf '\n[2/4] 检查 ROCm 与 GPU / Checking ROCm and the GPU\n'
ROCM_ROOT=${ROCM_PATH:-/opt/rocm}
[[ -d "$ROCM_ROOT" ]] || fail "No ROCm at $ROCM_ROOT. Install ROCm for WSL2 (AMD's 'ROCm on WSL' guide, amdgpu-install --usecase=wsl,rocm --no-dkms) or set ROCM_PATH."
ROCM_VERSION=$(cat "$ROCM_ROOT/.info/version" 2>/dev/null || true)
ROCM_VERSION=${ROCM_VERSION%%-*}
[[ -n "$ROCM_VERSION" ]] || fail "Cannot read $ROCM_ROOT/.info/version; set TORCH_INDEX_URL and ROCM_PATH explicitly."
printf 'ROCm %s at %s (WSL2: %s)\n' "$ROCM_VERSION" "$ROCM_ROOT" "$([[ $IS_WSL == 1 ]] && echo yes || echo no)"
ROCMINFO="$ROCM_ROOT/bin/rocminfo"
[[ -x "$ROCMINFO" ]] || ROCMINFO=$(command -v rocminfo || true)
[[ -n "$ROCMINFO" ]] || fail 'rocminfo not found; the ROCm runtime is incomplete.'
AGENTS=$("$ROCMINFO" 2>&1) || fail "rocminfo failed. On WSL2 update the AMD Adrenalin driver and rerun 'wsl --shutdown'.
$AGENTS"
GFX=$(grep -oE 'gfx[0-9a-f]+' <<<"$AGENTS" | grep -v '^gfx000$' | head -n1 || true)
grep -E 'Marketing Name' <<<"$AGENTS" | sed 's/^ */  /' | sort -u || true
[[ -n "$GFX" ]] || fail 'rocminfo lists no AMD GPU agent.'
case "$GFX" in
    gfx1200|gfx1201) printf 'GPU target: %s (RDNA4)\n' "$GFX" ;;
    *) fail "Detected $GFX; this fork is adapted for RDNA4 (gfx1200/gfx1201, e.g. RX 9070 XT)." ;;
esac

# 3/4 · Install Python and server dependencies
printf '\n[3/4] 安装 Python 与服务端依赖 / Installing Python and server dependencies\n'
if [[ ! -e "$APP_DIR/.venv" ]]; then
    if command -v uv >/dev/null; then
        UV_BIN=$(command -v uv)
    else
        mkdir -p "$CACHE_DIR"
        curl --fail --location --retry 3 https://astral.sh/uv/install.sh -o "$CACHE_DIR/install-uv.sh"
        UV_INSTALL_DIR="$CACHE_DIR/uv" UV_NO_MODIFY_PATH=1 sh "$CACHE_DIR/install-uv.sh"
        UV_BIN="$CACHE_DIR/uv/uv"
    fi
    "$UV_BIN" venv --python "$PYTHON_VERSION" --seed "$APP_DIR/.venv"
fi
PYTHON="$APP_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || fail 'server/.venv is not a Linux environment. Move it aside and rerun.'
"$PYTHON" -m pip install --upgrade pip setuptools wheel packaging
ROCM_MM=$(cut -d. -f1,2 <<<"$ROCM_VERSION")
INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/rocm$ROCM_MM}
printf 'PyTorch index: %s\n' "$INDEX_URL"
TORCH_SPEC=torch
[[ -z "${TORCH_VERSION:-}" ]] || TORCH_SPEC="torch==$TORCH_VERSION"
# The ROCm torch wheel brings its Triton build for AMD GPUs (triton-rocm, formerly
# pytorch-triton-rocm).
"$PYTHON" -m pip install "$TORCH_SPEC" torchvision --index-url "$INDEX_URL"
"$PYTHON" -m pip install -e "$APP_DIR"
# The NVIDIA `triton` wheel would shadow the ROCm Triton build (same module name).
if "$PYTHON" -m pip show triton >/dev/null 2>&1; then
    ROCM_TRITON=$("$PYTHON" -c 'import importlib.metadata as m, re
names = [re.split(r"[\s;<>=~!\[(]", r, maxsplit=1)[0] for r in (m.requires("torch") or [])]
print(next((n for n in names if "triton" in n.lower() and n.lower() != "triton"), "triton-rocm"))')
    ROCM_TRITON=${ROCM_TRITON:-triton-rocm}
    printf 'Removing the NVIDIA triton wheel, which shadows %s.\n' "$ROCM_TRITON"
    "$PYTHON" -m pip uninstall -y triton
    "$PYTHON" -m pip install --force-reinstall --no-deps "$ROCM_TRITON" --index-url "$INDEX_URL"
fi
if ((IS_WSL)) && [[ "${KEEP_TORCH_HSA:-0}" != 1 ]]; then
    # AMD's ROCm-on-WSL guide: the wheel's bundled HSA runtime cannot reach the GPU through
    # /dev/dxg, so remove it and let torch load the WSL runtime from ROCm instead.
    TORCH_LIB=$("$PYTHON" -c 'import pathlib, importlib.util as u; print(pathlib.Path(u.find_spec("torch").origin).parent / "lib")')
    if compgen -G "$TORCH_LIB/libhsa-runtime64.so*" >/dev/null; then
        printf 'WSL2: removing the HSA runtime bundled in %s\n' "$TORCH_LIB"
        rm -f "$TORCH_LIB"/libhsa-runtime64.so*
    fi
fi
"$PYTHON" - <<'PYCHECK'
import torch
assert torch.version.hip, f"torch {torch.__version__} is not a ROCm build"
assert torch.cuda.is_available(), "torch cannot see the GPU (torch.cuda.is_available() is False)"
props = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} (HIP {torch.version.hip}) -> {torch.cuda.get_device_name(0)} "
      f"[{props.gcnArchName}], {props.total_memory / 2**30:.1f} GiB")
PYCHECK

# 4/4 · Verify and save
# Save the model path only after GPU checks pass, for later start.sh runs.
printf '\n[4/4] 验证并保存 / Checking GPU kernels and saving startup settings\n'
"$PYTHON" -m sash.check_install --smoke
mkdir -p "$CACHE_DIR"
umask 077
{
    printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"
    printf 'LUMINE_ROCM_PATH=%q\n' "$ROCM_ROOT"
} > "$CACHE_DIR/launch.env.tmp"
mv "$CACHE_DIR/launch.env.tmp" "$CACHE_DIR/launch.env"
printf '\n服务端安装完成 / Server installation complete. Model path saved for future launches.\n'
printf '下一步 / Next: bash start.sh --idle-reset-secs 3600 (from server/).\n'
