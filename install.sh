#!/usr/bin/env bash
# Competition environment for the pinned InfiniLM stack on an NVIDIA CUDA development image.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
rev=2c49ff037d5b8c4dc278847ea2cab9816d93eecd
if [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
cloud="$root/.cloud"
src="$cloud/InfiniLM"
cache="$cloud/downloads"
[[ ! -f "$root/../assets/INDEX.json" ]] || cache="$root/../assets"
cache="${QY_ASSETS:-$cache}"
fail() { printf 'Install failed: %s\n' "$*" >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail "Use Linux x86_64"
snapshot=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
default_mode=--build-core
if [[ -f "$cache/INDEX.json" && -f "$cache/SHA256SUMS" ]]; then
    default_mode=--snapshot
    export QY_OFFLINE="${QY_OFFLINE:-1}"
fi
case "${1:-$default_mode}" in
    --build-core) build=true ;;
    --use-core) build=false ;;
    --snapshot) build=false; snapshot=true ;;
    *) fail 'Usage: ./install.sh [--build-core | --use-core | --snapshot]' ;;
esac
(( $# <= 1 )) || fail 'Unexpected extra arguments'
for tool in python3 sha256sum; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
python3 -c 'import sys; assert sys.version_info[:2] == (3,12), "Use the locked Python 3.12 base"'
# Mounting checkpoints is a separate step. Installation does not depend on
# a server-only filesystem being visible in the build container.
check_deployment() {
    env -u QY_MODEL_PATH -u QY_WEIGHT_MANIFEST -u QY_WEIGHT_SHA256 \
        python3 "$root/deploy/preflight.py" check "$@"
}
if [[ -f "$root/SHA256SUMS" ]]; then
    check_deployment --release
else
    check_deployment
fi
mkdir -p "$cloud"
mkdir -p "$cache"
cache="$(cd -- "$cache" && pwd)"
if "$snapshot"; then
    wheel="${QY_SNAPSHOT:-$cache/snapshots/infinilm-0.1.0-cp312-cp312-linux_x86_64.whl}"
    [[ -r "$wheel" ]] || fail 'Missing snapshot. See deploy/HOWTO.md or use --build-core.'
    wheel="$(cd -- "$(dirname -- "$wheel")" && pwd)/$(basename -- "$wheel")"
    echo "8d226ae3cd9bc730955e9cb3d7e310009ec1210b41b35fa27f694bd3836b8d10  $wheel" | sha256sum -c -
    unset INFINI_ROOT
else
    for tool in readelf g++ gcc make; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
fi
if "$build"; then
    INFINI_ROOT="$cloud/native"
    for tool in cmake nvcc patch; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
elif ! "$snapshot"; then
    : "${INFINI_ROOT:?Set the prefix of the pinned InfiniCore build}"
    [[ -d "$INFINI_ROOT" ]] || fail 'Missing prefix'
    INFINI_ROOT="$(cd -- "$INFINI_ROOT" && pwd)"
fi
if ! "$snapshot"; then export INFINI_ROOT; fi
if [[ ! -x "$root/.venv/bin/python" ]]; then
    # The image provides the matching CUDA PyTorch build. Do not reinstall it.
    python3 -m venv --system-site-packages --without-pip "$root/.venv"
fi
source "$root/.venv/bin/activate"
python -m pip --version >/dev/null || python -m ensurepip
offline=()
pip_flags=(--disable-pip-version-check --no-input --no-cache-dir)
if [[ "${QY_OFFLINE:-0}" == 1 ]]; then
    offline=(--offline)
    pip_flags+=(--no-index --find-links "$cache/wheels")
fi
python -c 'import sys; assert sys.prefix!=sys.base_prefix, "Refusing system installation"'
# Use one metadata reader inside the venv, independent of the base image's legacy .egg scanner.
python -m pip install "${pip_flags[@]}" --find-links "$cache" --no-deps --ignore-installed \
    --require-hashes --only-binary=:all: -r "$root/deploy/installer.txt"
python -c 'import pip, sys, pathlib; assert pip.__version__ == "25.3" and pathlib.Path(pip.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix).resolve())'
if ! "$snapshot"; then
    python "$root/deploy/engine.py" --cache "$cache" --rev "$rev" "${offline[@]}"
fi
# The NCCL bundled with NGC 25.01 fails a minimal all-reduce on two sm_120 GPUs.
# Keep the replacement scoped to this installation. The base image stays intact.
if [[ -z "${QY_NCCL_ROOT:-}" ]]; then
    export QY_NCCL_ROOT="$cloud/vendor/nvidia/nccl"
    if [[ ! -f "$QY_NCCL_ROOT/lib/libnccl.so.2" ]]; then
        python -m pip install "${pip_flags[@]}" --no-deps --require-hashes --only-binary=:all: \
            --find-links "$cache" --target "$cloud/vendor" -r "$root/deploy/nccl-cu12.txt"
    fi
    echo "1d9c10322efacde695cf640db1f29fc1586c929f1087f0e1202d2d5e70fb7168  $QY_NCCL_ROOT/lib/libnccl.so.2" | sha256sum -c -
fi
[[ -f "$QY_NCCL_ROOT/include/nccl.h" && -f "$QY_NCCL_ROOT/lib/libnccl.so.2" ]] || fail 'Expected NCCL headers and runtime'
export LD_LIBRARY_PATH="$QY_NCCL_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python - <<'PY'
import ctypes
value = ctypes.c_int()
if ctypes.CDLL("libnccl.so.2").ncclGetVersion(ctypes.byref(value)) != 0 or value.value < 22705:
    raise RuntimeError("Use NCCL 2.27.5 or newer for this deployment")
print("NCCL runtime", value.value)
PY
export PATH="$cloud/xmake-local/bin:$PATH"
export XMAKE_ROOT=y XMAKE_GLOBALDIR="$cloud/xmake-home"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
if ! "$snapshot"; then check_deployment --engine-src "$src"; fi
python -m pip install "${pip_flags[@]}" --no-deps --require-hashes --only-binary=:all: -r "$root/deploy/wheels-py312.txt"
python - "$root/deploy/linux-py312.lock" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys
for line in Path(sys.argv[1]).read_text('utf8').splitlines():
    name,want=line.split('==')
    if version(name)!=want:
        raise RuntimeError('Version mismatch for '+name)
import torch, clang.cindex, yaml, jinja2
from transformers import AutoTokenizer, AutoProcessor
print('Torch',torch.__version__,'CUDA',torch.version.cuda)
PY
abi="${INFINILM_CXX11_ABI:-$(python -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')}"
[[ "$abi" == 0 || "$abi" == 1 ]] || fail 'Expected C++ ABI 0 or 1'
export INFINILM_CXX11_ABI="$abi"
audit_opts=()
if "$snapshot"; then
    [[ "$abi" == 1 ]] || fail 'Snapshot requires ABI 1'
    python -m pip install "${pip_flags[@]}" --no-index --no-deps --force-reinstall "$wheel"
    audit_opts=(--snapshot "$wheel")
    INFINI_ROOT="$root/.venv/lib/python3.12/site-packages/infinilm"
    [[ -d "$INFINI_ROOT/_lib" ]] || fail 'Missing native runtime in snapshot'
else
jobs="${QY_BUILD_JOBS:-6}"
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || fail 'Invalid build job count'
if [[ ! -x "$cloud/xmake-local/bin/xmake" ]]; then
    (
        cd "$cloud/xmake-src"
        ./configure --prefix="$cloud/xmake-local"
        make -j"$jobs"
        make install
    )
fi
"$cloud/xmake-local/bin/xmake" --version > "$cloud/xmake-version.txt"
grep -F '3.1.3' "$cloud/xmake-version.txt" >/dev/null || fail 'Unexpected xmake version'
if "$build"; then
    arch="${QY_CUDA_ARCH:-${CUDAARCHS:-}}"
    if [[ -z "$arch" ]]; then
        arch="$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')"
    fi
    [[ "$arch" =~ ^[0-9]{2,3}$ ]] || fail 'Set QY_CUDA_ARCH, e.g. 120 for RTX 5090'
    core="$src/third_party/InfiniCore/submodules"
    for component in InfiniRT InfiniCCL InfiniOps; do
        opts=(-DWITH_CPU=ON -DWITH_NVIDIA=ON)
        case "$component" in
            InfiniOps)
                opts+=("-DINFINI_RT_ROOT=$INFINI_ROOT" -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON
                    -DAUTO_DETECT_DEVICES=OFF -DAUTO_DETECT_BACKENDS=OFF -DGENERATE_PYTHON_BINDINGS=OFF
                    -DWITH_TRITON=OFF -DWITH_LINKED=OFF -DWITH_TORCH=OFF -DBUILD_NVIDIA_W4_MARLIN=OFF
                    -DBUILD_NVIDIA_FLASH_INFERENCE=ON "-DINFINI_OPS_OPS=$cloud/ops.json"
                    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$cloud/fa"
                    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$cloud/fa-cutlass"
                    "-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$cloud/json"
                    "-DFETCHCONTENT_SOURCE_DIR_CUTLASS=$cloud/cutlass"
                    -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DJSON_BuildTests=OFF
                    "-DPython_EXECUTABLE=$(command -v python)" "-DPython3_EXECUTABLE=$(command -v python)") ;;
            InfiniCCL)
                opts+=(-DWITH_NCCL=ON)
                if [[ -n "${QY_NCCL_ROOT:-}" ]]; then
                    opts+=("-D_INFINICCL_NCCL_INC=$QY_NCCL_ROOT/include" "-D_INFINICCL_NCCL_LIB=$QY_NCCL_ROOT/lib/libnccl.so.2")
                fi ;;
        esac
        dir="$cloud/build/$component"
        echo "Configuring $component for sm_$arch (C++ ABI $abi)"
        cmake -S "$core/$component" -B "$dir" -DCMAKE_BUILD_TYPE=Release \
            "-DCMAKE_INSTALL_PREFIX=$INFINI_ROOT" "-DCMAKE_PREFIX_PATH=$INFINI_ROOT" \
            "-DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$abi" \
            "-DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=$abi" \
            "-DCMAKE_CUDA_ARCHITECTURES=$arch" "${opts[@]}"
        cmake --build "$dir" --parallel "$jobs"
        cmake --install "$dir"
    done
fi
for lib in infinirt infiniops infiniccl; do
    if ! compgen -G "$INFINI_ROOT/lib/lib$lib.so*" >/dev/null && ! compgen -G "$INFINI_ROOT/lib64/lib$lib.so*" >/dev/null; then
        fail "Missing $lib in the native prefix"
    fi
done
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$INFINI_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYBIND11_INCLUDE="$(python -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
(
    cd "$src"
    xmake f -y -m release --cxx11-abi="$abi"
    xmake build -j "$jobs" infinilm_runtime
    xmake build -j "$jobs" _infinilm
    python -m pip install "${pip_flags[@]}" --no-build-isolation --no-deps '.[server]'
)
fi
cd "$root"
python -s "$root/deploy/runtime_audit.py" --output "$cloud/runtime.json" "${audit_opts[@]}"
python -m infinilm.server.inference_server --help > "$cloud/server-help.txt"
printf '%s\n' "$INFINI_ROOT" > "$cloud/native-prefix.txt"
printf '%s\n' "$QY_NCCL_ROOT" > "$cloud/nccl-prefix.txt"
printf '%s\n' "$abi" > "$cloud/native-abi.txt"
python -m pip list --format=freeze --disable-pip-version-check > "$cloud/python-packages.txt"
python -m pip check | tee "$cloud/pip-check.txt"
if "$snapshot"; then
    printf '%s\n' snapshot > "$cloud/install-mode.txt"
else
    printf '%s\n' source > "$cloud/install-mode.txt"
fi
printf '%s\n' "$rev" > "$cloud/engine-revision.txt"
printf 'InfiniLM ready. See %s/server-help.txt\n' "$cloud"
