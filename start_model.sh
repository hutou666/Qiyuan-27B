#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd)"
python="$root/.venv/bin/python"
[[ -x "$python" ]] || { echo 'Run install.sh before starting InfiniLM.' >&2; exit 2; }
: "${QY_MODEL_PATH:?Set QY_MODEL_PATH to the mounted checkpoint directory.}"
if [[ -z "${QY_NCCL_ROOT:-}" && -d "$root/.cloud/vendor/nvidia/nccl" ]]; then
  QY_NCCL_ROOT="$root/.cloud/vendor/nvidia/nccl"
elif [[ -z "${QY_NCCL_ROOT:-}" && -r "$root/.cloud/nccl-prefix.txt" ]]; then
  IFS= read -r QY_NCCL_ROOT < "$root/.cloud/nccl-prefix.txt"
fi
if [[ -n "${QY_NCCL_ROOT:-}" ]]; then
  [[ -r "$QY_NCCL_ROOT/lib/libnccl.so.2" ]] || { echo 'Missing configured NCCL library.' >&2; exit 2; }
  export LD_LIBRARY_PATH="$QY_NCCL_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -z "${INFINI_ROOT:-}" && -d "$root/.cloud/native" ]]; then
  export INFINI_ROOT="$root/.cloud/native"
elif [[ -z "${INFINI_ROOT:-}" && -r "$root/.cloud/native-prefix.txt" ]]; then
  IFS= read -r INFINI_ROOT < "$root/.cloud/native-prefix.txt"
  export INFINI_ROOT
fi
if [[ -n "${INFINI_ROOT:-}" ]]; then
  export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$INFINI_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export QY_WEIGHT_MANIFEST="${QY_WEIGHT_MANIFEST:-$root/deploy/qwen35.lock.json}"
export QY_WEIGHT_SHA256="${QY_WEIGHT_SHA256:-023c660ce10150858b05c311d21bd3e2442b087899688852f1bae5c9ef9627ef}"
export QY_WEIGHT_LOAD="${QY_WEIGHT_LOAD:-sync}"
export QY_WEIGHT_REVISION="${QY_WEIGHT_REVISION:-81a287ca484a5e71148f5beb7f367bb5286d70f9}"
export QY_WEIGHT_SOURCE="${QY_WEIGHT_SOURCE:-https://huggingface.co/Qwen/Qwen3.5-27B}"
export QY_CONTEXT="${QY_CONTEXT:-8192}" QY_NEW_TOKENS="${QY_NEW_TOKENS:-1536}"
export QY_DTYPE="${QY_DTYPE:-bfloat16}"
if [[ -z "${QY_TP:-}" && "${QY_DEVICE:-nvidia}" == nvidia ]]; then
    QY_TP="$("$python" -c 'import torch; print(2 if torch.cuda.device_count()>1 and torch.cuda.get_device_properties(0).total_memory < 60*1024**3 else 1)')"
    export QY_TP
fi
export QY_PAGED="${QY_PAGED:-1}" QY_BLOCK_SIZE="${QY_BLOCK_SIZE:-256}" QY_PREFILL="${QY_PREFILL:-512}"
export INFINILM_SERVER_REQUEST_TIMEOUT="${INFINILM_SERVER_REQUEST_TIMEOUT:-240}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Validate all checkpoint digests before replacing the process with the actual InfiniLM server.
exec "$python" "$root/deploy/preflight.py" serve
