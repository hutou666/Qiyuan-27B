#!/usr/bin/env bash
set -eu
export QY_STRATEGY="${QY_STRATEGY:-auto}"
root="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ -n "${QY_PYTHON:-}" ]]; then
  interpreter="$QY_PYTHON"
elif [[ -x "$root/.venv/bin/python" ]]; then
  interpreter="$root/.venv/bin/python"
  export PATH="$root/.venv/bin:$PATH"
elif [[ -f "$root/.venv/Scripts/python.exe" ]]; then
  interpreter="$root/.venv/Scripts/python.exe"
else
  interpreter=python3
fi
if [[ -z "${QY_MODEL_BASE_URL:-}" ]]; then
  export QY_MODEL_BASE_URL="http://127.0.0.1:${QY_PORT:-8000}/v1"
fi
if [[ -z "${QY_MODEL_REVISION:-}" && -n "${QY_WEIGHT_REVISION:-}" ]]; then
  export QY_MODEL_REVISION="$QY_WEIGHT_REVISION"
fi
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export QY_MODEL_ID="${QY_MODEL_ID:-Qwen3.8-27B}"
if [[ "$QY_MODEL_ID" == Qwen3.8-27B ]]; then
  export QY_MODEL_REVISION="${QY_MODEL_REVISION:-37561816e66b5b9153b1b64c10968c18c1e6f4a0}"
  export QY_CONTEXT="${QY_CONTEXT:-8192}" QY_NEW_TOKENS="${QY_NEW_TOKENS:-1536}"
  export QY_REQUIRE_METER="${QY_REQUIRE_METER:-1}"
fi
exec "$interpreter" "$root/agent.py" "$@"
