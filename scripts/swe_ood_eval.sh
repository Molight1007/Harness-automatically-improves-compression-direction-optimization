#!/usr/bin/env bash
# SWE-bench Verified OOD 评测：对齐 third_party/rrsi/domains/coding/scripts/swe_eval.sh
#
# 用法（云端）：
#   bash scripts/swe_ood_eval.sh <H0_harness_dir> <candidate_harness_dir> [n_concurrent]
#
# 两个目录都必须是名为 terminus2 的包目录（-a terminus2:AgentHarness 靠父目录进 PYTHONPATH 解析）。
# 每臂跑全 500 实例 ×1，不传 -i；分母恒为 500，缺记录计未解决。
# 旧版本用 --harness-root（Harbor 无此参数）且两臂共用同一 harness，已废弃。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
H0_DIR="${1:?usage: swe_ood_eval.sh <H0_harness_dir> <candidate_harness_dir> [n_concurrent]}"
CAND_DIR="${2:?usage: swe_ood_eval.sh <H0_harness_dir> <candidate_harness_dir> [n_concurrent]}"
N_CONCURRENT="${3:-8}"

DATASET="${SWE_DATASET:-swe-bench/swe-bench-verified}"
MODEL="${MODEL:-deepseek-v4.1-flash-1214}"
BASE_URL="${DEEPSEEK_BASE_URL:-https://ai.ctaigw.cn/v1}"
API_KEY_ENV="${API_KEY_ENV:-DEEPSEEK_API_KEY}"
HARBOR_CONFIG="${HARBOR_CONFIG:-/opt/evo/.tmp/fast_tmux_linux.yaml}"
JOBS_DIR="$PROJECT_ROOT/runs/ood/jobs"

for d in "$H0_DIR" "$CAND_DIR"; do
  if [ ! -d "$d" ]; then
    echo "错误：harness 目录不存在：$d" >&2
    exit 1
  fi
  if [ "$(basename "$d")" != "terminus2" ]; then
    echo "错误：harness 目录名必须是 terminus2，否则 -a terminus2:AgentHarness 解析不到：$d" >&2
    exit 1
  fi
done

HARBOR_BIN="${HARBOR_BIN:-}"
if [ -z "$HARBOR_BIN" ]; then
  for candidate in "$PROJECT_ROOT/.venv/bin/harbor" \
                   "$PROJECT_ROOT/external/repos/harbor/.venv/bin/harbor"; do
    if [ -x "$candidate" ]; then HARBOR_BIN="$candidate"; break; fi
  done
  HARBOR_BIN="${HARBOR_BIN:-harbor}"
fi

if ! command -v "$HARBOR_BIN" >/dev/null 2>&1; then
  echo "错误：找不到 harbor（可用 HARBOR_BIN 指定）" >&2
  exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "错误：docker 不在 PATH" >&2
  exit 1
fi

CONFIG_ARGS=()
if [ -f "$HARBOR_CONFIG" ]; then
  CONFIG_ARGS+=("-c" "$HARBOR_CONFIG")
else
  echo "警告：未找到 Harbor config：$HARBOR_CONFIG（容器内 tmux 可能起不来）" >&2
fi

mkdir -p "$JOBS_DIR" "$PROJECT_ROOT/runs/ood/logs"

for arm in "h0:$H0_DIR" "sim:$CAND_DIR"; do
  label="${arm%%:*}"
  harness_dir="${arm#*:}"
  parent="$(cd "$(dirname "$harness_dir")" && pwd)"
  job_name="swe_$label"
  echo "[swe_ood] arm=$label harness=$harness_dir PYTHONPATH=$parent job=$job_name"

  PYTHONPATH="$parent${PYTHONPATH:+:$PYTHONPATH}" \
  "$HARBOR_BIN" run \
    -d "$DATASET" \
    -a "terminus2:AgentHarness" \
    -m "$MODEL" \
    --base-url "$BASE_URL" \
    --api-key-name "$API_KEY_ENV" \
    -k 1 \
    -n "$N_CONCURRENT" \
    --environment-build-timeout-multiplier 10 \
    ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} \
    --jobs-dir "$JOBS_DIR" \
    --job-name "$job_name" \
    2>&1 | tee "$PROJECT_ROOT/runs/ood/logs/$job_name.log"
done

echo "[swe_ood] 两臂完成，生成配对表"
python3 "$PROJECT_ROOT/scripts/swe_ood_summary.py" \
  "$JOBS_DIR/swe_h0" "$JOBS_DIR/swe_sim"
