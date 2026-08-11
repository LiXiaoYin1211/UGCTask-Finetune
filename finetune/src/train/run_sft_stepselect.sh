#!/usr/bin/env bash
# run_sft_stepselect.sh — 从 base 干净重训 SFT（低 LR + 小 LoRA + 按步存档）->
# 离线逐 checkpoint fc_eval -> compare_epochs 选优。用于修复 None-dump（崩坏前选优）。
#
# 关键（见 TASK.md 根因修复方案）:
#  - 不用 --resume/--init-adapter：torch<2.6 无法真 resume 优化器，续训会引入"LR 重启"confound。
#    故单次从 base 训练。
#  - --no-eval 用满数据；save_strategy=steps 存多个 checkpoint；训练后离线逐个评测，用下游真实
#    指标(fc_eval)在 schema 崩坏前选优，替代 eval_loss 早停。
#
# 用法:
#   PY=<venv-python> bash src/train/run_sft_stepselect.sh <tag> <epochs> [lr] [lora_r] [save_steps]
#   例: PY=/apdcephfs/.../finetune_env312/bin/python \
#        bash src/train/run_sft_stepselect.sh _v2 3 1e-4 8 25
set -euo pipefail

TAG="${1:-_v2}"
EPOCHS="${2:-3}"
LR="${3:-1e-4}"
LORA_R="${4:-8}"
SAVE_STEPS="${5:-25}"
PY="${PY:-python}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # finetune/src/train
ROOT="$(cd "$HERE/../.." && pwd)"                        # finetune/
FC="$(cd "$ROOT/../fc_eval" && pwd)"                     # fc_eval/
TRAIN_SFT="$HERE/train_sft.py"
EVAL_HF="$ROOT/src/eval/eval_hf.py"
COMPARE="$ROOT/src/eval/compare_epochs.py"
PLOT="$ROOT/src/eval/plot_curves.py"
LOGDIR="$ROOT/logs/pipeline"
mkdir -p "$LOGDIR"
STATUS="$LOGDIR/chain_status.txt"
SFT_OUT="$ROOT/outputs/sft_lora${TAG}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS"; }

: > "$STATUS"
log "SFT STEP-SELECT CHAIN START tag=${TAG} epochs=${EPOCHS} lr=${LR} lora_r=${LORA_R} save_steps=${SAVE_STEPS} PY=${PY}"

log "PREFLIGHT: 清理残留 python 进程"
pkill -u "$(id -un)" -f "train_sft.py|train_dpo.py|eval_hf.py" 2>/dev/null || true
sleep 3

# ============ 1) SFT（从 base 干净训练，按步存档） ============
log "SFT START -> $SFT_OUT"
"$PY" -u "$TRAIN_SFT" --tag "$TAG" --epochs "$EPOCHS" --lr "$LR" \
      --lora-r "$LORA_R" --save-steps "$SAVE_STEPS" --no-eval \
      2>&1 | tee "$LOGDIR/chain_sft${TAG}.log"

if [ ! -f "$SFT_OUT/adapter_model.safetensors" ]; then
  log "SFT FAILED: 未找到 $SFT_OUT/adapter_model.safetensors,终止"
  exit 1
fi
log "SFT DONE (根产物校验通过)"

# 曲线持久化(不阻断)
"$PY" -u "$PLOT" --stage sft --tag "$TAG" 2>&1 | tee "$LOGDIR/chain_plot_sft${TAG}.log" || true

# ============ 2) 逐 checkpoint 离线 fc_eval ============
# 评测每个 checkpoint-<step> + 根产物(最后一步)。base 基线用 bf16 基线(与训练/评测同 bf16 基座,口径一致)。
STAGES=("base:qwen3.5-2b-hf-base-bf16")
for ck in $(ls -d "$SFT_OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
  STEP="$(basename "$ck" | sed 's/checkpoint-//')"
  SLUG="qwen3.5-2b-hf-sft${TAG}_step${STEP}"
  log "EVAL step=${STEP} -> $SLUG"
  "$PY" -u "$EVAL_HF" --slug "$SLUG" --adapter "outputs/sft_lora${TAG}/checkpoint-${STEP}" --bf16-base --max-new 512 \
        2>&1 | tee "$LOGDIR/chain_eval_sft${TAG}_step${STEP}.log"
  ( cd "$FC" && "$PY" -u scorer.py --model "$SLUG" ) 2>&1 | tee "$LOGDIR/chain_score_sft${TAG}_step${STEP}.log"
  STAGES+=("step${STEP}:${SLUG}")
done

# 根产物(训练末态)也评一份
ROOT_SLUG="qwen3.5-2b-hf-sft${TAG}"
log "EVAL final(root) -> $ROOT_SLUG"
"$PY" -u "$EVAL_HF" --slug "$ROOT_SLUG" --adapter "outputs/sft_lora${TAG}" --bf16-base --max-new 512 \
      2>&1 | tee "$LOGDIR/chain_eval_sft${TAG}_final.log"
( cd "$FC" && "$PY" -u scorer.py --model "$ROOT_SLUG" ) 2>&1 | tee "$LOGDIR/chain_score_sft${TAG}_final.log"
STAGES+=("final:${ROOT_SLUG}")

# ============ 3) 逐 checkpoint 选优对比 ============
log "COMPARE step-select: ${STAGES[*]}"
"$PY" -u "$COMPARE" "${STAGES[@]}" 2>&1 | tee "$LOGDIR/chain_compare_stepselect${TAG}.log"

log "SFT STEP-SELECT CHAIN DONE. 选优结果见 fc_eval/results/compare_sft_epochs.md"
log "如需接 DPO(含 A4 None-dump 负例): PY=<venv> $PY -u $HERE/train_dpo.py --tag ${TAG} --epochs 2 --beta 0.1 --sft outputs/sft_lora${TAG}/<best_ckpt>"
