#!/usr/bin/env bash
# run_dpo_epochselect.sh — 在 SFT best-checkpoint 基础上做 DPO（按步存档）->
# 离线逐 checkpoint fc_eval -> compare_epochs 选优 -> compare_three_stage 三段报告。
#
# 设计要点（参考 run_sft_stepselect.sh）：
#  - save_strategy=steps：DPO 1000对/batch16=63步/epoch，save_steps=32≈每半epoch存一次，
#    2epoch共~4个checkpoint，在偏好崩坏前选优，替代纯epoch粒度的粗粒度保存。
#  - 产物校验串联：DPO adapter 存在才进评测，规避假成功。
#  - 评测口径：--bf16-base（与训练基座一致，跨过 57.5% 首步验收线）。
#  - 选优：compare_epochs.py 按 首步正确率 > 工具选择 > ask_user召回 挑最优 checkpoint。
#  - 三段报告：compare_three_stage.py 输出 base/SFT/DPO 对比表 + 柱状图。
#
# 用法：
#   PY=<venv-python> bash src/train/run_dpo_epochselect.sh <tag> <sft_ckpt> [epochs] [beta] [save_steps]
#   例（从 SFT _v2 step189 接 DPO）：
#     PY=/apdcephfs/private_hynnzhang/ServerFiles/finetune_env312/bin/python \
#       bash src/train/run_dpo_epochselect.sh _v2 outputs/sft_lora_v2/checkpoint-189 2 0.1 32
#
# 环境变量：
#   PY   python 可执行（默认 "python"，服务器无全局 python，须显式设）

set -euo pipefail

TAG="${1:-_v2}"
SFT_CKPT="${2:-outputs/sft_lora_v2/checkpoint-189}"   # SFT 最优 checkpoint（相对 finetune/ 或绝对路径）
DPO_EPOCHS="${3:-2}"
DPO_BETA="${4:-0.1}"
SAVE_STEPS="${5:-32}"
PY="${PY:-python}"

# --- 路径自定位（与 cwd 无关） ---
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # finetune/src/train
ROOT="$(cd "$HERE/../.." && pwd)"                        # finetune/
FC="$(cd "$ROOT/../fc_eval" && pwd)"                     # fc_eval/
TRAIN_DPO="$HERE/train_dpo.py"
EVAL_HF="$ROOT/src/eval/eval_hf.py"
COMPARE="$ROOT/src/eval/compare_epochs.py"
COMPARE3="$ROOT/src/eval/compare_three_stage.py"
PLOT="$ROOT/src/eval/plot_curves.py"
LOGDIR="$ROOT/logs/pipeline"
mkdir -p "$LOGDIR"
STATUS="$LOGDIR/chain_status.txt"   # 与 monitor_train.py 读的 STATUS 路径一致
DPO_OUT="$ROOT/outputs/dpo_lora${TAG}"

# SFT_CKPT 若是相对路径则转绝对（相对 ROOT）
if [[ "$SFT_CKPT" != /* ]]; then
    SFT_CKPT="$ROOT/$SFT_CKPT"
fi

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS"; }

: > "$STATUS"
log "DPO STEP-SELECT CHAIN START"
log "  tag=${TAG}  sft_ckpt=${SFT_CKPT}"
log "  dpo_epochs=${DPO_EPOCHS}  beta=${DPO_BETA}  save_steps=${SAVE_STEPS}  PY=${PY}"

# 预检：SFT checkpoint 必须存在
if [ ! -f "$SFT_CKPT/adapter_model.safetensors" ] && [ ! -f "$SFT_CKPT/adapter_model.bin" ]; then
    log "ERROR: SFT checkpoint 未找到：$SFT_CKPT"
    log "       请确认 run_sft_stepselect.sh 已完成并选出最优 checkpoint。"
    exit 1
fi
log "PREFLIGHT: SFT checkpoint 校验通过 -> $SFT_CKPT"

log "PREFLIGHT: 清理残留 python 进程"
pkill -u "$(id -un)" -f "train_dpo.py|eval_hf.py" 2>/dev/null || true
sleep 3

# ============ 1) DPO 训练（按步存档） ============
log "DPO TRAIN START -> $DPO_OUT"
log "  预估耗时：~63步/epoch × ${DPO_EPOCHS}epoch × ~110s/step ≈ $((63 * DPO_EPOCHS * 110 / 3600))~$((63 * DPO_EPOCHS * 120 / 3600))h"

"$PY" -u "$TRAIN_DPO" \
    --tag "$TAG" \
    --sft "$SFT_CKPT" \
    --epochs "$DPO_EPOCHS" \
    --beta "$DPO_BETA" \
    --save-steps "$SAVE_STEPS" \
    2>&1 | tee "$LOGDIR/chain_dpo.log"

# 产物校验
if [ ! -f "$DPO_OUT/adapter_model.safetensors" ]; then
    log "DPO TRAIN FAILED: 未找到 $DPO_OUT/adapter_model.safetensors，终止"
    exit 1
fi
log "DPO TRAIN DONE (产物校验通过)"

# 训练曲线持久化（失败不阻断）
"$PY" -u "$PLOT" --stage dpo --tag "$TAG" \
    2>&1 | tee "$LOGDIR/dpo_chain_plot${TAG}.log" || true

# ============ 2) 逐 checkpoint 离线 fc_eval ============
# 同时评测 SFT best-checkpoint（作为 DPO 的起点基线，供三段对比）和各 DPO checkpoint。
SFT_SLUG="qwen3.5-2b-hf-sft${TAG}_step189"
log "EVAL SFT best-ckpt -> $SFT_SLUG（DPO 起点基线，供三段对比）"
"$PY" -u "$EVAL_HF" --slug "$SFT_SLUG" --adapter "$SFT_CKPT" --bf16-base --max-new 512 \
    2>&1 | tee "$LOGDIR/dpo_chain_eval_sft${TAG}.log"
( cd "$FC" && "$PY" -u scorer.py --model "$SFT_SLUG" ) \
    2>&1 | tee "$LOGDIR/dpo_chain_score_sft${TAG}.log"

STAGES=("sft_best:${SFT_SLUG}")

for ck in $(ls -d "$DPO_OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    STEP="$(basename "$ck" | sed 's/checkpoint-//')"
    SLUG="qwen3.5-2b-hf-dpo${TAG}_step${STEP}"
    log "EVAL DPO step=${STEP} -> $SLUG"
    "$PY" -u "$EVAL_HF" --slug "$SLUG" --adapter "$ck" --bf16-base --max-new 512 \
        2>&1 | tee "$LOGDIR/dpo_chain_eval${TAG}_step${STEP}.log"
    ( cd "$FC" && "$PY" -u scorer.py --model "$SLUG" ) \
        2>&1 | tee "$LOGDIR/dpo_chain_score${TAG}_step${STEP}.log"
    STAGES+=("step${STEP}:${SLUG}")
done

# 根产物（训练末态）也评一份
DPO_FINAL_SLUG="qwen3.5-2b-hf-dpo${TAG}"
log "EVAL DPO final(root) -> $DPO_FINAL_SLUG"
"$PY" -u "$EVAL_HF" --slug "$DPO_FINAL_SLUG" --adapter "$DPO_OUT" --bf16-base --max-new 512 \
    2>&1 | tee "$LOGDIR/dpo_chain_eval${TAG}_final.log"
( cd "$FC" && "$PY" -u scorer.py --model "$DPO_FINAL_SLUG" ) \
    2>&1 | tee "$LOGDIR/dpo_chain_score${TAG}_final.log"
STAGES+=("final:${DPO_FINAL_SLUG}")

# ============ 3) DPO 逐 checkpoint 选优 ============
log "COMPARE DPO step-select: ${STAGES[*]}"
"$PY" -u "$COMPARE" "${STAGES[@]}" \
    2>&1 | tee "$LOGDIR/dpo_chain_compare${TAG}.log"
log "DPO 选优结果见 fc_eval/results/compare_sft_epochs.md"

# ============ 4) base / SFT / DPO 三段最终对比 ============
# compare_three_stage.py 读固定 slug（qwen3.5-2b-hf-base / sft / dpo），
# 若 base bf16 基线已有则直接复用；DPO 最终产物 slug 为 qwen3.5-2b-hf-dpo${TAG}。
# 需要确保三个 slug 下都有 metrics.json。
log "COMPARE THREE-STAGE: base / SFT / DPO"
"$PY" -u "$COMPARE3" \
    2>&1 | tee "$LOGDIR/dpo_chain_compare3${TAG}.log" || true
log "三段对比报告见 fc_eval/results/compare_three_stage.md + .png"

log "DPO STEP-SELECT CHAIN DONE."
log "  DPO 产物目录:  $DPO_OUT"
log "  最优 DPO checkpoint 见 fc_eval/results/compare_sft_epochs.md"
log "  三段最终对比   见 fc_eval/results/compare_three_stage.md"
