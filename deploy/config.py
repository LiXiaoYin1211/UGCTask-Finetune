"""
config.py — 部署配置（路径、端口、默认推理参数）。
修改此文件即可切换 adapter / 端口，无需改动 server.py。
"""
import os

# ── 路径 ────────────────────────────────────────────────────────────────────
_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.abspath(os.path.join(_HERE, ".."))            # ServerFiles/

# 基座模型
BASE_MODEL_PATH = os.path.join(_ROOT, "model", "Qwen", "Qwen3___5-2B")

# 部署用 LoRA adapter：v4 SFT 最优 checkpoint-195（工具选择历代最优 69.2%、A简单单步 90%）
# ⚠️ v4 仅完成 SFT、未经 DPO 的 A4 None-dump 负例纠偏，schema 合法率偏低（~43.8%），
#    强依赖下方 CONSTRAINED=True 护栏在解码期结构性禁止越界参数名（可把 schema 压到 ~100%）。
ADAPTER_PATH = os.path.join(
    _ROOT, "finetune", "outputs", "sft_lora_v4", "checkpoint-195"
)

# ── 推理参数 ─────────────────────────────────────────────────────────────────
# 推理基座精度：True = bf16 全精度（与训练一致，避免 4bit 基座错配）
BF16_BASE = True

# 解码约束护栏：True = schema 白名单过滤越界参数名（治 None-dump，部署推荐开启）
CONSTRAINED = True

# 生成 token 上限（单次请求）
MAX_NEW_TOKENS_DEFAULT = 512

# temperature=0（贪心，与训练评测口径一致）；外部可通过请求体覆盖
TEMPERATURE_DEFAULT = 0.0

# ── 服务参数 ─────────────────────────────────────────────────────────────────
HOST = "0.0.0.0"
PORT = 8765
WORKERS = 1          # 单 GPU 单进程，勿改为多 worker（会多次加载模型）
LOG_LEVEL = "info"
