# src/train/ 脚本说明

> 更新时间：2026-07-14  
> 对应项目：Qwen3.5-2B 工具调用 LoRA 微调（bf16 基座，SFT → DPO）  
> 详细配置与执行日志见 `finetune/TASK.md`，环境事实见 `MEMORY.md`。

---

## 当前主入口

| 阶段 | 主入口脚本 | 调用的训练核心 |
|---|---|---|
| **SFT** | `run_sft_stepselect.sh` | `train_sft.py` |
| **DPO** | `run_dpo_epochselect.sh` | `train_dpo.py` |

**启动方式（须显式指定 venv python，服务器无全局 `python` 命令）**：

```bash
PY=/apdcephfs/private_hynnzhang/ServerFiles/finetune_env312/bin/python

# SFT（tag=_v2, epochs=3, lr=1e-4, lora_r=8, save_steps=25）
PY=$PY bash src/train/run_sft_stepselect.sh _v2 3 1e-4 8 25

# DPO（从 SFT step189 接续，epochs=2, beta=0.1, save_steps=32）
PY=$PY bash src/train/run_dpo_epochselect.sh _v2 outputs/sft_lora_v2/checkpoint-189 2 0.1 32
```

---

## 各脚本用途

### 训练核心（Python）

#### `train_sft.py`
**SFT 训练主程序。**

- 框架：`transformers + peft + trl(SFTTrainer)`，bf16 全精度基座 + LoRA
- 关键配置：`r=8 / alpha=16 / all-linear / dropout=0.05`，`max_length=10240`，`assistant_only_loss=True`，`paged_adamw_8bit`，`lr=1e-4`，`batch=8 × grad_accum=2`
- `--no-eval`：关闭验证集/早停，用满 1000 条数据（编排脚本采用此模式，过拟合防线由离线 fc_eval 逐 checkpoint 选优承担）
- `--smoke`：2步冒烟，验证全链路（加载/数据/前向/反向/step）
- `--resume <ckpt>`：从 checkpoint 续训（需 torch≥2.6）
- `--init-adapter <path>`：以已有 LoRA adapter 为可训练初始权重继续训（fresh 优化器，torch<2.6 可用）

```bash
python train_sft.py --smoke                          # 冒烟验证
python train_sft.py --no-eval --tag _v2 --epochs 3  # 全量训练
```

---

#### `train_dpo.py`
**DPO 训练主程序。**

- 在 SFT 训得的 LoRA adapter 基础上继续做 DPO（`PeftModel.from_pretrained(..., is_trainable=True)`）
- `ref_model=None`：trl 自动用"禁用 adapter 的 base"作参考模型，省一份显存
- 关键配置：`max_length=8704 / max_prompt_length=7808 / beta=0.1 / lr=5e-5 / batch=1 × grad_accum=16`
- 内置 **FSDPModule shim**：解除 trl 1.8 在 torch 2.5.1 上的 `cannot import name 'FSDPModule'` 导入阻塞（单卡不走 FSDP，占位符安全）
- `--save-steps 32`：按步存档，默认每32步（≈半个 epoch）存一次，供训后逐 checkpoint 评测选优

```bash
python train_dpo.py --smoke                                              # 冒烟验证
python train_dpo.py --tag _v2 --sft outputs/sft_lora_v2/checkpoint-189  # 全量训练
```

---

### 编排脚本（Shell）

#### `run_sft_stepselect.sh`（SFT 当前主入口）
**SFT 全流程串联：训练 → 按步存档 → 逐 checkpoint 评测 → 选优。**

流程：
1. 从 base 干净重训（`--no-eval`，不 resume，避免 LR 重启 confound）
2. 按 `save_steps`（默认25步）存档多个 checkpoint
3. 逐个 checkpoint 跑 `eval_hf.py --bf16-base` + `scorer.py`（真实 fc_eval 下游指标）
4. `compare_epochs.py` 按「首步正确率 > 工具选择 > ask_user 召回」选出最优 checkpoint
5. 持久化训练曲线（`plot_curves.py`）

```
用法：PY=<venv-python> bash run_sft_stepselect.sh <tag> <epochs> [lr] [lora_r] [save_steps]
```

---

#### `run_dpo_epochselect.sh`（DPO 当前主入口）
**DPO 全流程串联：训练 → 按步存档 → 逐 checkpoint 评测 → 选优 → 三段对比报告。**

流程：
1. 预检 SFT checkpoint 是否存在
2. DPO 训练（`--save-steps 32`，2 epoch 共约 4 个 checkpoint）
3. 持久化训练曲线
4. 逐 checkpoint 评测（含 SFT best-ckpt 作为 DPO 起点基线）
5. `compare_epochs.py` 选优
6. `compare_three_stage.py` 生成 base / SFT / DPO 三段对比表 + 柱状图（输出至 `fc_eval/results/`）

```
用法：PY=<venv-python> bash run_dpo_epochselect.sh <tag> <sft_ckpt> [epochs] [beta] [save_steps]
```

---

#### `run_train_chain.sh`（旧版/备用）
**SFT → DPO 简单串联脚本（无按步选优）。**

- DPO 使用 epoch 粒度 save_strategy，无逐 checkpoint 评测，无三段报告
- 已被 `run_sft_stepselect.sh` + `run_dpo_epochselect.sh` 替代
- 保留作备用，或在预估总耗时 ≤8h 时用作一键串联（传 `with_eval=1` 可接评测）

```
用法：PY=<venv-python> bash run_train_chain.sh <tag> <sft_ep> <dpo_ep> <beta> [with_eval]
```

---

### 辅助工具（Python）

#### `data_utils.py`
**数据加载工具层。**

- `load_sft(limit=None)`：读 `finetune/data/sft.jsonl`，转换为 trl `SFTTrainer` 可消费的 Dataset
- `load_dpo(limit=None)`：读 `finetune/data/dpo.jsonl`，转换为 `DPOTrainer` 可消费的 Dataset
- `fix_tool_args(messages)`：将 `tool_calls[].function.arguments` 从字符串化 JSON parse 回 dict（Qwen3.5 chat template 要求 dict，而数据按 OpenAI 标准存为字符串）

---

#### `monitor_train.py`
**训练过程实时监控面板（非侵入式）。**

- 仅解析 `logs/pipeline/chain_sft.log` / `chain_dpo.log`，不干扰训练进程
- 自动识别当前阶段（SFT / DPO），也可 `--stage` 强制指定
- 展示：进度条、已用/ETA、s/it、最新 loss/grad_norm/reward 指标、ASCII 火花线趋势、GPU 显存
- `--watch N`：每 N 秒自动刷新
- `--png <path>`：保存 loss 曲线快照 PNG

```bash
python monitor_train.py --watch 10          # 每10s刷新
python monitor_train.py --stage dpo         # 强制查看 DPO 日志
python monitor_train.py --png curve.png     # 保存曲线快照
```

---

### 辅助工具（Shell）

#### `tail_train.sh`
**原始训练日志跟随。**

- 用 `tail -F` 同时跟随 `chain_sft.log` 和 `chain_dpo.log`
- SFT 阶段只有 SFT 日志增长；DPO 阶段自动接上 DPO 日志（带 `==> 文件名 <==` 头）
- 输出含原始 tqdm `\r` 进度行，显示较乱；需要清爽面板推荐用 `monitor_train.py --watch`

```bash
bash tail_train.sh      # 默认末 20 行后持续跟随
bash tail_train.sh 50   # 末 50 行
```

---

#### `setup_env.sh`
**一键搭建训练环境（首次或 venv 损坏时使用）。**

- 在工作区内干净重建 `finetune_env312` venv（Python 3.12.13）
- 安装 torch cu121 + transformers / peft / trl / bitsandbytes / datasets / accelerate 等全套依赖
- flock 防并发锁，安装后自动核验 GPU（bf16 matmul）和各库版本
- 输出版本快照至 `finetune/logs/env_freeze.txt`，安装日志至 `finetune/logs/env_setup.log`

> ⚠️ **venv 重建后必须手动补装**：
> ```bash
> finetune_env312/bin/pip install nvidia-cublas-cu12==12.4.5.8
> ```
> 默认的 12.1.3.1 在 H20/sm_90 上会触发 `generate()` SIGFPE 崩溃（详见 MEMORY.md 四章）。

```bash
bash src/train/setup_env.sh
```

---

### 模板文件

#### `chat_template_train.jinja`
**训练专用 chat template。**

- 基于原模型自带模板，注入 `{% generation %}` 标记，使 `SFTTrainer` 的 `assistant_only_loss` 能识别 assistant 生成区
- 渲染文本与原模板**逐字一致**，不影响推理/评测结果
- 仅在 `train_sft.py` 的 `build_model_tok()` 中加载覆盖 tokenizer，推理/评测脚本不使用此文件

> ⚠️ 原模型 `chat_template.jinja` 缺少 `{% generation %}` 标记，若不覆盖会导致 `assistant_masks` 全 0 → loss 恒为 0 → 白训（详见 TASK.md 五、执行日志 2026-07-11）。
