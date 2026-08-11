# 工作区记忆（MEMORY）

> 本文件用于任务中断后重启时快速恢复上下文。**长期原则**记录在此，**任务进展/结果**增量记录在 `finetune/TASK.md` 的「执行日志」章节。

---

## 一、工作区

> **目录结构（2026-07-11 覆盖式更新）**

- **工作区根路径**：`/apdcephfs/private_hynnzhang/ServerFiles`

```text
ServerFiles/
├── MEMORY.md              工作区记忆（本文件，长期原则 + 环境事实）
├── finetune/              微调主体：代码/数据/日志/产物（详见 finetune/README.md）
│   └── data/update/       2026-07-15 新增：真实运行轨迹 + 最新20工具schema + 教师query生成Prompt（数据重建源）
├── fc_eval/               评测集/工具表（被 finetune 复用，训推同源；2026-07-15 已修复为20工具口径 + dataset.jsonl 扩充至100题）
├── model/Qwen/Qwen3___5-2B/   基座模型（~4.3G）
├── deploy/                FastAPI 推理服务（OpenAI 兼容 API，端口 8765）
└── finetune_env312/       正式训练 venv（Python 3.12.13，~5.5G，唯一）
```


## 二、核心维护原则（必须遵守）

1. **TASK.md 增量更新**：`finetune/TASK.md` 是增量维护文档，所有方案变更、执行结果一律**追加**到文末「五、执行日志」，不覆盖历史内容。每次追加带**当前时间**。
2. **所有产出留在工作区内**：任何工作结果（代码、数据、模型产物、日志、环境记录等）**只保存在 `/apdcephfs/private_hynnzhang/ServerFiles` 路径下**，禁止写到工作区以外的其他位置。
3. **训练结束保存可视化产出**：任何训练/微调任务（SFT、DPO 等）结束后，**必须自动保存持久化曲线图片**（至少含 `loss`、`accuracy/reward` 等关键指标）到工作区合适位置（如 `finetune/logs/pipeline/`），并尽量同步保存 `CSV` 等结构化数据，便于复盘和报告。
4. **训练编排耗时阈值规则**
> 每次开跑训练前，基于**实测 SFT 速度**预估「SFT + DPO 训练 + 评测」总耗时，据此选择编排：
- **总耗时 > 8h**：完成 SFT 后**先做 SFT 评测**，**暂不执行 DPO**（SFT adapter 保留，后续可单独承接 DPO）。用脚本 `finetune/src/train/run_sft_eval.sh`。
- **总耗时 ≤ 8h**：完成 SFT 后**自动接 DPO，并最终评测**。用脚本 `finetune/src/train/run_train_chain.sh ... 1`（末位 with_eval=1）。
- 当前实测（H20，本数据）：SFT ~5.1h（89s/step×189）、DPO **~7.25h（207s/step×126）**、评测 ~10min → 合计 **~12.5h > 8h** → 走"仅 SFT + 评测"分支；本轮 _v2 实际拆成两次独立启动，均已完成。
5. **评测 system prompt 必须与训练数据同源（2026-07-21 确立）**：任何评测（`eval_hf.py` 首步 / `eval_traj.py` 多步）的 system prompt 必须与训练数据一致，评测集侧统一从 `finetune/data/sft.jsonl` 动态载入（`fc_eval/traj_scene.py` 的 `SYSTEM_PROMPT = _load_train_system_prompt()`），**禁止在任何地方硬编码 system 副本**。hy3 生产长 prompt 仅作部署/对照参考（`HY3_PROD_SYSTEM_PROMPT`），**严禁用于评测**。教训：此前用 hy3 长 prompt 评测多步轨迹，导致微调模型在训练时从未见过的陌生 prompt 下被不成比例惩罚，得出伪"训练后弱于基线"结论；口径对齐后微调增益由 −10 翻转为 +17（详见 TASK.md 2026-07-21）。

## 三、关键背景（速览）

- 任务：Qwen3.5-2B 工具调用 LoRA 微调（**bf16 基座**，先 SFT 后 DPO），禁 think。基座量化方案：**已去 4bit QLoRA、改 bf16 全精度基座**（2026-07-13 采纳，比 4bit 快 ~3.4% 且省显存，详见 `finetune/TASK.md` 提速方案对比）。
- 数据已就绪：`finetune/data/sft.jsonl`(**1034 条**，1000 模板生成 + 34 真实轨迹) + `dpo.jsonl`(1000)，与评测集 0 重复、0 校验错误。**2026-07-15 已完成训推分布偏移修复**（详见下条 + TASK.md）：`name`→`text` 参数已全量迁移为 0 残留，工具后回复均值 17.8→64.3 字。
- **工具集版本（2026-07-15 更新，务必保留）**：DataCollection Agent 运行时可用工具已从 **22 个收缩为 20 个**，`ugc_get_house_info`、`ugc_get_indoor_info` 已被运行时移除（源码仍在仓库但不在白名单内）。其余 20 个工具名单不变，但**全部 20 个工具的 description 文本已更新**（更详细/更贴合实现，含中文语义说明），且 `ugc_get_item_catalog` 的检索参数由 `name` 改名为 `text`。最新真源：`finetune/data/update/tool_understanding.md`（20 工具自检表）+ 任意一条 `finetune/data/update/sft_20260715.jsonl` 样本的 `tools` 字段。**已全部对齐修复完成**：`fc_eval/tools_ugc.json`、`fc_eval/dataset.jsonl`、`finetune/data/sft.jsonl`/`dpo.jsonl`、`finetune/src/datagen/{gen_sft,prototypes,scene_db,toolset}.py` 均已同步为 20 工具 + `text` 参数口径（详见 TASK.md 2026-07-15 两条记录）。**仍是旧口径、未同步的**：`fc_eval/results/` 下所有历史评测结果（`qwen3.5-2b-hf-base`/`sft_v2`/`dpo_v2*` 等目录），与新 20 工具评测集不可直接比较，重跑评测时注意版本区分。
- **评测集已扩充（2026-07-15）**：`fc_eval/dataset.jsonl` 由 **40 题扩充到 100 题**（A_simple 40 / B_multistep 40 / C_ambiguous 20），由教师模型按 `教师模型query生成Prompt.md` 生成，**20/20 工具全部有 primary 覆盖**（此前 create/delete/move/place/paint_color/paint_texture/query_by_area/task 8 个工具 0 覆盖已补齐）。原 40 题备份于 `fc_eval/dataset.jsonl.bak40`。历史评测结果均基于旧 40 题，v3 评测须全部重跑。
- **训推分布偏移修复（2026-07-15，教师模型重写数据生成模板）**：`finetune/src/datagen/prototypes.py` 新增 8 个结果渲染函数（`_render_scene_summary`/`_render_player_context`/`_render_catalog` 等），参照 35 条真实轨迹（`finetune/data/update/sft_20260715.jsonl`）的回复风格重写所有原型的收尾文案（引用具体 unique_id/坐标/数量，不再是固定套话）；34 条真实轨迹（排除 1 条依赖废弃工具的）已增量并入 `sft.jsonl`。**该问题尚未完全消除**：新数据均值 64.3 字仍低于真实轨迹的 200 字，属模板生成的固有上限，后续应持续扩大真实轨迹占比（当前仅 3.3%）。
- **真实运行轨迹持续采集（2026-07-15 起）**：`finetune/data/update/sft_20260715.jsonl`，hy3-preview 在真实 GameRuntime 场景执行任务采集，共 35 条（34 条已并入 sft.jsonl，1条依赖废弃工具被排除）。Query 由教师模型按 `finetune/data/update/教师模型query生成Prompt.md` 规范生成。**需持续按 TASK.md「数据飞轮」扩量，目标 ≥1000 条真实轨迹逐步替代模板生成数据**。
- 训练脚本已落地：`finetune/src/{datagen,train,eval}/`，SFT 用 `run_sft_stepselect.sh`，DPO 用 `run_dpo_epochselect.sh`。
- 环境依赖：见 `finetune/requirements.txt`（torch 需按服务器实际 CUDA 安装，不可直接用本地 cu128 轮子）。


## 四、服务器环境事实（2026-07-10 核验）

- **服务器**：TencentOS 3.2 / **H20 96GB（sm_90）** / 驱动 535 / CUDA 12.2（nvcc 12.1）→ torch 用 **cu121**。
- **系统 Python 只有 3.9.16**，无法装 transformers 5.x（需 ≥3.10）。已用 `uv` 在工作区拉取 **CPython 3.12.13**：`.uv_python/cpython-3.12-linux-x86_64-gnu/bin/python3.12`。
- **训练用 venv（正式，唯一）**：`/apdcephfs/private_hynnzhang/ServerFiles/finetune_env312`（Python 3.12）。
  - 解释器：`finetune_env312/bin/python`；跑串联脚本用 `PY=<该 python> bash src/train/run_train_chain.sh ...`（服务器无 `python` 命令）。
- **依赖策略**：按平台自动选最新兼容版（不锁 requirements pin），torch=cu121。
- **工作区内落盘**：`.uv_python/`(解释器) `.uv_cache/` `.pip_cache/`(缓存) `finetune_env312/`(venv)；安装脚本 `finetune/src/train/setup_env.sh`（带 flock 单实例锁）；安装日志 `finetune/logs/env_setup.log`；版本快照 `finetune/logs/env_freeze.txt`。
- **重启接续**：若 `env_setup.log` 未见 "SETUP DONE"，重跑 `bash finetune/src/train/setup_env.sh`（有锁防并发、会干净重建 venv）。
- **⚠️ cuBLASLt 崩溃修复（2026-07-10 必须保留）**：默认装的 `nvidia-cublas-cu12 12.1.3.1`（随 torch cu121）在 **H20/sm_90 上 `generate()` 会触发 cuBLASLt 整数除零 SIGFPE**（`dmesg` 见 `divide error in libcublasLt.so.12`，`F.linear` 处崩溃，无 Python traceback）。**修复：`pip install nvidia-cublas-cu12==12.4.5.8`**（有 torch 依赖冲突 WARNING，可忽略）。若 venv 被重建，务必重新升级此包，否则所有 HF 推理/评测会崩。`DISABLE_ADDMM_CUDA_LT=1` 无效。
- **⚠️ SFT 训练两大坑（2026-07-11 已修，务必保留）**：
  1. **max_length 必须够大**：数据 system+22 工具 schema 前缀就约 **7600 token**，SFT 完整轨迹最长 **9336**、DPO 最长 **8116**。原脚本 `max_length=4096` + keep_start 截断会把 assistant(label) 全截掉 → **loss 恒为 0（白训）**，且 trl 逐样本报错在截断前、不触发，冒烟会假性通过。现值：SFT `max_length=10240`；DPO `max_length=8704`、`max_prompt_length=7808`。
  2. **assistant_only_loss 需 `{% generation %}` 标记**：模型自带 `chat_template.jinja` 无此标记 → 掩码全 0。已在 `finetune/src/train/chat_template_train.jinja` 放打标记版（渲染与原模板逐字一致，仅训练用；不影响推理/评测），`train_sft.py` 加载覆盖 tokenizer。
  - 验证真学习的信号：`loss>0 且下降、grad_norm>0、mean_token_accuracy>0`（全 0 即上述坑复发）。
- **基座量化（2026-07-13 采纳）**：`train_sft.py`/`train_dpo.py` 的 `build_model_tok` 已从 4bit NF4 QLoRA 改为 **bf16 全精度基座**（`AutoModelForCausalLM(dtype=bfloat16)` + `enable_input_require_grads()` + `gradient_checkpointing_enable`）；实测 SFT 比 4bit 快 ~3.4%、峰值显存 51.6→44.0GB。优化器仍 `paged_adamw_8bit`。
- **DPO 导入阻塞已修复（2026-07-13）**：`from trl import DPOTrainer`（trl 1.8）在 torch 2.5.1 上原报 `cannot import name 'FSDPModule'`，已在 `train_dpo.py` 头部加 FSDPModule shim 解除，DPO _v2 已实际完成训练（详见 TASK.md 五、执行日志 2026-07-14）。
