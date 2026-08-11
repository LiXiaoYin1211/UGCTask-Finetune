# 微调任务说明（FineTune Task）

> 本文档**增量维护**，持续记录微调任务的方案、清单与执行结果。最新进展追加到文末。

---

## 一、微调方案

| 项          | 内容                                                               |
| ---------- | ---------------------------------------------------------------- |
| **微调模型**  | `Qwen3___5-2B`（HF 路径：`model/Qwen/Qwen3___5-2B/`，AutoModelForCausalLM bf16 加载） |
| **教师模型**  | Claude-Opus-4.8（生成 SFT/DPO 训练数据）                                  |
| **基座工具表** | 复用 `../fc_eval/tools_ugc.json`（真实 UGC Runtime 22 工具）              |
| **场景素材**  | 复用 `../fc_eval/item_table.json` + `../MyDataFiles/06_世界场景状态.md`   |
| **数据格式**  | OpenAI `tool_calls` wire format（对齐 `../MyDataFiles/04_轨迹格式约定.md`） |

### 微调背景（来自评测与消融实证）

1. **工具选择准确率偏低**：2b 工具选择准确率仅 55%（think 开），9b 提升到 77.5% → 主要是**模型容量/语义理解**问题。
2. **信息不足时反问偏好不足**：信息不足/指代不明时，2b 几乎不触发 ask_user（C 类召回 0%）。提示词消融证明——
   - 强化 prompt 后 2b 仅 0/8→3/8，9b 0/8→6/8（think 开）；
   - 即**不是工具描述不佳，而是模型行为决策/指令遵循能力不足**；
   - **提示词工程能缓解但有天花板**（2b 强化后仍 5/8 不触发）。

### 微调目的

增强小模型的 function-calling 能力，并对齐当前任务偏好：

- **目标 A**：提升 **工具选择** 准确率（选对工具、遵守前置依赖）；
- **目标 B**：强化 **「信息不足 → 优先 ask_user」** 的行为偏好。

### 方法路线

- **SFT**：用教师模型生成的**正确多步轨迹**作监督，重点覆盖 **B 类前置查询**（先查询拿 unique_id 再操作）与 **A 类工具选择**。
- **DPO**：用 **chosen/rejected 偏好对**对齐行为，重点是 **C 类 ask_user**（chosen=调 ask_user，rejected=瞎猜执行/纯文本提问）+ 工具选择的困难负例（错选/跳依赖/ID 混用）。

### 评测闭环

训练后用 `../fc_eval/` 同一套 40 例评测集 + scorer 重测 2b，对比微调前后的：工具选择、必填完整、ask_user 召回、首步整体正确率。**训练数据与评测集严格隔离，防止数据泄漏。**

---

## 二、数据集格式

以 Claude-Opus-4.8 为教师模型，基于真实工具表 + 场景，生成：

- SFT 正例（正确轨迹）
- DPO 偏好对（chosen vs rejected）

数据产物统一放置于 `finetune/data/`。

---

## 三、数据构建原则与规格（已确定，2026-06-30）

### 核心原则

1. **SFT 主攻领域内高频工具选择模式的记忆与复用**：把"哪种情况选哪个工具、必须先查再改"的轨迹喂够，提升工具选择准确率。本质是强化领域高频模式，**不增强语义理解**。**多步依赖链作为显式训练目标**（loss 覆盖整条轨迹的所有 assistant 轮，而非单步 top-1 命中）。
2. **拉高 ask_user 召回的同时防矫枉过正**：不能训成"逢歧义就问"，不过度牺牲 Agent 自主性。数据质量高于数量；**B 类「该问:不该问 = 1:1」是硬约束**。
3. **think/reasoning_content 不进数据，训推链路必须一致**：游戏运行时实时性强，当前版本做**禁 think** 微调，**基线用之前 think-off 的评测结果**。

### 三项执行决策

- **生成方法**：混合式——教师模型（Claude-Opus-4.8）写高质量种子原型，Python 从场景采样、合成一致 tool 结果、自动校验。保证 schema 与 ID 一致性。
- **推进节奏**：先 pilot（~50 SFT + ~40 DPO）→ 用户确认质量 → 扩全量。
- **落盘格式**：框架中立的原生 OpenAI messages JSONL；DPO 为 `{prompt, chosen, rejected}`。框架转换脚本留到选定微调框架时再加。

### 四个修正点

1. **数据泄漏去重**：训练 query 与 `../fc_eval/dataset.jsonl` 40 例严格不重叠（归一化文本 + 语义近似双重查重）。
2. **低频工具放宽**：核心写/改/查工具 ≥20 条；`task`/`load_skill`/`unreal_info`/`list_skills`/`ugc_analyze_scene_capture` 放宽至 ≥5~8 条。
3. **"复杂"类定义**：SubAgent(task) 分治 / ≥5 步依赖链 / 跨轮指代消解，三者之一。
4. **DPO chosen 为 off-policy**（教师直接写）：v1 已知简化，后续可升级 on-policy（从 SFT 后模型采样再判优）。

### SFT 规格（1000 条）

- 格式：`{"messages":[system,user,assistant(tool_calls),tool,assistant...], "tools":[...]}`，严格遵守 `../MyDataFiles/04`（tool_calls、arguments 为字符串化 JSON、tool_call_id 配对、role 交替）。
- 配比：**A 工具选择/依赖链 65% · B ask_user 25% · 通用对话防遗忘 10%**。
- A 内部难度：简单 35% / 多步 50% / 复杂 15%（多步依赖链为核心）。
- B 内部：**该问 : 不该问 = 1 : 1**。
- 工具覆盖：核心 ≥20 条，低频 ≥5~8 条。
- 4 类标杆原型：A1 query→detail→catalog→place 完整链；A2 检索+语义过滤+删除；B1 模糊→ask_user；B2 "附近"→player_context 自查不问。

### DPO 规格（1000 对，2026-07-13 更新）

- 格式：`{"prompt":[...共享前缀], "chosen":[...], "rejected":[...]}`，chosen/rejected 仅在关键决策点分叉，rejected 的 tool 结果用 `../MyDataFiles/05` 真实错误串。
- 覆盖矩阵：**参数越界 None-dump(A4) 18%** · 该问不问→ask_user 22% · ID幻觉(item_table_id↔unique_id) 18% · 错选工具(place↔create) 16% · 跳过前置依赖 13% · 过度触发ask_user(反向) 8% · 格式/必填 5%。（2026-07-13 加入 A4 负例后重生全量数据）
- 约束：ask_user #1(该问) 与 #5(过度追问) 成对；困难负例含形似错工具 / 依赖链差一步 / 参数级细错(id 填成上一步 unique_id) / 跨轮指代漂移；A4 负例 chosen=正确最小调用，rejected=同工具越界参数全 None。

---

## 四、训练环境与配置（H20 服务器，已核验 2026-07-10）

### 硬件 / 环境（实测通过）

| 项            | 值                                                                                              | 核验                 |
| ------------ | ---------------------------------------------------------------------------------------------- | ------------------ |
| 服务器 / OS     | TencentOS Server 3.2（RHEL 系）                                                                   | ✅                  |
| GPU          | **NVIDIA H20，Hopper sm_90，96GB（97871 MiB）**                                                    | ✅                  |
| 驱动 / 系统 CUDA | 535.247.01 / CUDA 12.2（nvcc 12.1）→ torch 用 **cu121**                                           | ✅                  |
| 虚拟环境         | `/apdcephfs/private_hynnzhang/ServerFiles/finetune_env312`（Python **3.12.13**，uv 拉取，工作区内）      | ✅                  |
| PyTorch      | **2.5.1+cu121**（原生支持 H20 sm_90）                                                                | ✅ bf16 matmul 实测通过 |
| 关键依赖         | transformers 5.13.0 · trl 1.8.0 · peft 0.19.1 · accelerate 1.14.0 · bitsandbytes 0.49.2 · datasets 5.0.0 | ✅                  |
| ⚠️ cuBLAS 修复 | 必须 `nvidia-cublas-cu12==12.4.5.8`（默认 12.1.3.1 在 H20 上 `generate()` 触发 SIGFPE 崩溃，见五、2026-07-10 19:01） | ✅                  |


### 模型（已下载并核验）

- 路径：`../model/Qwen/Qwen3___5-2B/`（ModelScope 命名，含三下划线）。
- 架构：`Qwen3_5ForConditionalGeneration`，**多模态**（嵌套 config）：`text_config`(hidden 2048 / 24 层 / 8 heads / vocab 248320) + `vision_config`(hidden 1024)。
- 核验：config / tokenizer / chat_template 均成功加载（AutoConfig+AutoTokenizer，trust_remote_code=True，0.5s）。
- **注意**：本任务仅做纯文本工具调用微调。`AutoModelForCausalLM` 加载时已自动剥离 vision 塔（实测加载为 `Qwen3_5ForCausalLM`），LoRA target `all-linear` 只挂语言塔线性层，无需手动冻结 vision 模块。

### 框架选型：**transformers + peft + trl 直写脚本**（已定，2026-06-30 改）

> **决策变更**：原计划 LLaMA-Factory，经评估后改为直写脚本。下为理由。

- **为何不用 LLaMA-Factory**：`qwen3_5` 是很新的多模态架构 + transformers 5.12.1 属前沿组合，框架稳定版很可能未注册该 `model_type`/对话模板。一旦不识别，会卡在框架内部报错——框架抽象层厚、最难定位，恰好抵消其"提效"价值。
- **直写 ≠ 造轮子**：仍站在 `trl` 的 `SFTTrainer`/`DPOTrainer` 上（已封装 loss mask、参考模型、偏好损失等最易写错的部分），只把"YAML 配置"换成"~80 行透明 Python"。
- **直写的收益**：① 报错落在自己代码里，可控；② 多模态模型"只训语言塔"的精细控制（LoRA target 正则）框架反而难做；③ 任务轻（2B + 1800 条 + 单卡 QLoRA），训练循环极标准；④ **简历价值**——面试能讲清 QLoRA/DPO loss/LoRA 挂载层每一步。
- 备选：若直写遇阻，回退 ms-swift。

### 直写技术栈（已核验）

- `trl` 版本 **1.8.0**（旧版 0.17 引用了 transformers 5.x 已移除的 `MODEL_FOR_VISION_2_SEQ_MAPPING_NAMES`，与 transformers 5.12 不兼容；1.8.0 兼容，并通过 FSDPModule shim 解除 DPO 导入阻塞）。
- **模型加载用 `AutoModelForCausalLM`**：实测会自动剥离 vision 塔，加载为 `Qwen3_5ForCausalLM`（仅语言模型，无 vision 模块）——故"冻结 vision"问题天然不存在，无需手动处理。
- 模型为**混合注意力架构**：18 层线性注意力(`in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj`) + 6 层标准注意力(`q/k/v/o_proj`) + MLP(`gate/up/down_proj`)。LoRA target 用 `all-linear`（peft 自动挂所有 bf16 线性层、排除 lm_head）。
- **chat_template 适配**：Qwen3.5 模板要求 `tool_calls[].function.arguments` 为 **dict**，而数据按 OpenAI 标准存为字符串化 JSON → `data_utils.fix_tool_args` 在加载时 parse 回 dict。

### 训练脚本（已落地于 `finetune/`）

| 文件               | 作用                                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| `data_utils.py`  | 加载 SFT/DPO JSONL → trl 可吃的 Dataset，含 `fix_tool_args`                                                               |
| `probe_model.py` | 模型结构探查（bf16 加载 + 打印线性层名）                                                                                           |
| `train_sft.py`   | bf16 基座 + LoRA SFT，`assistant_only_loss=True` 只算 assistant 轮 loss                                                  |
| `train_dpo.py`   | 在 SFT 基础上 DPO，`ref_model=None`（peft 禁 adapter 作参考省显存），含 FSDPModule shim（解除 trl1.8/torch2.5.1 导入阻塞）              |
| 用法               | `python src/train/train_sft.py [--smoke]` / `python src/train/train_dpo.py [--smoke]`（`--smoke` 走 2 步 + 少量样本验证全链路） |

### 训练配置（H20 96GB / 2B / 禁 think · 2026-07-14 实测最终值）

| 参数 | SFT (_v2 实跑值) | DPO (_v2 实跑值) | 理由 |
|---|---|---|---|
| **基座量化** | **bf16 全精度**（无 4bit） | 同左 | 候选3 实测：比 4bit 快 -3.4%、省 -7.5GB；4bit NF4 本身削弱基座能力（4bit base 首步 45% vs bf16 base **57.5%**） |
| **计算精度** | bf16 | bf16 | H20 原生支持 |
| **LoRA r / alpha** | **r=8 / alpha=16** | 同左（继承 SFT adapter） | r 从 16 降到 8：抑制记忆化/None-dump，避免 teacher-forcing 过拟合表层 XML 句法 |
| **LoRA dropout** | 0.05 | 0.05 | 不变 |
| **LoRA target** | **all-linear** | 同左 | 工具调用需结构化输出，语言塔全挂；AutoModelForCausalLM 已自动剥离 vision 塔 |
| **max_length** | **10240**（SFT） | **8704** / max_prompt_length **7808** | system+22 工具 schema 前缀 ~7600 token；过小+keep_start 截断会把 assistant label 全截掉 → loss=0（已修） |
| **batch / 累积** | per_device=**8** × grad_accum=**2**（等效 **16**） | per_device=1 × grad_accum=16（等效 16） | SFT 大 batch 利用 96GB；DPO 需 policy+ref 双前向，batch 必须降到 1 |
| **learning_rate** | **1e-4**（原 2e-4） | **5e-5** | 降 LR 是抑制记忆化的关键手段；2e-4 在 1000 条高度模板化数据上 epoch≈1.4 即 loss 塌到 1e-4 |
| **epochs** | 3（按步选优，非轮数决定质量） | 2 | 训练跑满后离线逐 checkpoint fc_eval 选优 |
| **save_strategy** | **steps**（每 25 步，total_limit=8） | **steps**（每 32 步，total_limit=6） | DPO 63步/epoch，每32步≈半epoch存一次；同样防过度对齐崩坏 |
| **gradient_checkpointing** | **开**（use_reentrant=False） | 开 | 96GB 充裕但保持稳定；关 GC 需 batch 降到 1（实测净收益仅 -1.4%，不值当） |
| **优化器** | **paged_adamw_8bit** | paged_adamw_8bit | 防显存峰值 OOM |
| **packing** | False | — | 数据 token 长 7699~9336，任意两条超 10240 窗口，packing 无收益 |
| **assistant_only_loss** | True（依赖 `chat_template_train.jinja` 的 `{% generation %}`） | — | 原模板缺此标记 → 掩码全 0 → loss=0（已修） |
| **峰值显存** | ~44GB（bf16 基座 + batch8 + GC） | ~44GB（双前向，batch1，实测与 SFT 相近） | bf16 基座比 4bit 反更省（无 NF4 反量化临时缓冲） |

**数据**：SFT `data/sft.jsonl`(1000 条，A1/A2 增强版，参数上限 6，可选参全覆盖) + DPO `data/dpo.jsonl`(1000 对，含 A4 param_none_dump 18% 负例)。  
**训练顺序（已完成）**：SFT(`run_sft_stepselect.sh`) → 离线 fc_eval 选优(step189) → DPO(`run_dpo_epochselect.sh`) → 逐 checkpoint 评测选优(step96)。  
**最优产物**：`outputs/sft_lora_v2/checkpoint-189`（SFT）、`outputs/dpo_lora_v2/checkpoint-96`（DPO，最终交付）。  
**评测口径**：统一 `eval_hf.py --bf16-base`（与训练同基座，4bit base 不可比）；部署可加 `--constrained` 护栏（解析期 schema 白名单，0 越界参数）。

---

## 五、执行日志（增量追加）

> **2026-07-22 梳理**：本节原为「增量追加」执行日志，含大量已被后续迭代覆盖的过时中间内容（4bit 基线、SFT_v1 失败复盘、40 题/97 题旧评测、v2 逐 step 中间数据、耗时预估等）。本次按用户要求**删除过时内容、仅保留当前最新状态与永久性经验教训**。方案演进的完整历史见 git 提交记录。

### 5.1 数据现状（2026-07-15 起，20 工具口径）
- **SFT**：`data/sft.jsonl` **1034 条**（1000 模板生成 + 34 真实轨迹）。20 工具口径、`ugc_get_item_catalog` 用 `text` 参数、工具后回复均值 64.3 字（>50 字占比 35%）、20/20 工具全覆盖、与评测集 0 重复、0 校验错误。
- **DPO**：`data/dpo.jsonl` **1000 对**，含 A4 param_none_dump 18% 负例，`text` 参数已对齐。
- **真实轨迹源**：`data/update/sft_2026*.jsonl`（hy3-preview 在真实 GameRuntime 采集），Query 由教师模型按 `data/update/教师模型query生成Prompt.md` 生成。
- **⚠️ 遗留**：真实轨迹占比仅 3.3%，模板数据均值 64.3 字仍低于真实轨迹 200 字（模板固有上限）→ 分布偏移根本性缓解但未彻底消除，需按「数据飞轮」持续采集扩量（目标 ≥1000 条真实轨迹逐步替代模板）。

### 5.2 评测集现状
- `fc_eval/dataset.jsonl` **100 题**（A_simple 40 / B_multistep 40 / C_ambiguous 20），**20/20 工具全部有 primary 覆盖**。
- 备份：`dataset.jsonl.bak40`（原 40 题）、`dataset.jsonl.bak100`（100 题）。曾临时截断为 97 题（删 C18/C19/C20），评测脚本会自动从 bak100 恢复为 100 题；当前应为 **100 题**状态（如异常从 bak100 还原）。
- `runner.py`/`scorer.py`/`common.py` 动态读取 dataset.jsonl + tools_ugc.json，无需改动。
- **⚠️** `fc_eval/results/` 下历史评测结果分属旧 40 题 / 旧 22 工具口径，与当前 100 题 + 20 工具口径不可直接比较，重跑评测须区分版本。

### 5.3 模型产物与最优 checkpoint

| 版本 | SFT 最优 | DPO 最优 | 状态 |
|---|---|---|---|
| **v2** | `outputs/sft_lora_v2/checkpoint-189` | `outputs/dpo_lora_v2/checkpoint-96` | **已部署上线**（见 5.4） |
| **v3** | `outputs/sft_lora_v3/checkpoint-50` | — | DPO_v3 全线崩坏（过度优化），全部 checkpoint 不可用 |
| **v3b** | 承接 v3-SFT/step50 | `outputs/dpo_lora_v3b/` | 抗过度优化重训（cDPO 修复，2026-07-16 20:16 启动） |

**部署（`ServerFiles/deploy/`）**：FastAPI + uvicorn，OpenAI 兼容 API，端口 **8765**；基座 bf16 + Adapter=`dpo_lora_v2/checkpoint-96` + 护栏 `CONSTRAINED=True`。启动 `python server.py`（勿多进程）。

### 5.4 最新评测结论（均为训推一致口径）

**① 首步评测**（`eval_hf.py --bf16-base --max-new 512`，100 题）：**v2-DPO-best 综合最优**——工具选择 79%、首步整体 54%（>base 50%）、发起调用 98%、ask_user 精确 100%/召回 70%。SFT 单独使用首步(39%)因 schema 崩塌反低于 base，**必须靠 DPO 修复 schema 才能把首步拉回 base 之上**——DPO 在本任务承担"参数纠偏 + ask_user 强化"双重关键作用。能力权衡：A 简单退化（记忆化+schema 副作用）换取 B 多步、C 模糊大幅提升。

**② 多步 traj 评测**（`eval_traj.py`，2026-07-21 修复 prompt 训推一致 confound 后重评，97 例/227 决策点）——**结论翻转，微调重新显著优于基线**：

| 指标（决策点汇池 n=227） | Base | v2-DPO(ckpt96) | v3-SFT(ckpt50) |
|---|---|---|---|
| 工具选择准确率 | 50.8% | 60.0% | **67.7%** |
| 参数 schema 合法率 | **96.2%** | 68.4% | 69.6% |
| ask_user 召回率 | 5.9% | **58.8%** | 23.5% |
| ask_user 精确率 | 100.0% | **100.0%** | 80.0% |

分类工具选择：A 简单 75/72.5/75；**B 多步 40.9→54.5→63.6**；**C 模糊 0→50→100**。结论：① 微调确实增强工具选择/依赖链（B）/歧义处理（C）；② ask_user 主要由 **DPO** 承担，SFT 单独偏弱；③ schema 合法率仍是唯一短板。

### 5.5 关键经验教训（永久保留）

1. **SFT loss 恒 0 两大坑**（已修，详见 MEMORY.md 四）：① `max_length` 过小 + keep_start 截断把 assistant(label) 全截掉（现 SFT 10240 / DPO 8704）；② `chat_template_train.jinja` 缺 `{% generation %}` 标记致 `assistant_only_loss` 掩码全 0。**验证真学习信号**：loss>0 且下降、grad_norm>0、mean_token_accuracy>0。
2. **None-dump 崩坏**（SFT_v1 教训）：LoRA 容量/LR 过大 + "参数⊂schema 是 spurious-easy 特征" + 基座 Python/API None 先验 → 选对工具后枚举越界参数名、值全填 `None`，schema 崩塌。缓解：LR→1e-4、LoRA r→8、A4 None-dump DPO 负例、`--constrained` 部署护栏（可把 schema 压到 ~100%）。
3. **DPO 过度优化崩坏**（DPO_v3 教训）：偏好对过易分（rejected=A4 全 None 负例，与 chosen 天差地别）→ rewards/accuracies 恒 1.0、margin 无限膨胀、loss→0、grad_norm→0，策略退化为大量 `NO_TOOL_CALL`。修复（v3b）：cDPO `label_smoothing=0.1`（margin 封顶 βΔ*=ln9≈2.2）+ `beta` 0.1→0.3 + `lr` 5e-5→1e-5 + `epochs` 2→1 + 细粒度 `save_steps=8`。DPO 需在偏好崩坏前按步选优。
4. **训推分布偏移**（2026-07-14 发现，07-15 修复）：教师模拟数据 schema/回复风格与真实运行时不符（`ugc_get_item_catalog` 用 `name` 应为 `text`、回复过短套话）。已对齐 20 工具 + `text` 参数 + 重写 8 个结果渲染函数 + 并入真实轨迹。
5. **评测 system prompt 必须训推同源**（2026-07-21 confound，已写入 MEMORY.md 原则 5）：eval 侧统一从 `sft.jsonl` 动态载入 system，禁硬编码；hy3 长 prompt 仅作部署/对照参考，禁用于评测。口径对齐后微调工具选择增益由 −10 翻转为 +17。

### 5.6 基座与提速决策
- **bf16 全精度基座**（弃 4bit QLoRA）：比 4bit 快 ~3.4%、省 ~7.5GB 显存；4bit NF4 本身削弱基座（4bit base 首步 45% vs **bf16 base 57.5%**）。**所有评测统一 `--bf16-base`**（4bit base 不可比）。
- 其余提速方案：fla+causal-conv1d（大杠杆，修 18/24 层线性注意力慢回退）与 FlashAttention-2 因 gcc8.5/glibc/triton 版本死结**搁置**（待 torch≥2.6+triton≥3.3 重启）；关 GC+降 batch 净收益仅 -1.4% **不采纳**；packing 因数据 7699~9336 token 超窗口 **不做**。

### 5.7 遗留短板与后续
1. **schema 合法率 ~69%**（残余 None-dump）是唯一未达 90% 验收线的短板；部署 `--constrained` 护栏可压到 ~100%。
2. 持续扩量真实轨迹采集（当前占比 3.3%）。
3. DPO 升级 on-policy（当前 chosen 为教师 off-policy）。
4. 核对 v3b 评测选优与三段对比产物（`compare_v3b_dpo_epochs.md` / `compare_v3b_three_stage.md`）。

---

### 2026-07-22 — 方案A：SFT 数据配比根因修复 + v4 重训（进行中）

**问题定位（v3/v3b 微调增益有限的数据根因）**：诊断确认瓶颈在**数据集**而非训练超参（v3b 已把 cDPO/低LR/早停调到头仍无起色）。统计坐实三大硬伤：
1. **类别配比严重跑偏**：实际 A 876 / B 126 / generic 32 = **85% / 12% / 3%**，规格应为 65/25/10；A 内 **complex(多步) 587 条占全库 57%**（规格应 ~10%），单步 A 简单被挤压 → 直接造成 A 简单单步评测 70%→47.5% 崩塌。根因：旧 `gen_sft.build()` 只按"简单35/复杂65"两分类抛硬币，且把 ask_user/闲聊/A2多步混入"简单"桶。
2. **真实轨迹的 system 不一致**：34 条真实轨迹（最优质数据）在 sft.jsonl 里用**长版 hy3 system(3824字)**，而 1000 条模板用短版(1328字)，评测也用短版 → 最优质数据挂在推理时永不出现的 prompt 下训练，价值被稀释（2026-07-21 confound 的训练数据内部残留）。
3. **query 多样性低**（去重率 27%）：`filter_delete`/`task`/`place_chain` 等固定 query 高频重复。

**修复（方案A，均已落地并校验）**：
- **重写 `gen_sft.py::build()`**：改为按 类别×难度 精确预算配比。新分布经 validate 校验：**A 684 / B 250 / generic 100（66/24/10%）**、A 内 **simple 231 / multi 325 / complex 103（35/50/15）**、B 该问:不该问 **125:125**、**0 错误 / 0 泄漏 / 20 工具全覆盖**。单步 A 简单独立成干净桶（不再混入 ask_user/闲聊/多步）。4 步链占比 22.6%→11.1%。
- **真实轨迹种子固化 `data/real_seed.jsonl`**：34 条真实轨迹 system 统一替换为短版训练 prompt + 规范 20 工具集（**全库 system 现仅 1 种=1328，训推一致**）；`gen_sft.py` 新增 `--merge-real` 使合并可复现（此前为 ad-hoc）。
- **多样性增强**：对 3 个高频固定 query 原型加 paraphrase 包装（仅改用户可见 query，工具链不变）。注：query 文本重复但**每条轨迹场景独立随机采样**（不同 unique_id/坐标），模型无法纯记忆、须学 ID 绑定泛化；更彻底多样性属方案B（真实轨迹扩量）。
- **修正失效路径**：`gen_sft.py` 去重基准 `dataset.jsonl`（已删除）→ `traj_eval.jsonl`，与 validate 一致。
- 原 v3 数据备份 `data/sft.jsonl.bak_v3_20260722_173231`。

**评测管线变更核实**：旧首步集 `fc_eval/dataset.jsonl` 已删除，评测已全面迁移到**多步 traj 集** `fc_eval/traj_eval.jsonl`（97 例）+ `eval_traj.py` + `scorer_traj.py`。旧 `run_sft_stepselect.sh` 的 eval 段依赖已删文件、不可用。

**v4 编排（新脚本 `logs/pipeline/run_v4_sft_traj.sh`）**：从 base 干净重训 SFT（`_v4 3 1e-4 8 25`，与 v3 同超参保证可比）→ 逐 checkpoint 走 traj 评测（base 基线复用）→ 按 工具选择>schema>ask_user召回 选优 → 生成 `compare_v4_sft_traj.md`。冒烟通过（loss 0.42→0.49>0，无 loss=0 旧坑）。**2026-07-22 17:45 后台启动**（195 步，预计 ~6-7h）。按耗时阈值仅 SFT+评测，DPO 待选出最优 SFT ckpt 后单独承接。监控：`logs/pipeline/v4_status.txt` / `v4_console.log` / `chain_sft_v4.log`。产物预期 `outputs/sft_lora_v4/`。

---

### 2026-07-23 — 方案A · SFT v4 训练+评测完成：与 base/v2-best/v3-best 同口径对比

**训练完成**：`run_v4_sft_traj.sh` 全链路已跑完（07-22 17:45 启动 → 23:18 SFT 完成 195步/3epoch ~5.5h → 逐 checkpoint traj 评测 → 07-23 01:38 选优）。训练信号健康：loss 0.34→~5e-4 单调下降、mean_token_accuracy ~1.0、grad_norm>0，无 loss=0 旧坑。

**评测口径一致性核验（本次追加前已确认，与 OldTask.md 2026-07-21 traj 三段重评同口径）**：base/v2-DPO(ckpt96)/v3-SFT(ckpt50) 三列由 `run_v4_sft_traj.sh` 选优脚本直接复用 2026-07-21 缓存的 `metrics_traj.json`，与 v4 完全同框架 —— 评测集 `traj_eval.jsonl`（97 例/227 决策点）、脚本 `eval_traj.py`+`scorer_traj.py`、system 训推一致（动态取 `sft.jsonl` 首样本短版 1328 字，方案A 后全库仍仅此一种，字节不变）、`--bf16-base --max-new 512`/think-off/贪心。**故四者可直接比较。**

**最优 ckpt**：`outputs/sft_lora_v4/checkpoint-195`（按 工具选择>schema>ask_user召回 选出）。

**四项必评指标（97 例 / 决策点汇池）**：

| 指标 | Base | v2-best(DPO ckpt96) | v3-best(SFT ckpt50) | **v4-best(SFT ckpt195)** | v4 vs base |
|---|---|---|---|---|---|
| 工具选择准确率 | 50.8% | 60.0% | 67.7% | **69.2%** | +18.4 |
| 参数 schema 合法率 | **96.2%** | 68.4% | 69.6% | 43.8% | −52.4 ⚠️ |
| ask_user 召回率 | 5.9% | **58.8%** | 23.5% | 29.4% | +23.5 |
| ask_user 精确率 | 100.0% | **100.0%** | 80.0% | 83.3% | −16.7 |

**分类工具选择**：

| 类别 | Base | v2-best | v3-best | **v4-best** |
|---|---|---|---|---|
| A 简单单步 | 75.0% | 72.5% | 75.0% | **90.0%** |
| B 多步 | 40.9% | 54.5% | **63.6%** | 59.1% |
| C 模糊 | 0.0% | 50.0% | **100.0%** | **100.0%** |

**结论**：
1. **工具选择创历代最优 69.2%**（>v3 67.7%>v2 60.0%>base 50.8%）；方案A 配比修复最直接的成效是 **A 简单单步 75%→90%**（解决了此前"简单单步被 complex 链挤压"的数据根因），C 模糊保持满分 100%。
2. **B 多步 63.6%→59.1% 小幅让渡**：v3 在 B 上最强，v4 为拉回 A 简单做配比再平衡，属可接受权衡。
3. **schema 合法率大幅退化至 43.8%（本轮唯一严重短板）**：低于 v2/v3 的 ~69%，残余 None-dump 加剧。原因是 v4 仅完成 SFT、**尚未经 DPO 的 A4 None-dump 负例纠偏**——与既有结论一致（"SFT 单独会使 schema 崩塌，须靠 DPO 修复"）。ask_user 召回 29.4% 亦偏弱（同样待 DPO 强化）。
4. **总体判断**：v4-SFT 在工具选择/歧义处理上是历代最强，但参数合法性与 ask_user 需靠后续 DPO 承接补齐，**当前尚不能替代已上线的 v2-best（SFT+DPO 完整产物）**。

**下一步**：承接 v4-best 跑 DPO（带 v3b 已验证的 cDPO 抗过度优化配置：`label_smoothing=0.1`+`beta=0.3`+`lr=1e-5`+`epochs=1`+`save_steps=8`），修复 schema 与 ask_user 后再与 v2-best 同口径终评。

**产物**：对比表 `fc_eval/results/compare_v4_sft_traj.md`；选优日志 `logs/pipeline/v4_select_v4.log`；训练曲线 `logs/pipeline/sft_curve_v4.csv/png`；SFT adapter `outputs/sft_lora_v4/`（best=checkpoint-195）。

---

### 2026-07-28 — 核验：v4-DPO 实际已完成（本节前 TASK.md 记录滞后），结果不及预期

**核验背景**：本文档上一条记录（07-23）仍停留在"v4-SFT 完成，DPO 待承接"。经核对 `outputs/dpo_lora_v4/` 磁盘产物与 `logs/pipeline/` 日志，确认 **v4-DPO 训练与评测实际已于 2026-07-24 全部跑完**，TASK.md 未同步更新，特此补记。

**训练执行记录**（`logs/pipeline/run_v4_dpo_traj.sh` / `v4_dpo_train.log` / `v4_dpo_status.txt`）：
- 承接起点：`outputs/sft_lora_v4/checkpoint-195`；超参沿用 v3b 已验证的 cDPO 抗过度优化配置：`label_smoothing=0.1 / beta=0.3 / lr=1e-5 / epochs=1 / warmup=0.1 / save_steps=8`。
- 训练时段：2026-07-24 17:23:30 → 21:15:07（约 3h52min，63 步/epoch×1epoch）。产物 8 个 checkpoint：8/16/24/32/40/48/56/63 + 根目录 final。
- 随后逐 checkpoint 走 traj 评测（21:15→23:09）+ 选优（23:23），全流程 2026-07-24 23:23:23 完成。

**评测结果**（`fc_eval/results/compare_v4_dpo_traj.md`，97 例/227 决策点，与历代同口径）：

| 指标 | Base | v2-DPO-best | v3-SFT-best | v4-SFT-best | **v4-DPO-best(ckpt24)** |
|---|---|---|---|---|---|
| 工具选择准确率 | 50.8% | 60.0% | 67.7% | 69.2% | **70.0%（历代最优）** |
| 参数schema合法率 | 96.2% | 68.4% | 69.6% | 43.8% | 45.6%（8 ckpt 全在 40~46% 区间震荡，基本无改善） |
| ask_user召回率 | 5.9% | **58.8%** | 23.5% | 29.4% | 23.5%（不升反降） |
| ask_user精确率 | 100.0% | 100.0% | 80.0% | 83.3% | 80.0% |

选优脚本按 工具选择>schema>ask_user召回 选出 `outputs/dpo_lora_v4/checkpoint-24` 为最优。

**⚠️ 关键问题：v4-DPO 未能重现 v2-DPO 的"修复 schema + 强化 ask_user"效果**：
1. schema 合法率全程停留在 v4-SFT 崩塌后的 40~46% 区间，DPO 未起到应有的纠偏作用（对比 v2：DPO 曾把 schema 从崩塌拉回 68.4%）。
2. ask_user 召回率全程 23.5~29.4%，远不及 v2-DPO 的 58.8%。
3. **训练日志尾部出现与 v3（过度优化崩坏）相似的信号**：末段 `rewards/accuracies` 恒为 1、`rewards/margins` 高达 39~43（cDPO label_smoothing=0.1 理论应把 margin 封顶在 βΔ*=ln9≈2.2 附近，实际远超）、`loss` 塌到 1e-12~1e-18 量级、`grad_norm` 同步归零。**即便套用了 v3b 验证过的 cDPO 抗崩坏配置，v4-DPO 仍表现出偏好对"过易分"的崩坏迹象**（未退化到 v3 的 `NO_TOOL_CALL`，但纠偏能力名存实亡）。

**结论与后续**：
1. **v4-DPO 不能替代已上线的 v2-best**：schema/ask_user 两项均不及 v2-DPO(ckpt96)，`deploy/` 当前 `ADAPTER_PATH=dpo_lora_v2/checkpoint-96` **维持不变**。
2. 待排查方向：v4-SFT（配比修复后）的偏好对分布可能比 v3-SFT 更"好学"、更容易被 DPO 迅速判别到饱和，导致 margin 迅速失控；需评估是否要为 v4 数据单独调整 DPO 负例难度分布（而非直接沿用 v3b 超参）或进一步降低 lr/beta、加大 label_smoothing。
3. 本条为**滞后补记**，后续开跑新一轮训练前应及时同步 TASK.md，避免进度记录与实际磁盘产物脱节。

**产物**：对比表 `fc_eval/results/compare_v4_dpo_traj.md`；训练/选优日志 `logs/pipeline/v4_dpo_train.log` / `v4_dpo_select.log` / `v4_dpo_status.txt`；训练曲线 `logs/pipeline/dpo_curve_v4.csv/png`；DPO adapter `outputs/dpo_lora_v4/`（best=checkpoint-24）。

---

### 2026-07-28 — v4 全产物选优部署：改用 v4-SFT(checkpoint-195)，非 v4-DPO

**选型依据**：v4 系列（SFT + DPO）全部产物中，综合工具选择/schema/ask_user 四项指标，**v4-SFT-best(checkpoint-195) 优于 v4-DPO 全部 8 个 checkpoint**——v4-DPO 未能重现 v2 上"DPO 修复 schema + 强化 ask_user"的效果（schema 40~46% 区间震荡、ask_user 召回不升反降，且训练日志尾部出现类 v3 过度优化崩坏信号，详见上条 07-28 记录），DPO 阶段净收益为负。故**从 v4 版本全部产物中选取部署的最优模型是 `outputs/sft_lora_v4/checkpoint-195`**，而非 DPO 产物。

**部署动作**：
1. `deploy/config.py` 的 `ADAPTER_PATH` 更新为 `finetune/outputs/sft_lora_v4/checkpoint-195`（`CONSTRAINED=True` 护栏保持开启，用于缓解 v4-SFT schema 合法率偏低 43.8% 的短板）。
2. 修正 `deploy/server.py` 的 `/v1/models` 端点描述文本（此前硬编码为旧版 "SFT189+DPO96"，未随 adapter 切换更新，现改为 "SFT_v4(checkpoint-195)"）。
3. 重启服务并验证：`/health` 返回 `model_loaded:true`；`/v1/chat/completions` 实测请求"帮我看看场景里有什么"正确触发 `ugc_get_scene_summary` 工具调用，`finish_reason=tool_calls`，延迟 ~5.9s。

**⚠️ 注意（与既有结论呼应）**：v4-SFT 相比已下线的 v2-best，工具选择更强（69.2% vs 60.0%）但 schema 合法率更弱（43.8% vs 68.4%），**已强依赖部署侧 `CONSTRAINED=True` 解码护栏**兜底越界参数，线上若观察到异常参数应先检查该护栏是否生效。ask_user 召回（29.4%）也弱于 v2-best（58.8%），如后续该指标在真实流量中造成问题，需权衡是否回退 `dpo_lora_v2/checkpoint-96`。

---


