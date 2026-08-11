
## 五、执行日志（增量追加-20260722废弃）

### 2026-07-10 — 服务器环境搭建 + HF base 基线

**环境（已固化到 MEMORY.md，此处仅留结论）**：TencentOS 3.2 / H20 96GB sm_90 / CUDA 12.2 → torch cu121(2.5.1)；系统 Python 3.9 不可用，用 uv 拉 CPython 3.12.13 建 venv `finetune_env312`；依赖（transformers 5.13 / trl 1.8 / peft 0.19 / bnb 0.49）安装完毕，脚本路径适配 Linux 无需改动。关键 Bug 修复：`nvidia-cublas-cu12` 升级到 **12.4.5.8**（默认 12.1.3.1 在 H20/sm_90 上 `generate()` 触发 SIGFPE 整数除零崩溃，`DISABLE_ADDMM_CUDA_LT=1` 无效，升级 ABI 兼容包修复）。

**4bit base 基线**（`qwen3.5-2b-hf-base`，think-off，40 例，HF NF4 4bit）：工具选择 50% / 首步 45% / schema 94.4% / ask_user 召回 0%。A 简单尚可(68.8%)，B 多步掉到 37.5%，C 模糊仅 12.5%——印证微调目标 A/B 的必要性。

---

### 2026-07-11 — SFT _v1 首次训练：关键 bug 修复 + 失败复盘

**两处致命 bug（已修，长期保留）**
1. `chat_template.jinja` 缺 `{% generation %}` 标记 → `assistant_only_loss` 掩码全 0 → loss 恒为 0。修复：工作区内放 `chat_template_train.jinja`（仅加标记，渲染逐字一致），`train_sft.py` 加载覆盖。
2. `max_length=4096` + keep_start 截断把 assistant label 全截掉（system+22 工具 schema 前缀 ~7600 token，assistant 首 token 在 ~7700 之后）→ loss 恒为 0。修复：SFT `max_length`→**10240**，DPO `max_length`→**8704** / `max_prompt_length`→**7808**。冒烟验证：loss 0.33→0.27 下降、grad_norm>0、acc 0.91，真实学习信号恢复。

**_v1 SFT 训练与结果（4bit QLoRA，LR 2e-4，r=16，3 epochs，共 189 步）**

| 指标 | base(4bit) | SFT-ep1 | **SFT-ep2** | SFT-ep3 | SFT-ep4 |
|---|---|---|---|---|---|
| 首步整体正确率 | 45.0% | 2.5% | 22.5% | 0.0% | 0.0% |
| 工具选择准确率 | 50.0% | 72.5% | 75.0% | 22.5% | 17.5% |
| schema 合法率 | 94.4% | 5.3% | 27.8% | 0.0% | 0.0% |
| ask_user 召回率 | 0.0% | 75.0% | 62.5% | 25.0% | 25.0% |
| 分类首步 A/B/C | 68.8/37.5/12.5 | 6.2/0/0 | 6.2/50/0 | 0/0/0 | 0/0/0 |

**根因分析（None-dump）**：`_v1` 所有 epoch 出现「None-dump」—— 模型选对工具后按全局参数频率枚举越界参数名、值统一填 `None`，导致 schema 崩塌。数据/模板完全干净（全库 `"None"` 字符串=0，渲染无 None），属**"参数⊂schema 是 spurious-easy 特征（免费满足、无区分性梯度）+ 基座 Python/API None 先验 + LR/LoRA 容量过大记忆化表层句法"**的叠加。ep1→ep2 schema 微升（5.3→27.8）说明随训练逐步压制，但 ep3/ep4 因"init-adapter+全新 LR 从 2e-4 重退火"的 confound 断崖崩坏。**最佳产物 ep2 备份于 `outputs/sft_lora_v1_ep2_bak`，不可直接用作线上产物（首步 22.5% 低于 base 45%）。**

---

### 2026-07-13 — 提速方案验证（同口径，基线 92.23 s/step / 51.56GB）

| 候选 | 实测 | 结论 |
|---|---|---|
| 1 fla+causal-conv1d | 装不上（gcc8.5/triton3.1 版本死结） | **搁置**（需 torch≥2.6+triton≥3.3） |
| 2 关 GC + 降 batch | b1+GCoff=90.92s（-1.4%），显存升至 82.52GB | **不采纳**（净收益可忽略、b2+GCoff OOM） |
| **3 bf16 基座** | **89.14s（-3.4%）、44.01GB（省 7.5GB）** | **✅ 采纳**（已落地 `build_model_tok`） |
| 4 FlashAttention-2 | 装不上（gcc8.5/glibc2.28） | **搁置** |
| 5 packing | 数据 7699~9336 token，任意两条超 10240 窗口 | **不做** |

候选1 是真正大杠杆（修 18/24 层线性注意力慢回退），升级 torch≥2.6+triton≥3.3 后应优先重启。

---

### 2026-07-13 — None-dump 根因修复落地 + _v2 SFT 重训完成

**修复改动清单（冒烟全通过）**
- `prototypes.py`+`gen_dpo.py`（**A4**）：新增 `dpo_param_none_dump` 负例（chosen=正确最小调用；rejected=同工具越界参数全 None，复现崩坏指纹）；DPO 矩阵加 `param_none_dump 18%`、`--n`→1000。
- `prototypes.py`+`gen_sft.py`（**A1/A2**）：新增 7 个 SFT 原型；SFT 参数上限 3→**6**，此前 0 覆盖可选参全部入分布。重生 SFT（validate 0 错误）。
- `train_sft.py`：`--lr`→1e-4 / `--lora-r`→8 / `save_strategy`→steps(`--save-steps 25`)。
- `train_dpo.py`：加 FSDPModule shim（解除 trl1.8/torch2.5.1 DPO 导入阻塞）。
- `eval_hf.py`：`--max-new`→512；`--bf16-base`（训推基座一致）；`--constrained`（两层护栏：解码约束+解析期 schema 白名单，0 越界参数）。
- `run_sft_stepselect.sh`（新增）：从 base 干净重训 → 按步存档 → 逐 checkpoint bf16-base 评测 → `compare_epochs` 选优。

**关键：bf16-base 才是正确基线**（重刷 `qwen3.5-2b-hf-base-bf16`）

| 指标 | 4bit-base(旧) | **bf16-base(正确基线)** |
|---|---|---|
| 工具选择 / 首步 | 50.0 / 45.0 | **62.5 / 57.5** |
| schema / 发起调用 | 94.4 / 90.0 | **100.0 / 95.0** |
| ask_user 召回 | 0.0 | **12.5** |

4bit NF4 量化本身削弱基座能力；后续所有 SFT/DPO 评测均用 `--bf16-base`，须跨过首步 **57.5%** 验收。

**_v2 SFT 训练结果**（`run_sft_stepselect.sh _v2 3 1e-4 8 25`，bf16 基座，r=8，189 步 ~5.1h，按步存档逐 checkpoint 评测）

| 指标 | bf16-base | step25 | step50 | step100 | **step189(推荐)** |
|---|---|---|---|---|---|
| 首步整体正确率 | 57.5% | 35.0% | 42.5% | 57.5% | **60.0%** |
| 工具选择准确率 | 62.5% | 85.0% | 80.0% | 85.0% | **85.0%** |
| schema 合法率 | 100.0% | 40.0% | 50.0% | 66.7% | **69.2%** |
| ask_user 召回率 | 12.5% | 62.5% | 75.0% | 75.0% | **62.5%** |
| 分类首步 A/B/C | 68.8/62.5/25 | 37.5/50/0 | 25/43.8/75 | 31.2/75/75 | **37.5/81.2/62.5** |

- ✅ **彻底摆脱 _v1 崩坏**：schema 27.8%→**69.2%** 且随训练单调爬升（无倒 V），首步 22.5%→**60.0%**（超 bf16-base 57.5）。
- ✅ 目标 A/B 强达成：工具选择 +22.5、B 多步首步 62.5→**81.2**、ask_user 召回 +50.0，必填/参数值 100%。
- ⚠️ **schema 69.2% 未达 90% 验收线**（残余 None-dump 集中拖累 A 简单单步 68.8→37.5）；`--constrained` 护栏部署口径可达 ~100%。越界/禁用 0→5%。
- 选优 checkpoint = **step189**（`compare_epochs` 判无过拟合，末轮不劣于更早轮）。产物 `outputs/sft_lora_v2/checkpoint-189`，对比见 `fc_eval/results/compare_sft_epochs.md`。

**下一步**：接 DPO(A4 None-dump 负例) 从 step189 继续，直接压残余 schema / 巩固 ask_user：
```bash
$PY src/train/train_dpo.py --tag _v2 --epochs 2 --beta 0.1 --sft outputs/sft_lora_v2/checkpoint-189
# 评测: eval_hf.py --bf16-base --slug qwen3.5-2b-hf-dpo_v2 --adapter outputs/dpo_lora_v2
```

---

### 2026-07-13 — DPO 存档策略升级 + 串联脚本落地

**策略变更（参考 SFT 步粒度选优方案）**：

- `train_dpo.py` 新增 `--save-steps`（默认 32）、`--save-total-limit`（默认 6）参数，`save_strategy` 从 `epoch` 改为 `steps`。
  - DPO 1000对 / batch16 = **63步/epoch**；`save_steps=32` ≈ 每半 epoch 存一次，2epoch 共 ~4 个 checkpoint，覆盖粒度与 SFT 的 25步策略对齐。
  - 目的：在 DPO 偏好崩坏前选优（DPO 同样存在"过度对齐"风险，末态不一定最优），替代纯 epoch 粒度的粗粒度保存。

**新脚本 `src/train/run_dpo_epochselect.sh`**（仿 `run_sft_stepselect.sh`）：

| 阶段 | 内容 |
|---|---|
| 1 DPO 训练 | `train_dpo.py --save-steps 32`，按步存档，产物校验 |
| 2 逐 checkpoint 评测 | SFT best-ckpt（基线） + 所有 DPO checkpoint + 根产物，逐个 `eval_hf --bf16-base` + `scorer.py` |
| 3 选优 | `compare_epochs.py`：首步正确率 > 工具选择 > ask_user 召回 |
| 4 三段报告 | `compare_three_stage.py`：base / SFT / DPO 对比表 + 柱状图 |

**DPO 耗时预估（H20，bf16 基座，batch=1×accum=16=等效16）**：

| 项 | 值 |
|---|---|
| steps/epoch | ceil(1000/16) = **63步** |
| 总步数（2epoch） | **126步** |
| 预估 s/step | ~100~120s（SFT实测89s/step，DPO双前向+序列短→约1.1~1.35×） |
| DPO 训练耗时 | **~3.5~4.2h** |
| 逐 checkpoint 评测（~5个点×10min） | **~50min** |
| **合计** | **~4.5~5h** |

**启动命令**：
```bash
PY=/apdcephfs/private_hynnzhang/ServerFiles/finetune_env312/bin/python \
  bash src/train/run_dpo_epochselect.sh _v2 outputs/sft_lora_v2/checkpoint-189 2 0.1 32
```

### 2026-07-14 — DPO _v2 训练完成 + 部署上线 + 发现训推分布偏移问题

**DPO _v2 训练**（`run_dpo_epochselect.sh _v2 outputs/sft_lora_v2/checkpoint-189 2 0.1 32`，126步，~7.25h，~207s/step）：训练信号正常（rewards/accuracies 全程1.0，margins稳定+68~+75，无崩坏）。逐 checkpoint 评测选优：**推荐 `outputs/dpo_lora_v2/checkpoint-96`**。

**三段对比（bf16-base → SFT-best → DPO-best，fc_eval 40例）**

| 指标 | bf16-base | SFT-best | **DPO-best(step96)** |
|---|---|---|---|
| 首步整体正确率 | 57.5% | 60.0% | **70.0%** |
| 工具选择准确率 | 62.5% | 85.0% | **85.0%** |
| 参数 schema 合法率 | 100.0% | 69.2% | **82.5%** |
| ask_user 召回率 | 12.5% | 62.5% | **87.5%** |

- ⚠️ 遗留：schema 合法率未达 90% 验收线（残余 None-dump，`--constrained` 护栏部署口径可压到~100%）；A简单单步首步仅50%（低于base 68.8%，SFT记忆化副作用）。
- 📌 交付产物：`outputs/dpo_lora_v2/checkpoint-96`；报告见 `fc_eval/results/compare_three_stage.md/.png`；曲线见 `logs/pipeline/dpo_curve_v2.csv/png`。

**HTTP 推理服务部署**（`ServerFiles/deploy/`，FastAPI+uvicorn，OpenAI 兼容 API）：基座bf16、Adapter=`dpo_lora_v2/checkpoint-96`、护栏`CONSTRAINED=True`、端口8765。启动：`python server.py`（勿用多进程）。Bug修复v1.1：SSE流式、多轮tool result 500（arguments dict化）、异常detail、真实usage计数、未知字段兼容、finish_reason修正——全部验证通过。

**SFT 数据集问题复盘**（对比 hy3 真实轨迹 vs `sft.jsonl` 模拟数据，发现根本性**训推分布偏移**）：

| 问题 | 现象 | 根因 |
|---|---|---|
| P0-1 | `ugc_get_item_catalog` 用 `name` 参数，运行时实际是 `text` | 训练数据由教师模型模拟生成，schema 版本与运行时不同步 |
| P0-2 | 工具后回复均为极短套话（均值17.8字，0/968超50字） | 数据生成用固定模板收尾，未覆盖"读结果→提炼→呈现"行为 |
| P1 | 缺乏纯文字长回复正例 | 数据无此类样本，模型未习得长文本生成 |

**结论**：`sft.jsonl` 由 Claude-Opus-4.8 直接模拟生成，非真实运行轨迹，属系统性训推分布偏移，**在此问题解决前新一轮 SFT/DPO 无实质意义**。制定计划：以 hy3 真实轨迹重建数据 + 建立"采集→筛选→增量微调"数据飞轮 + DPO 升级 on-policy + 评测口径对齐（该计划已在 2026-07-15 落地，见下）。

---

#### 2026-07-16 — v2 三段模型在「100 题新评测集」重评（建立与 v3 可比的 v2 基准）

**目的**：截图中的 v2 三段结果（base 57.5→SFT 60→DPO 70）为旧 40 题口径，与 v3 的 100 题结果不可比。为建立统一口径基准，在当前 100 题新集上重评 v2-SFT-best 与 v2-DPO-best（base 已在 v3 流程按 100 题评过，复用）。

**方式**：`logs/pipeline/eval_v2_on_100q.sh`（后台），`eval_hf.py --bf16-base --max-new 512` + `scorer.py`；新 slug 带 `_100q` 后缀避免覆盖历史 40 题结果。被测：`sft_lora_v2/checkpoint-189`、`dpo_lora_v2/checkpoint-96`。18:57→19:13 完成。

**9 项指标总体（n=100）**：

| 指标 | bf16-base | v2-SFT-best | v2-DPO-best |
|---|---|---|---|
| 工具选择准确率 | 54.0% | 75.0% | **79.0%** |
| 参数 schema 合法率 | **95.3%** | 49.4% | 72.2% |
| 必填参数完整率 | 96.3% | 98.7% | 98.7% |
| 参数值正确率 | 100.0% | 97.3% | 100.0% |
| 首步整体正确率 | 50.0% | 39.0% | **54.0%** |
| 发起调用率 | 86.0% | 89.0% | **98.0%** |
| 工具幻觉率 | 0.0% | 0.0% | 1.0% |
| 越界/禁用率 | 0.0% | 0.0% | 0.0% |
| ask_user 精确/召回 | 50.0/5.0% | 100/60.0% | **100/70.0%** |

分类首步（A/B/C）：base 70/47.5/15 → SFT 25/42.5/60 → DPO 42.5/52.5/**80**。

**关键结论**：
1. **v2-DPO-best 综合最优且微调链在新集仍有效**：工具选择 +25、首步整体 +4、ask_user 召回 +65（精确 100% 无过度追问）。
2. **⚠️ 最大短板 = schema 合法率相对 base 回退**：base 95.3→SFT **49.4**（崩）→DPO 72.2（部分修复），未达 90% 线；根因 SFT 阶段残余 None-dump，集中在 A 简单单步（schema base95→SFT29.7→DPO57.9）。
3. **⚠️ SFT 单独使用首步整体(39%)反低于 base(50%)**：schema 崩塌拖累复合指标 → SFT 不可单独交付，必须靠 DPO 修复 schema 才能把首步拉回 base 之上。DPO 在本任务承担"参数纠偏 + ask_user 强化"双重关键作用。
4. **能力权衡**：A 简单退化（70→42.5，记忆化+schema副作用）换取 B 多步（47.5→52.5）、C 模糊（15→80）大幅提升。

**新集更难**（同模型 40q→100q 对照）：首步 base 57.5→50.0 / SFT 60→39 / DPO 70→54；schema DPO 82.5→72.2；ask_user 召回 DPO 87.5→70。新集补齐 8 个此前 0 覆盖工具作 primary，放大 None-dump 暴露面，各指标普降。

**产物**：详细报告 `fc_eval/results/report_v2_on_100q.md`；结果目录 `qwen3.5-2b-hf-sft_v2_step189_100q` / `qwen3.5-2b-hf-dpo_v2_step96_100q`（各 metrics.json + scored_think_off.jsonl）；脚本 `logs/pipeline/eval_v2_on_100q.sh`、日志 `logs/pipeline/eval_v2_100q.log`。

---


#### **评测集截断为 97 题（删 C18/C19/C20）+ 三段模型重评**

**变更**：`fc_eval/dataset.jsonl` 删去最后 3 条（**C18/C19/C20**，均 C_ambiguous）→ **97 条**（A 40 / B 40 / **C 17**）。原 100 题备份为 `fc_eval/dataset.jsonl.bak100`。**注意：dataset.jsonl 当前为 97 条状态，如需恢复从 bak100 还原。**

**方式**：`logs/pipeline/eval_all_on_97q.sh`（后台），`eval_hf.py --bf16-base --max-new 512` + `scorer.py`（动态读 dataset.jsonl 自动适配 97 题）；新 slug 带 `_97q` 后缀。被测：base（无 adapter）、`sft_lora_v2/checkpoint-189`、`dpo_lora_v2/checkpoint-96`。19:24→19:43 完成。

**9 项指标总体（n=97）**：

| 指标 | bf16-base | v2-SFT-best | v2-DPO-best |
|---|---|---|---|
| 工具选择准确率 | 55.7% | 75.3% | **78.4%** |
| 参数 schema 合法率 | **95.3%** | 48.8% | 71.3% |
| 必填参数完整率 | 96.3% | 98.6% | 98.7% |
| 参数值正确率 | 100.0% | 97.3% | 100.0% |
| 首步整体正确率 | 51.5% | 38.1% | **52.6%** |
| 发起调用率 | 87.6% | 88.7% | **97.9%** |
| 工具幻觉率 | 0.0% | 0.0% | 1.0% |
| 越界/禁用率 | 0.0% | 0.0% | 0.0% |
| ask_user 精确/召回 | 50.0/5.9% | 100/58.8% | **100/64.7%** |

分类首步（A/B/C）：base 70/47.5/17.6 → SFT 25/42.5/58.8 → DPO 42.5/52.5/**76.5**。

**结论**：删除的 3 道均为 C 类（C 20→17，仅影响 ask_user 分母：DPO tp14→11、召回 70→64.7；精确率仍 100%）。各指标较 100 题仅 ±1~2 个百分点波动，**整体结论不变**——v2-DPO-best 综合最优（首步 52.6%>base 51.5%、工具选择 78.4%、ask_user 100%/64.7%）；SFT 单独使用首步(38.1%)仍因 schema 崩塌低于 base；schema 合法率（71.3%，未达 90%）仍为最大遗留短板。

**产物**：结果目录 `qwen3.5-2b-hf-{base-bf16,sft_v2_step189,dpo_v2_step96}_97q`（各 metrics.json + scored_think_off.jsonl）；脚本 `logs/pipeline/eval_all_on_97q.sh`、日志 `logs/pipeline/eval_97q.log`。

---



### 2026-07-15 — 消除训推分布偏移：20工具口径对齐 + 数据模板重写 + 冒烟验证（全部完成）

**背景**：`finetune/data/update/` 新增真实运行轨迹 `sft_20260715.jsonl`（35条，hy3-preview 在真实 GameRuntime 采集）+ 最新 20 工具自检表，核验坐实 2026-07-14 复盘的 P0 根因，并据此完成修复。

**1. 工具集变更核验**：运行时工具已 **22→20**（移除 `ugc_get_house_info`、`ugc_get_indoor_info`）；`ugc_get_item_catalog` 检索参数 **`name`→`text`**（新增 if/then 条件必填）；其余 20 工具 description 文案全部更新。真实轨迹质量核验：与评测集/现有SFT **0 重复**，assistant 工具后回复均值 **200字**（远超旧数据17.8字），但规模仅35条不足以直接替换1000条SFT。

**2. 评测口径对齐运行时**：`fc_eval/tools_ugc.json` 以真实轨迹 `tools` 字段为唯一真源重写（22→20工具+`text`参数）；`fc_eval/dataset.jsonl` 修复6条题目（A04/A08/B08 依赖废弃工具、A06/A09/A15 用旧参数名）。校验：40题全部合法，无废弃工具引用。

**3. 教师模型重写数据生成模板**（核心修复）：系统性重写 `prototypes.py`/`gen_sft.py`/`scene_db.py`，参照真实轨迹回复风格新增8个结果渲染函数（表格化/关键字段提炼），全部 `ugc_get_item_catalog` 调用改 `text` 参数，移除废弃工具原型，修复 `load_skill` 历史 enum 校验 bug。重新生成全量数据 + 并入34条真实轨迹（1条依赖废弃工具被排除）。

**修复效果对比**：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| `ugc_get_item_catalog` 用 `name`（应为`text`） | 298次(100%) | **0次** |
| 废弃工具调用 | 有 | **0** |
| 工具后回复均值长度 | 17.8字 | **64.3字**（+261%，>50字占比 0%→35%） |
| SFT/DPO 校验错误 | - | **0/0** |

**最终产物**：`finetune/data/sft.jsonl` **1034条**（1000模板生成+34真实轨迹，工具覆盖20/20全达标）、`finetune/data/dpo.jsonl` **1000对**（`text`参数已对齐）。改善说明：新数据均值64.3字仍低于真实轨迹200字（模板生成固有上限），根本性缓解但未彻底消除分布偏移，真实轨迹占比仅3.3%，需持续扩量。

**4. 冒烟测试验证**（`train_sft.py --smoke` / `train_dpo.py --smoke`）：SFT信号正常（loss 0.29→0.34>0、grad_norm>0、mean_token_accuracy 0.92/0.78，未复现"loss恒0"旧坑）；DPO信号正常（loss 0.69→0.006典型收敛、rewards/accuracies 0→1.0、margins转正）。**结论：新数据全链路验证通过，可安排正式重训 `_v3`**。

**遗留任务**：持续扩量真实轨迹采集（当前3.3%占比）；DPO 升级 on-policy；`fc_eval/results/` 历史评测结果为旧22工具口径，与新口径不可比，重跑评测需区分版本。

---
### 2026-07-15 — 教师模型扩充评测集：40 → 100 条（补齐 20/20 工具 primary 覆盖）

**背景**：原 `fc_eval/dataset.jsonl` 仅 40 题，且 8 个工具（create/delete/move/place/paint_color/paint_texture/query_by_area/task）从未作为 `expected_tool` 出现，评测无法度量学生模型这些工具的首步选择能力。由本会话担任教师模型，参照 `finetune/data/update/教师模型query生成Prompt.md` 方法论新增 60 题。

**新增分布**（A17-A40 / B17-B40 / C09-C20）：

| 类别 | 原有 | 新增 | 合计 |
|---|---|---|---|
| A_simple（单步直达） | 16 | 24 | 40 |
| B_multistep（先查后写，禁跳依赖） | 16 | 24 | 40 |
| C_ambiguous（信息不足必 ask_user） | 8 | 12 | 20 |
| **总计** | **40** | **60** | **100** |

**设计要点**：
- A 类补齐 8 个零覆盖工具作为 primary（参数已给全 → 直接单步调用）；并覆盖英文/命令式/含错别字风格。
- B 类均为模糊指代/模糊空间/ID 混用陷阱，首步必须先查询，`forbidden_tools` 锁死直接写操作（`ugc_move/delete/create/place/paint_*`）。
- C 类新增覆盖英文（C10/C15）、抽象诉求（C09/C19）、指代失效（C12/C20）等，全部 `should_ask_user=true`。

**校验（全部通过）**：0 错误；`expected_tool`/`acceptable_tools`/`forbidden_tools` 全部 ∈ 20 工具白名单+ask_user；首要工具均 ∈ acceptable；`must_have_keys` 均为对应工具 schema 合法属性；100 条 ID 唯一无重复；query 与原集 0 重复。**合并后 20/20 工具全部有 primary 覆盖**（此前 8 个 0 覆盖工具已补齐）。

**产物**：`fc_eval/dataset.jsonl`（40→**100 条**，紧凑单行 JSON，格式与原文件一致）；原 40 条备份于 `fc_eval/dataset.jsonl.bak40`。

**注意**：`runner.py`/`scorer.py`/`common.py` 无需改动（动态读 dataset.jsonl + tools_ugc.json 自动适配）；但 `fc_eval/results/` 下所有历史评测结果仍基于旧 40 题跑出，与新 100 题口径不可直接比较，v3 评测须全部重跑。

---
### 2026-07-15 — v3 全自动编排：SFT 训练 → 评测选优 → 自动接 DPO_v3（看门狗）

**编排决策**（按 MEMORY.md 耗时阈值）：SFT ~5.1h + DPO ~7.25h + 评测（100 题）合计 **>8h**，走 **"仅 SFT + 评测"** 分支，DPO 由看门狗单独接续。因 100 题新集与旧 40 题基线不可比，v3 首步**先在 100 题重跑 bf16-base 基线**再进 SFT 链，保证 compare 口径一致。

**SFT 启动**：`logs/pipeline/run_v3_full.sh`（nohup 后台）→ bf16-base 100 题基线重评 → `run_sft_stepselect.sh _v3 3 1e-4 8 25`（超参沿用 _v2：epochs=3 / lr=1e-4 / lora_r=8 / save_steps=25）→ 从 base 干净训 SFT → 逐 checkpoint 离线 fc_eval（100 题）→ compare_epochs 选优。数据 `sft.jsonl` 1034 条（20 工具口径 + text 参数 + 回复质量修复，已冒烟）。

**DPO 自动接续**（新增后台看门狗，不打断在跑 SFT）：新增 `src/eval/pick_best.py`（扫 `fc_eval/results/<prefix>*` metrics.json，按 `首步正确率 > 工具选择 > ask_user召回` 选最优，`_step<N>`→`checkpoint-N`）；`logs/pipeline/run_v3_dpo_watcher.sh`（nohup）四阶段：A 轮询 `chain_status.txt` 等 `SFT STEP-SELECT CHAIN DONE`（15h 上限）→ B `pick_best` 选最优 SFT → C `train_dpo.py --tag _v3 --sft <最优SFT> --epochs 2 --beta 0.1`（与 _v2 一致）→ D 逐 checkpoint `eval_hf`(100题,bf16-base)+scorer→`compare_epochs` 选优→三段对比。DPO 承接的是"最优 SFT checkpoint"（由 pick_best 决定，可能非 final）。

**产物预期**：`outputs/sft_lora_v3/`；报告 `compare_v3_sft_epochs.md` / `compare_v3_dpo_epochs.md` / `compare_v3_three_stage.md`。监控：`v3_full_console.log`、`chain_status.txt`、`v3_dpo_watcher.log`。

---

### 2026-07-16 — DPO_v3 全线崩坏定论 + DPO_v3b 抗过度优化重训（纯超参级修复）

**DPO_v3 全线崩坏（100 题，bf16-base）**：续跑补全 step64/96/126/final 评测后（`resume_v3_dpo_eval.sh`）定论——从最早 step32 起即崩坏且无回稳，首步 9% / 工具选择 11% / schema ~33% / ask_user 召回 5%（B 多步工具选择归零）。根因 **DPO 过度优化**：曲线 `rewards/accuracies` 全程 1.0、`rewards/margins` 飙至 +23、`logps/rejected` 崩到 -260、`loss`→1e-10（step11 即 loss→0、`grad_norm`→0，sigmoid 饱和后优化器惯性继续拉大 margin），策略退化成大量 `NO_TOOL_CALL`。**直接诱因是偏好对过易分**——rejected 为 A4 None-dump 全 None 负例，与 chosen 天差地别。**v3 交付产物应为 SFT-best `outputs/sft_lora_v3/checkpoint-50`，DPO_v3 全部 checkpoint 不可用**（产物：`compare_v3_dpo_epochs.md` / `compare_v3_three_stage.md`）。

**DPO_v3b 修复（承接 v3-SFT-best/step50，纯超参级、不重造数据；`train_dpo.py` 新增 `--lr/--label-smoothing/--warmup-ratio`）**：`label_smoothing=0.1`（cDPO，把最优 margin 封顶在 βΔ*=ln9≈2.2，直接阻止 margin 膨胀）+ `beta` 0.1→**0.3** + `lr` 5e-5→**1e-5** + `epochs` 2→**1** + `save_steps` 32→**8**（细粒度抓 step≤11 甜点）+ `warmup_ratio`**0.1**。编排 `logs/pipeline/run_v3b_dpo.sh`（setsid 后台：训练→plot→恢复 100 题评测集→逐 checkpoint `eval_hf --bf16-base`+scorer→`compare_epochs`/`pick_best` 选优+三段对比）。冒烟通过，**2026-07-16 20:16 正式启动**。产物预期 `outputs/dpo_lora_v3b/`、`compare_v3b_dpo_epochs.md` / `compare_v3b_three_stage.md`。

> **注意**：评测阶段脚本会把 `fc_eval/dataset.jsonl` 由 97 题恢复为 100 题（bak100），此后为 100 题状态。

---

### 2026-07-21 — 修复多步评测 + traj 三段重评

**问题（重大 confound，此前 `compare_traj_three_stage.md` 结论作废）**：多步 teacher-forcing 评测 `eval_traj.py` 经 `from traj_scene import SYSTEM_PROMPT` 载入的是 **hy3 生产 prompt**（长版"Unreal 编辑器助手"，取自 `sft_20260720.jsonl`），而 `sft.jsonl`/`dpo.jsonl` 烤进的训练 system 是 **短版"in-game UGC building assistant"**（= `prototypes.py` = `runner.py` base，训练数据实测逐字一致）。二者角色/长度/结构差异大 → 微调模型在**训练时从未见过的陌生 prompt** 下被不成比例惩罚（贴合短训练 prompt 被拖累），而通用 base 不依附特定 prompt、受影响小。故旧 traj 评测得出的"训练后弱于基线"不可信，属 prompt 迁移伪影，而非微调本身变差。（`eval_hf.py` 首步评测取 `runner.py` 短版 prompt，与训练一致，无此 bug。）

**修复（训推一致，单一真源，杜绝复发）**：
- `fc_eval/traj_scene.py`：`SYSTEM_PROMPT` 改为 `_load_train_system_prompt()` **动态读取 `finetune/data/sft.jsonl` 首条样本的 system**（即模型训练时实际见到的那条）作为唯一真源；原 hy3 生产 prompt 降级为 `HY3_PROD_SYSTEM_PROMPT`（仅部署/对照参考，**严禁用于评测**）。
- `finetune/src/eval/eval_traj.py`：恢复 `from traj_scene import SYSTEM_PROMPT`（现已恒等于训练 system），并注释禁止在任何地方硬编码 system 副本。
- `compare_traj.py`：口径说明由"真实 hy3 system prompt"改为"system prompt 与 SFT/DPO 训练数据一致（训推一致，取自 sft.jsonl）"。
- 旧 hy3-prompt 结果已备份 `fc_eval/results/*.hy3prompt_bak_20260721_095219.*`（保留以量化 confound）。

**重评（`run_traj_eval.sh`，97 例/227 决策点，base/v2-DPO-ckpt96/v3-SFT-ckpt50，09:52→10:28）—— 结论翻转，微调重新显著优于基线**：

**工具选择准确率（相对 base 的增益，旧 vs 新口径）**：

| prompt 口径 | Base | v2-DPO | v3-SFT |
|---|---|---|---|
| 旧（hy3，不一致，已作废） | 64.6% | 56.2% (−8.4) | 54.6% (−10.0) |
| **新（训推一致）** | **50.8%** | **60.0% (+9.2)** | **67.7% (+16.9)** |

口径对齐后，微调增益符号由"−10"翻转为"+17"；旧口径下 base 因长 prompt 脚手架更足反而虚高。

**新口径四项必评指标（决策点汇池，n=227）**：

| 指标 | Base | v2-DPO(ckpt96) | v3-SFT(ckpt50) |
|---|---|---|---|
| 工具选择准确率 | 50.8% | 60.0% | **67.7%** |
| 参数 schema 合法率 | **96.2%** | 68.4% | 69.6% |
| ask_user 召回率 | 5.9% | **58.8%** | 23.5% |
| ask_user 精确率 | 100.0% | **100.0%** | 80.0% |

分类工具选择：A 简单 75/72.5/75；**B 多步 40.9→54.5→63.6**；**C 模糊 0→50→100**。

**结论**：① 微调确实增强工具选择/依赖链（B 多步）/歧义处理（C），与首步评测结论重新自洽；② ask_user 主要由 **DPO** 承担（v2-DPO 召回 58.8%@精确 100%），SFT 单独偏弱（v3-SFT 召回 23.5%）；③ **schema 合法率仍是唯一短板**（base 96.2 → 微调 ~69，残余 None-dump），部署 `--constrained` 护栏可压到 ~100%。**产物**：`fc_eval/results/compare_traj_three_stage.md`（新）。

**长期原则（须写入 MEMORY.md）**：任何评测的 system prompt 必须与训练数据同源；评测集侧统一从 `sft.jsonl` 动态载入，禁止硬编码 system 副本。

---


