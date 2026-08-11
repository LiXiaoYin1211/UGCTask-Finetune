"""train_sft.py

整体定位：
Qwen3.5-2B bf16 全精度基座 + LoRA的 SFT 训练脚本
- 基于 transformers + peft + trl直写
- 核心是通过 trl 的 SFTTrainer 实现"只对 assistant 轮计算 loss"的多轮工具调用监督训练

参数配置：
- Qwen3.5-2B bf16 全精度基座 + LoRA（默认 r=8/alpha=16）/ dropout=0.05 / all-linear；max_length=10240。
- batch=8 + grad_accum=2（等效 batch 16）；gradient_checkpointing 开；paged_adamw_8bit；lr 可调(默认 1e-4)。
- --no-eval 下 save_strategy=steps（默认每 25 步存档），配合离线 fc_eval 逐 checkpoint 选优（崩坏前选优）。
- assistant_only_loss=True：只对 assistant 轮算 loss（多步轨迹显式建模），依赖
  chat_template_train.jinja 的 {% generation %} 标记（见 build_model_tok）。
- max_length 必须覆盖完整序列：本数据 system+20 工具 schema 前缀就约 7600 token，轨迹最长 9336；

用法:
  python train_sft.py                  # 全量（默认启用 10% 验证集 + eval_loss 早停）
  python train_sft.py --no-eval        # 关闭验证集/早停，用满 1000 条数据（编排脚本采用此模式）
  python train_sft.py --smoke          # 冒烟:2 步,少量样本,验证全链路


问题记录：
一、为什么选择：固定epoch+按步存档+离线逐checkpoint选优，而非：划分验证集+eval_loss早停
1.优化目标与评价目标不一致
    eval_loss 本质是对 assistant token 的交叉熵损失。而我们真正关心的业务指标是 fc_eval 测出的工具选择准确率、参数 schema 合法率、ask_user 召回率、首步整体正确率。
    这两者只是弱相关，不是等价关系。原因是：
    assistant_only_loss 只屏蔽了 system/user/tool 角色，但 assistant 输出内部仍混有两类 token：
        占绝大多数、天然易预测的结构 token（JSON 括号/引号/字段名/公共前缀）
        极少数决定成败的决策 token（选哪个工具、参数填什么值）。
    eval_loss 是全体 assistant token 交叉熵的平均，必然被结构 token 主导和稀释——loss 明显下降往往只反映"格式更熟练"，而非"决策更正确"。
2.训练曲线非单调，按照epoch粒度会漏掉最优点
3.数据集规模有限，不愿意为验证集牺牲训练数据


二、解释一下什么是QLoRA，以及为什么当前未选择QLoRA
1.QLoRA原理：
QLoRA 特指：Quantized base + LoRA。
以4-bit量化QLoRA微调为例，其步骤如下：
    步骤1：加载基座，就地量化为4-bit（基座权重W精度为4-bit，参数量巨大，参数冻结永不更新）
    步骤2：挂上LoRA adapter（LoRA的A、B矩阵精度为bf16，参数量极少，参数在训练时更新）
    步骤3：前向传播时，先将4-bit基座权重W临时反量化转为bf16，与LoRA adapter的B·A矩阵相加，得到bf16的权重W'，再与输入X相乘，得到输出Y
    步骤4：反向传播时，只更新LoRA adapter的A、B矩阵，不更新4-bit基座权重W
2.QLoRA优劣：
    优势：参数量极少，训练速度快，内存占用低，训练成本低
    劣势：训练精度可能稍逊于全精度LoRA
3.不选择QLoRA的原因：
QLoRA 是常用的"显存受限时的妥协方案"。但在当前场景中不适用：小模型+长序列下，速度降低、精度稍逊、显存占用高
速度：
    bf16基座比4-bit量化快3.4%（89s/step vs 92s/step），因为量化时需要临时反量化
    1 step指一次完成的参数更新：前向传播计算loss、反向传播算梯度、优化器基于梯度更新参数。
    step = 样本数/batch。当前方案batch=16，即累计16条样本后，才进行一次参数更新
显存：
    静态权重显存：QLoRA可节省约3GB（2B参数时，bf16 = 2e9 × 2B ≈ 4GB；4bit ≈ 2e9 × 0.5B ≈ 1GB）
    激活显存：无论基座是否量化，激活值都是bf16，对于当前长序列情况下，实测约44GB
    （激活显存 = 层数 × O(b·s·h)（GC 后的常驻）+ O(b·heads·s²)（注意力，靠 flash/SDPA 压）+ O(b·s·vocab)（logits，靠 chunked-CE 压）；序列长度 s 是最敏感的杠杆（线性项 ∝s，注意力项 ∝s²））
精度：4-bit模型和bf16模型的基线差距很大，训练出来的adapter也会存在差异。


三、SFT训练的本质是什么？
SFT用于让模型学会数据集中展示的多轮工具调用轨迹，包括：选哪个工具、参数怎么填、什么时候该反问，以及输出的JSON Schema格式。
SFT的本质是 next-token prediction（下一个 token 预测）的条件语言建模：
    1.把整条对话按照 chat_template 渲染成一串 token 序列
    2.模型对每个位置预测“下一个 token 的概率分布”
    3.在 chat_template_train.jinja 中 {% generation %} 标记划出的 assistant 区，拿模型预测分布与真实的下一个token做交叉熵损失
    4.反向传播，用梯度更新LoRA adapter矩阵参数，让模型在给定上文（system工具定义+user提问）的条件下，提高生成正确工具调用token的概率
在SFT训练让模型见过足够多结构相似的样本后，模型就能对没见过的新问题泛化出同样的调用格式与决策模式。
补充知识：
1.语言建模
    语言建模指学习一个概率分布，预测序列里下一个token。即给定前面所有token，预测下一个。预训练过程就是此类无条件语言建模，学习通用语言规律。
2.条件语言建模
    条件语言建模指给定条件，预测序列里下一个token。即给定前面所有token和条件，预测下一个。SFT训练就是此类条件语言建模，学习特定任务的条件语言规律。


四、DPO训练的本质是什么？
1.DPO训练
    DPO解决的是偏好对齐问题，需要样本中给定偏好对：chosen和rejected。
    DPO同时对比策略模型和参考模型的表现，让策略模型相对参考模型，给chosen的概率提升幅度>给rejected的概率提升幅度，即拉大chosen和rejected之间的对数概率差距。
    DPO的结果是：模型对“好回答”的相对偏好增强，对“差回答”的相对偏好减弱。
        策略模型：基座模型+可训练的LoRA adapter
        参考模型：基座模型
    相比于传统的RLHF，DPO的优势是不需要单独训练奖励模型，不需要强化学习区采样，直接用一个分类式的对比损失，将偏好对齐变成一个监督分类问题
2.DPO学习与理解
    1.DPO的完整流程：
        1.偏好数据准备：每条数据包含一个Prompt、一个好回答、一个坏回答。
        2.冻结参考模型
        3.对每条数据计算DPO loss
        4.反向传播更新策略模型参数
    2.DPO数据集构建流程
        在同一Prompt配对下，chosen来自SFT训练错误集合的teacher修正、部分on-policy负例的teacher修正。负例就是SFT训练错误集合、部分on-policy负例。
    3.beta参数含义及配置
        beta是DPO的温度系数，控制策略模型参数允许偏离参考模型的程度。beta越大，KL约束越强，策略模型参数更新越小，越接近参考模型。beta越小，KL约束越弱，策略模型参数更新越大，越偏离参考模型。
        本项目中默认beta=0.1。但是存在过度优化问题，抗过度优化重训时上调到0.3
    4. DPO常出现的：把 chosen 和 rejected 都学得更不像，绝对似然共同下降 → 生成退化、输出漂移到分布外（空回答、复读、拒答等）问题是否有遇到？
        回答：没有遇到。但是遇到了相反的失败模式，根源是偏好对高度可分，低token重叠。通过提高beta可以缓解。



五、LoRA基础
1.LoRA的底层原理
    LoRA微调指冻结原始权重W，训练更新两个低秩分解后的矩阵B、A，最终得到更新权重矩阵：W' = W + alpha/r*BA
    当前方案中alpha=16、r=8
2.LoRA挂载的层
    SFT训练：
        配了：所有线性层，包括注意力模型的q、k、v、o，MLP/FFN的gate、up、down
        没配：embedding层、layernorm层、lm_head层
    DPO训练：与SFT训练相同
3.为什么认为r=8、alpha=16是合适的？以及这么少的参数，能够学会工具调用轨迹？
    测试过r=16、r=32，发现效果并不好，记忆容量过大，模型学会了死记硬背，抑制了模型的表达能力。r=8能够收窄特征空间，模型仅能够学习工具调用策略，而没有余量记忆表层句法
    1.LoRA r=8之所以够用，本质上该任务本质上不需要往模型里灌入新知识，而是将模型已有能力在特定领域上重新对齐：
        1.绑定特定工具调用习惯
        2.行为偏好对齐
    2.LoRA有效性的理论根基：适配一个下游任务只需要极少参数。
    3.工具描述、参数Schema都在Prompt中，模型只需要学习用法，而不是背工具。
    4.SFT和DPO各司其职，分工明确。SFT学习正确的工具调用格式、回复风格；DPO对齐偏好方向。


六、为什么v2版本SFT微调后，参数Schema合法率大幅下降？
参数Schema合法率指的是工具所填参数是否能通过工具的JSONSchema校验。
1.SFT训练目标的结构副作用：base模型高合法率是虚高，模型调用工具不积极，微调推高了工具调用积极性，但是工具调用格式不正确，导致参数Schema合法率大幅下降
2.基座存在参数Schema先验，对于非必填参数，模型会“根据记忆表层填入None”
缓解方式：调整数据集，SFT中增加精确遵守Schema的正例，DPO中增加负例惩罚。


七、SFT样本的完整结构是什么样子？Loss是如何计算的？
1.SFT每条样本是一个OpenAI风格的message数组，记录一次完整的交互链路。
2.SFT数据集是单步、多步样本混合的数据集，多步样本为主。
3.SFT样本的内容包括：系统提示词、userquery、assistant、tool、...、assistant最终结果。
4.Loss计算方式：
配置训练模板划定loss区为messages中的assistant消息。因此轨迹中所有assistant的token均计算loss；system、user、tool定义等不计入loss。
注意：tool observation内容是被mask掉的，observation内容只作为条件上文喂给模型，模型学习的是基于结果该发起什么调用。
5.理想的SFT、DPO样本样貌：
    SFT：完整准确的长轨迹多轮工具调用，loss覆盖整条轨迹的所有assistant轮
    DPO：共享一个真实的、可长可短的前缀，在某一个决策点分叉出两个单步动作。（turn-level = 通过"长共享前缀 𝑥 + 单步 completion 𝑦"的切分，把 DPO 的梯度精确锁定在一个决策点的动作 token 上）
6.turn level 和 trajectory level对比
本任务（工具调用 agent）应优先采用 turn-level，而非 trajectory-level。二者区别如下：
    共享前缀 x：
        turn-level：长——含到分叉点之前的所有正确历史（system+user+前几步正确的 assistant/tool 轮）。
        trajectory-level：短——只有 system+user。
    chosen/rejected（y_w/y_l）：
        turn-level：各只有 1 步 assistant 动作。
        trajectory-level：各是一整条多步轨迹。
    梯度落点：
        turn-level：锁定在当前这一步的动作 token 上。
        trajectory-level：平摊到所有步的所有 token，被稀释。
    credit assignment（信用分配）：
        turn-level：干净、精准定位到具体哪一步对/错。
        trajectory-level：糊——对的步和错的步 logprob 相互中和，错步信号被淹没。
    共享 x 假设是否成立：
        turn-level：严格成立（分叉后立即收尾，不再产生新 observation）。
        trajectory-level：破裂——一旦分叉，后续 observation 就不同，y_l 里混入非策略生成的环境 token。
    覆盖能力：
        turn-level：可对齐轨迹任意位置的单步偏好。
        trajectory-level：只能给"整条好/坏"的粗粒度信号，无法定位到步。
    适用场景：
        turn-level：错误是局部、可定位的（工具选择/参数合法性/该问没问）——正是本任务。
        trajectory-level：只有整条质量可判、无法定位到步时（如整体风格/长文偏好）。
结论：本任务的错误都是局部化的（选错工具、参数越界、该问没问），偏好信号必须精确定位到具体那一步，故 turn-level 更优；trajectory-level 会稀释信号且违反"同一 x"前提。
配套前提：turn-level 的分叉点必须分布在轨迹的所有位置（含中后段），否则会退化成"分叉全挤在第 1 步"，只对齐了开局决策。




八、深度强化学习方案对比
1. DPO和GRPO的对比
    DRPO、PPO算法相比DPO的最大优势：在线学习、持续自我进化。
    DRPO、需要训练奖励模型，资源消耗较DPO更大。
2. GRPO与思维链
    GRPO 用可验证奖励做在线探索，能"激发（elicit）"基座预训练中已潜藏、但对提高奖励有用的能力——CoT 恰好是这样一种工具性最优策略。
    一定程度上，SFT会将人工标注的推理风格/格式强加给模型，限制了RL的探索空间。
    DeepSeek-R1-Zero实验中，跳过SFT直接GRPO，就自发学会了思维链。SFT叫模型怎么说话，RL教模型怎么思考。thinking模式是RL训练中，模型自己发现“先想再答”能拿高分而涌现出来的行为，并非从人类写好的思维链数据中抄来的。


九、技术栈选取与分析
transformers + peft + trl三者是分层协作关系：transformers 提供模型底座，peft 负责参数高效微调（LoRA），trl 封装训练循环与损失。
1.transformers —— 模型 / 分词 / 对话模板 / 推理底座
    最底层，提供模型侧能力：模型加载、分词器、对话模板等。
2.peft —— 参数高效微调
    中间层，提供参数高效微调能力：LoRA、QLoRA、IA3、Prefix Tuning、Prompt Tuning等。
3.trl —— 训练循环 / 损失
    最上层，提供训练循环与损失计算能力：SFTTrainer、DPOTrainer、PPOTrainer等。


十、评测指标分析
评测指标用于量化微调对工具调用能力的影响：对每个gold轨迹的每个assistant决策点评测，每步均用正确前缀，隔离单步能力、消除无法累计干扰。
    工具选择准确率：分母 = gold 期望调具体工具的步；分子 = called ∈ acceptable_tools
    参数Schema合法率：分母 = 模型真实发起调用的步；分子 = args 通过该工具 JSON Schema（Draft7Validator）
    ask_user召回率：分母 = gold 该问的步（should_ask）；分子 = 模型确实调了 ask_user
    ask_user精确率：分母 = 模型调 ask_user 的步；分子 = 其中 gold 确为该问。





"""
import argparse
import os
import sys
import traceback

from data_utils import load_sft  
from trl import SFTConfig, SFTTrainer 
from transformers import EarlyStoppingCallback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # finetune/ 根
MODEL = os.path.join(ROOT, "..", "model", "Qwen", "Qwen3___5-2B")
# 训练用 chat 模板：在原模板基础上注入 {% generation %} 标记，使 trl 的 assistant_only_loss 能识别 assistant 生成区
# 对于多轮多步轨迹问题，推荐采用修改模板，采用generation标记方式计算 assistant_loss
CHAT_TEMPLATE_TRAIN = os.path.join(HERE, "chat_template_train.jinja")
OUT = os.path.join(ROOT, "outputs", "sft_lora")
RESULT = os.path.join(ROOT, "logs", "smoke", "smoke_sft_result.txt")
os.makedirs(os.path.dirname(RESULT), exist_ok=True)


# 追加式日志函数
def _log(msg):
    with open(RESULT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


# 加载模型与tokenizer
def build_model_tok():

    # 以bf16精度加载模型到GPU 0
    # 用AutoModelForCausalLM会自动剥离vision model，只加载语言模型部分
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,device_map={"": 0}, trust_remote_code=True)
    
    # 冻结 bf16 基座 + LoRA + gradient_checkpointing 组合：需 enable_input_require_grads，保证能让梯度能从 checkpoint 段回传到 LoRA adapter
    model.enable_input_require_grads()
    # 开启梯度检查点（用计算换显存：前向不保留所有中间激活，反向时重新计算）
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # 关闭 KV cache（KV cache只在自回归生成/推理时有用，训练时开启浪费显存，且与gradient checkpointing 冲突）
    model.config.use_cache = False

    # 加载tokenizer，如果tokenizer没有pad_token，设置为eos_token
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 覆盖为带 {% generation %} 标记的训练模板（assistant_only_loss 依赖它标记掩码区）。
    with open(CHAT_TEMPLATE_TRAIN, encoding="utf-8") as f:
        tok.chat_template = f.read()
    return model, tok


def main():

    # 参数定义
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="学习率。修复 None-dump：原 2e-4 记忆化过强(loss 早塌到 ~1e-4)，"
                         "降到 1e-4(可试 5e-5)抑制记忆化、延缓自由生成崩坏。")
    ap.add_argument("--lora-r", dest="lora_r", type=int, default=8,
                    help="LoRA 秩。16->8 减小容量，抑制对表层 XML 句法的记忆化(治 None-dump)。")
    ap.add_argument("--lora-alpha", dest="lora_alpha", type=int, default=16)
    ap.add_argument("--save-steps", dest="save_steps", type=int, default=25,
                    help="--no-eval 下按步存 checkpoint(替代 epoch 粒度)，配合离线 fc_eval "
                         "在崩坏前选优(见 src/train/run_sft_stepselect.sh)。")
    ap.add_argument("--save-total-limit", dest="save_total_limit", type=int, default=8)
    ap.add_argument("--no-eval", dest="no_eval", action="store_true",
                    help="关闭验证集/早停，用满 1000 条训练（编排脚本采用此模式）。"
                         "默认(不加此参)会划 10%% 验证集 + eval_loss 早停(patience=1)。"
                         "注：本任务真实目标由 fc_eval 衡量(工具选择/ask_user 等)，eval_loss 仅弱相关，"
                         "过拟合更宜用『逐轮 checkpoint + fc_eval 选优』防线，而非 eval_loss 早停。")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", default=None,
                    help="从指定 checkpoint 目录续训(HF resume_from_checkpoint)，"
                         "恢复权重/优化器/调度器/RNG/global_step；配合更大的 --epochs 可在已训基础上继续。"
                         "注：transformers>=5.13 要求 torch>=2.6 才能 load 优化器状态；torch<2.6 请改用 --init-adapter。")
    ap.add_argument("--init-adapter", dest="init_adapter", default=None,
                    help="以已有 LoRA adapter 作为【可训练初始权重】继续训练(fresh 优化器/调度器)。"
                         "用于 torch<2.6 无法 resume 优化器状态时，从既有 adapter 权重继续训。")
    a = ap.parse_args()
    out_dir = a.out or (OUT + a.tag)

    # 冒烟时清空日志文件
    if a.smoke and os.path.exists(RESULT):
        open(RESULT, "w", encoding="utf-8").close()
    
    # 加载模型和tokenizer
    _log("STEP1 build model+tok ... (tag={} epochs={} init_adapter={})".format(a.tag, a.epochs, a.init_adapter))
    model, tok = build_model_tok()
    _log("STEP1 OK: " + model.__class__.__name__)

    if a.init_adapter:
        # 从已有 adapter 权重继续训
        from peft import PeftModel
        adapter_path = a.init_adapter if os.path.isabs(a.init_adapter) else os.path.join(ROOT, a.init_adapter)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        lora = None 
        _log("STEP1b loaded init adapter (trainable) from " + adapter_path)
    else:
        # 新建 LoRA 配置
        lora = LoraConfig(
            r=a.lora_r,
            lora_alpha=a.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )

    # 加载数据集
    full = load_sft(limit=16 if a.smoke else None)
    # 过拟合防线改由『逐轮 checkpoint + fc_eval 选优』承担
    if a.smoke or a.no_eval:
        # 冒烟或 --no-eval 时，不划定验证集
        train_ds, eval_ds = full, None
    else:
        # 划 10% 验证集用于 eval_loss 早停
        sp = full.train_test_split(test_size=0.1, seed=42)
        train_ds, eval_ds = sp["train"], sp["test"]
    _log("STEP2 dataset: train={} eval={}".format(
        len(train_ds), len(eval_ds) if eval_ds is not None else 0))

    
    # 评估策略：冒烟或 --no-eval 时，不进行评估
    do_eval = (not a.smoke) and eval_ds is not None
    # 训练配置SFTConfig：正式训练时
    cfg = SFTConfig(
        output_dir=out_dir,
        per_device_train_batch_size=1 if a.smoke else 8, # 单卡每步样本数
        gradient_accumulation_steps=4 if a.smoke else 2, # 梯度累积步数，等效 batch 16
        learning_rate=a.lr, # 学习率
        num_train_epochs=1 if a.smoke else a.epochs, # 训练轮数
        max_steps=2 if a.smoke else -1, # max_steps=-1 表示训练所有轮数
        max_length=10240, # 覆盖最长完整轨迹（9k+token），避免截断破坏assistant label
        packing=False, # 不做样本拼接打包
        gradient_checkpointing=True, # 开启梯度检查点
        gradient_checkpointing_kwargs={"use_reentrant": False}, # 梯度检查点参数
        optim="paged_adamw_8bit",  # 优化器：用 8bit 分页 AdamW 优化器，降低优化器状态显存占用，防止显存峰值 OOM
        bf16=True, # 用 bf16 精度训练
        logging_steps=1, # 每步打印日志
        eval_strategy="epoch" if do_eval else "no", # 评估策略：如果do_eval为True，则每轮评估一次，否则不评估
        save_strategy=("epoch" if do_eval else ("no" if a.smoke else "steps")), # 当前策略：do_eval=false，按照steps存档，配合save_steps参数每25步存一次
        save_steps=a.save_steps, # 按步存档的步数间隔
        load_best_model_at_end=do_eval, # 是否在训练结束后加载最佳模型，尽在do_eval为True时有效
        metric_for_best_model="eval_loss", # 评估时选择最佳模型的指标
        greater_is_better=False, # 评估时选择最佳模型的指标是否越大越好，这里设置为False，表示越小越好
        save_total_limit=a.save_total_limit, # 限制存档总数
        report_to=[], # 不上报
        assistant_only_loss=True, # trl核心开关，只对assistant角色的token计算loss，忽略system/user/tool消息以及assistant的非生成部分。
        dataset_kwargs={"skip_prepare_dataset": False}, # 不跳过，显式让trl走标准的数据集预处理流程（tokenize+apply_chat_template+生成 assistant_masks 等）
    )


    callbacks = [EarlyStoppingCallback(early_stopping_patience=1)] if do_eval else []

    # 创建 SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        peft_config=lora,
        callbacks=callbacks,
    )

    # 开始训练
    _log("STEP3 trainer built, start train ... (resume={})".format(a.resume))
    trainer.train(resume_from_checkpoint=a.resume)


    _log("STEP4 train() returned OK")
    if not a.smoke:
        # 保存模型和tokenizer
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
        _log("STEP5 SFT LoRA saved -> " + out_dir)
        print("SFT LoRA saved ->", out_dir)
    else:
        _log("SMOKE OK: SFT 全链路通过")
        print("SMOKE OK: SFT 全链路（加载/数据/前向/反向/step）通过")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log("FAIL: " + type(e).__name__ + ": " + str(e))
        _log(traceback.format_exc())
        raise
