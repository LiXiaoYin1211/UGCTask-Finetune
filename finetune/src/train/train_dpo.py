"""train_dpo.py — 在 SFT LoRA 基础上做 LoRA DPO（H20 96G / 禁 think）。

背景：在已经训练好的SFT LoRA适配器基础上，继续做LoRA版DPO（Direct Preference Optimization，直接偏好优化）训练
训练路线：先 SFT（监督微调）→ 再在 SFT 的成果上做 DPO。DPO 是一种用「偏好数据对」（chosen 好回答 / rejected 差回答）来对齐模型的方法，不需要单独训练奖励模型。


- bf16 全精度基座 + SFT 训得的 LoRA
  适配器作为起点；DPO 用 peft 时 ref_model=None（trl 自动用禁用 adapter 的同一模型作参考，省一份显存）。
- max_length=8704 / max_prompt_length=7808 覆盖全 prompt+完成，防截断破坏训推一致；beta=0.1。

用法:
  python train_dpo.py                 # 全量
  python train_dpo.py --smoke         # 冒烟:2 步

"""
import argparse
import os
import traceback


from data_utils import load_dpo          # 内部 import datasets(pyarrow)
import torch.distributed.fsdp as _fsdp    # 触发 torch 导入
if not hasattr(_fsdp, "FSDPModule"):
    class _FSDPModuleShim:  # 占位符：torch<2.6 无 FSDP2
        pass
    _fsdp.FSDPModule = _FSDPModuleShim
from trl import DPOConfig, DPOTrainer    # trl -> datasets -> pyarrow

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # finetune/ 根
MODEL = os.path.join(ROOT, "..", "model", "Qwen", "Qwen3___5-2B")
SFT_LORA = os.path.join(ROOT, "outputs", "sft_lora")
OUT = os.path.join(ROOT, "outputs", "dpo_lora")
RESULT = os.path.join(ROOT, "logs", "smoke", "smoke_dpo_result.txt")
os.makedirs(os.path.dirname(RESULT), exist_ok=True)


# 追加式日志函数
def _log(msg):
    with open(RESULT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


# 构建模型+tokenizer
def build_model_tok():
    # 加载未量化的bf16基座，全部放到GPU 0
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,device_map={"": 0}, trust_remote_code=True)
    model.enable_input_require_grads()
    # 开启梯度检查点（用重算换显存）
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # 关闭 cache 以支持 gradient checkpointing
    model.config.use_cache = False
    # 加载 tokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    # 若分词器没有pad_token,则设置为eos_token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    return model, tok



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")           # 如 "_v2"
    ap.add_argument("--sft", default=None)         # SFT adapter 路径(默认 SFT_LORA+tag)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="学习率(默认 5e-5)。抗过度优化重训可降到 1e-5 放慢退化。")
    ap.add_argument("--label-smoothing", dest="label_smoothing", type=float, default=0.0,
                    help="cDPO 标签平滑(默认 0.0)。>0 时把最优 reward margin 封顶在 "
                         "βΔ*=ln((1-ε)/ε)，直接抑制 margin 无限膨胀导致的策略退化。建议 0.1。")
    ap.add_argument("--warmup-ratio", dest="warmup_ratio", type=float, default=0.0,
                    help="warmup 比例(默认 0.0)。缓启动避免起步骤变。建议 0.1。")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-steps", dest="save_steps", type=int, default=32,
                    help="按步存 checkpoint(参考 SFT 的步粒度存档策略)。"
                         "DPO 1000对/batch16=63步/epoch,默认32步≈每半epoch存一次(2epoch共~4个档),"
                         "供训后逐checkpoint评测选优,替代纯epoch粒度的粗粒度早停。")
    ap.add_argument("--save-total-limit", dest="save_total_limit", type=int, default=6,
                    help="最多保留的 checkpoint 数量(默认6,2epoch×每epoch~2个档)。")
    a = ap.parse_args()
    out_dir = a.out or (OUT + a.tag)
    sft_dir = a.sft or (SFT_LORA + a.tag)

    if a.smoke and os.path.exists(RESULT):
        open(RESULT, "w", encoding="utf-8").close()
    _log("STEP1 build model+tok ... (tag={} epochs={} beta={} lr={} ls={} warmup={})".format(
        a.tag, a.epochs, a.beta, a.lr, a.label_smoothing, a.warmup_ratio))

    # 加载bf16基础模型、tokenizer
    model, tok = build_model_tok()
    _log("STEP1 OK: " + model.__class__.__name__)


    if not os.path.isdir(sft_dir):
        raise RuntimeError("未找到 SFT adapter: {}(需先完成 SFT 训练)".format(sft_dir))

    # 加载 SFT adapter并挂载到基座，让 adapter 可以继续训练
    model = PeftModel.from_pretrained(model, sft_dir, is_trainable=True)
    _log("STEP1b loaded SFT adapter (trainable) from " + sft_dir)

    # 加载DPO数据集
    ds = load_dpo(limit=8 if a.smoke else None)
    _log("STEP2 dataset loaded: n=" + str(len(ds)))

    kw = {}
    cfg_params = DPOConfig.__init__.__code__.co_varnames
    if "max_prompt_length" in cfg_params:
        kw["max_prompt_length"] = 7808

    cfg = DPOConfig(
        output_dir=out_dir, # 保存路径
        per_device_train_batch_size=1, # 1GPU
        gradient_accumulation_steps=4 if a.smoke else 16, # 等效batch=16
        learning_rate=a.lr, # 学习率(可调，抗过度优化重训降到 1e-5)
        num_train_epochs=1 if a.smoke else a.epochs, # 训练轮数
        max_steps=2 if a.smoke else -1, # 仅冒烟时指定步数，否则-1（不限，按照epoch跑）
        max_length=8704, # 避免截断破坏训推一致
        beta=a.beta, # DPO强度系数
        label_smoothing=a.label_smoothing, # cDPO：>0 封顶 reward margin，抗策略退化
        warmup_ratio=a.warmup_ratio, # 缓启动
        gradient_checkpointing=True, # 开启梯度检查点
        gradient_checkpointing_kwargs={"use_reentrant": False}, # 避免梯度检查点内存泄漏
        optim="paged_adamw_8bit", # 分页8-bit AdamW优化器
        bf16=True,
        logging_steps=1,
        save_strategy="no" if a.smoke else "steps", # 按步存档
        save_steps=a.save_steps, # 按步存档
        save_total_limit=a.save_total_limit, # 最多保留的 checkpoint 数量
        report_to=[],
        **kw,
    )

    # 构建 DPOTrainer
    trainer = DPOTrainer(
        model=model,
        ref_model=None,      
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
    )

    # 开启DPO训练
    _log("STEP3 trainer built, start train ...")
    trainer.train()
    _log("STEP4 train() returned OK")
    if not a.smoke:
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
        _log("STEP5 DPO LoRA saved -> " + out_dir)
        print("DPO LoRA saved ->", out_dir)
    else:
        _log("SMOKE OK: DPO 全链路通过")
        print("SMOKE OK: DPO 全链路（加载/数据/前向/反向/step）通过")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log("FAIL: " + type(e).__name__ + ": " + str(e))
        _log(traceback.format_exc())
        raise
