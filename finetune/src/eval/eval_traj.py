"""eval_traj.py — 多步 teacher-forcing 逐步回放评测引擎。

对 fc_eval/traj_eval.jsonl 的每条 gold 轨迹，逐个 assistant 决策点：
  prefix = [system] + messages[:turn]（gold 前缀，含真实 observation）
  → 模型只生成该步 → 解析首个工具调用 → 与该步 gold 标注比对（由 scorer_traj.py 打分）。

teacher-forcing：每步都喂 gold 正确历史，隔离单步能力、消除误差累积干扰、对齐免费。
与 eval_hf.py 走同一 HF 推理路径（think-off、贪心、bf16-base 可选、constrained 护栏可选），
保证与首步评测/训练口径一致，base/SFT/DPO 可比。

用法:
  python eval_traj.py --slug qwen3.5-2b-hf-base-traj
  python eval_traj.py --slug qwen3.5-2b-hf-sft_v3-traj --adapter outputs/sft_lora_v3/checkpoint-50 --bf16-base
  python eval_traj.py --slug qwen3.5-2b-hf-dpo_v3b-traj --adapter outputs/dpo_lora_v3b/checkpoint-8 --bf16-base
"""
import argparse
import json
import os
import sys
import time
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # finetune/ 根
FC = os.path.join(ROOT, "..", "fc_eval")
RESULT_LOG = os.path.join(ROOT, "logs", "pipeline", "eval_traj_progress.txt")
os.makedirs(os.path.dirname(RESULT_LOG), exist_ok=True)

# 复用 eval_hf 的模型加载 / 解析 / 停机 / schema 构建
from eval_hf import build_model_tok, parse_tool_call, build_schemas, StopOnToolCallEnd
sys.path.insert(0, FC)  # 让 fc_eval 目录可被 import
# 训推一致：评测 system prompt 由 traj_scene 统一从训练数据 sft.jsonl 动态载入（唯一真源）。
# 切勿在此硬编码任何 system 副本；traj_scene.SYSTEM_PROMPT 恒等于模型训练时见到的 system。
from traj_scene import SYSTEM_PROMPT  # noqa


def load_tools():
    """自包含加载 20 工具表（不依赖已归档的 runner.py）。"""
    with open(os.path.join(FC, "tools_ugc.json"), encoding="utf-8") as f:
        return json.load(f)["tools"]


def _log(m):
    with open(RESULT_LOG, "a", encoding="utf-8") as f:
        f.write(str(m) + "\n")


def load_traj():
    with open(os.path.join(FC, "traj_eval.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fix_tool_args(messages):
    """Qwen3.5 chat_template 要求 tool_calls[].function.arguments 为 dict；
    数据中按 OpenAI 标准存为字符串化 JSON → 加载时 parse 回 dict。"""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = dict(tc)
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:
                        fn["arguments"] = {}
                tc["function"] = fn
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


@torch.no_grad()
def gen_at(model, tok, tools, prefix_msgs, max_new, schemas, constrained):
    """在 gold 前缀之后生成一步 assistant。"""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + fix_tool_args(prefix_msgs)
    prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    plen = inputs["input_ids"].shape[1]
    from transformers import StoppingCriteriaList
    stopper = StoppingCriteriaList([StopOnToolCallEnd(tok, plen)])
    gk = dict(max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
              pad_token_id=tok.pad_token_id, stopping_criteria=stopper)
    if constrained and schemas is not None:
        from eval_hf import make_param_name_constraint
        gk["prefix_allowed_tokens_fn"] = make_param_name_constraint(tok, schemas, plen)
    out = model.generate(**inputs, **gk)
    return tok.decode(out[0][plen:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new", dest="max_new", type=int, default=512)
    ap.add_argument("--bf16-base", dest="bf16_base", action="store_true")
    ap.add_argument("--constrained", action="store_true")
    a = ap.parse_args()

    open(RESULT_LOG, "w").close()
    adapter = os.path.join(ROOT, a.adapter) if a.adapter else None
    _log("STEP1 load model adapter=%s bf16_base=%s constrained=%s" % (adapter, a.bf16_base, a.constrained))
    model, tok = build_model_tok(adapter, bf16_base=a.bf16_base)
    _log("STEP1 OK: " + model.__class__.__name__)

    cases = load_traj()
    if a.limit:
        cases = cases[:a.limit]
    tools = load_tools()
    schemas = build_schemas(tools)

    out_dir = os.path.join(FC, "results", a.slug)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "raw_traj.jsonl")

    n_steps = sum(len(c["steps"]) for c in cases)
    _log("STEP2 eval n_cases=%d n_steps=%d -> %s" % (len(cases), n_steps, out_path))

    done = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for c in cases:
            for s in c["steps"]:
                turn = s["turn"]
                prefix = c["messages"][:turn]  # teacher-forcing：gold 前缀
                t0 = time.time()
                err = None
                try:
                    text = gen_at(model, tok, tools, prefix, a.max_new, schemas, a.constrained)
                    name, args = parse_tool_call(text, schemas, constrained=a.constrained)
                except Exception as e:
                    text, name, args = "", None, {}
                    err = "%s: %s" % (type(e).__name__, e)
                rec = {
                    "case_id": c["id"], "category": c["category"], "turn": turn,
                    "step_type": s["type"], "expected_tool": s["expected_tool"],
                    "acceptable_tools": s["acceptable_tools"], "forbidden_tools": s["forbidden_tools"],
                    "must_have_keys": s["must_have_keys"], "value_constraints": s["value_constraints"],
                    "id_passing": s.get("id_passing", False), "should_ask_user": s["should_ask_user"],
                    "called_tool": name, "arguments": args if isinstance(args, dict) else {},
                    "made_tool_call": bool(name), "raw_text": text,
                    "latency_s": round(time.time() - t0, 2), "error": err,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                done += 1
                _log("[%d/%d] %s t%d(%s) -> %s%s" % (
                    done, n_steps, c["id"], turn, s["type"], name or "NO_CALL", "  ERR" if err else ""))
    _log("DONE: " + out_path)
    print("DONE:", out_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        _log("FAIL: " + type(e).__name__ + ": " + str(e))
        _log(traceback.format_exc())
        raise
