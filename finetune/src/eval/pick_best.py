# -*- coding: utf-8 -*-
"""pick_best.py — 扫描 fc_eval/results 下匹配前缀的评测结果，按
(first_step_correct > tool_selection > ask_user_recall) 选出最优 checkpoint，
打印 "<SLUG>\t<绝对 adapter 路径>"。用于 v3 自动化链路挑选 SFT/DPO 最优点。

用法: python pick_best.py <slug_prefix> <outputs_subdir>
  例: python pick_best.py qwen3.5-2b-hf-sft_v3 sft_lora_v3
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # finetune/
RES = os.path.join(ROOT, "..", "fc_eval", "results")
MODE = "think_off"


def num(v):
    if isinstance(v, (list, tuple)):
        return v[0] if v and v[0] is not None else -1
    if isinstance(v, (int, float)):
        return v
    return -1


def load_score(slug):
    p = os.path.join(RES, slug, "metrics.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p, encoding="utf-8")).get(MODE)
    if not m:
        return None
    ov = m.get("overall", {})
    au = m.get("ask_user", {}) or {}
    return (num(ov.get("first_step_correct")),
            num(ov.get("tool_selection")),
            au.get("recall") if au.get("recall") is not None else -1)


def slug_to_adapter(slug, prefix, subdir):
    """final(slug==prefix) -> outputs/<subdir>; step<N> -> outputs/<subdir>/checkpoint-<N>"""
    if slug == prefix:
        return os.path.join(ROOT, "outputs", subdir)
    suf = slug[len(prefix):]  # 形如 "_step150"
    if suf.startswith("_step"):
        n = suf[len("_step"):]
        return os.path.join(ROOT, "outputs", subdir, "checkpoint-" + n)
    return None


def main():
    prefix = sys.argv[1]
    subdir = sys.argv[2]
    if not os.path.isdir(RES):
        return
    cands = []
    for name in os.listdir(RES):
        if not name.startswith(prefix):
            continue
        # 排除同前缀但属于其它 tag 的（如 prefix=..._v3 会误配 ..._v30？此处 tag 固定无歧义）
        sc = load_score(name)
        if sc is None:
            continue
        ad = slug_to_adapter(name, prefix, subdir)
        if ad and os.path.isdir(ad):
            cands.append((sc, name, ad))
    if not cands:
        return
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0]
    sys.stdout.write("{}\t{}\n".format(best[1], best[2]))


if __name__ == "__main__":
    main()
