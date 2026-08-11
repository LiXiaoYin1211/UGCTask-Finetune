"""scorer_traj.py — 多步 teacher-forcing 评测打分器。

读取 fc_eval/results/<slug>/raw_traj.jsonl（eval_traj.py 产出），逐决策点打分并汇池，
输出 scored_traj.jsonl + metrics_traj.json。

必评 4 指标（决策点汇池）:
 1 工具选择准确率 tool_selection    分母=gold 期望调具体工具(非 ask_user)的决策点；分子=called ∈ acceptable_tools
 2 参数 schema 合法率 schema_valid   分母=模型发起真实工具调用的决策点；分子=args 通过该工具 JSON Schema
 3 ask_user 召回率 recall            分母=gold 该问(should_ask)的决策点；分子=模型调了 ask_user
 4 ask_user 精确率 precision         分母=模型调 ask_user 的决策点；分子=其中 gold 确为该问

可选:
 必填完整率 / 参数值正确率 / 发起调用率 made_tool_call / 工具幻觉率 / 越界禁用率 hit_forbidden /
 ID 跨步传递正确率 id_passing / 停止时机正确率 stop_timing(final 步不应发起调用) /
 逐步全对率(轨迹级 all_correct) / 按步序正确率曲线(误差累积) / 分类拆解。

用法: python scorer_traj.py --slug qwen3.5-2b-hf-sft_v3-traj
"""
import argparse
import json
import os

from jsonschema import Draft7Validator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FC = os.path.join(ROOT, "..", "fc_eval")


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_schemas():
    tools = json.load(open(os.path.join(FC, "tools_ugc.json"), encoding="utf-8"))["tools"]
    names, sch = set(), {}
    for t in tools:
        fn = t["function"]
        names.add(fn["name"])
        sch[fn["name"]] = fn.get("parameters", {})
    return names, sch


def score_step(r, names, schemas):
    """对单个决策点打分，返回各维度 bool/None。"""
    called = r.get("called_tool")
    args = r.get("arguments") or {}
    st = r["step_type"]
    o = {"case_id": r["case_id"], "category": r["category"], "turn": r["turn"], "step_type": st,
         "called_tool": called, "made_tool_call": bool(called)}

    # 幻觉 / 越界
    o["hallucinated"] = bool(called) and (called not in names)
    o["hit_forbidden"] = bool(called) and (called in r.get("forbidden_tools", []))

    # 1 工具选择（仅 gold 期望调具体工具的 tool_call 步）
    if st == "tool_call":
        o["tool_selection"] = (called in set(r["acceptable_tools"])) if called else False
    else:
        o["tool_selection"] = None

    # 2 schema 合法（仅模型发起真实调用）
    if called and called in schemas:
        try:
            Draft7Validator(schemas[called]).validate(args)
            o["schema_valid"] = True
        except Exception:
            o["schema_valid"] = False
    else:
        o["schema_valid"] = None

    # 必填完整 / 参数值正确（仅工具选对时）
    must = r.get("must_have_keys", [])
    vc = r.get("value_constraints", {})
    if o["tool_selection"]:
        o["required_complete"] = all(k in args for k in must) if must else True
        o["value_correct"] = all(str(args.get(k)) == str(v) for k, v in vc.items()) if vc else True
    else:
        o["required_complete"] = None
        o["value_correct"] = None

    # ID 跨步传递（仅 id_passing 步且工具选对时）
    if r.get("id_passing") and o["tool_selection"]:
        o["id_passing_correct"] = all(str(args.get(k)) == str(v) for k, v in vc.items()) if vc else None
    else:
        o["id_passing_correct"] = None

    # 3/4 ask_user
    o["should_ask"] = bool(r.get("should_ask_user"))
    o["asked_user"] = (called == "ask_user")

    # 发起调用率（gold 期望动作为工具/ask 的步）
    if st in ("tool_call", "ask_user"):
        o["made_call_expected"] = bool(called)
    else:
        o["made_call_expected"] = None

    # 停止时机（final 步：不应发起调用）
    o["stop_correct"] = (not o["made_tool_call"]) if st == "final" else None

    # 单步是否整体正确（复合，供轨迹级全对率）
    if st == "tool_call":
        sc = bool(o["tool_selection"]) and not o["hit_forbidden"] and not o["hallucinated"]
        if sc and o["schema_valid"] is False:
            sc = False
        if sc and o["required_complete"] is False:
            sc = False
        if sc and o["value_correct"] is False:
            sc = False
    elif st == "ask_user":
        sc = o["asked_user"]
    else:  # final
        sc = not o["made_tool_call"]
    o["step_correct"] = bool(sc)
    return o


def rate(vals):
    xs = [v for v in vals if v is not None]
    return (round(100.0 * sum(1 for v in xs if v) / len(xs), 1), len(xs)) if xs else (None, 0)


def block(rows):
    d = {"n_steps": len(rows)}
    d["tool_selection"] = rate([r["tool_selection"] for r in rows])
    d["schema_valid"] = rate([r["schema_valid"] for r in rows])
    d["required_complete"] = rate([r["required_complete"] for r in rows])
    d["value_correct"] = rate([r["value_correct"] for r in rows])
    d["made_call_expected"] = rate([r["made_call_expected"] for r in rows])
    d["hallucinated"] = rate([r["hallucinated"] for r in rows])
    d["hit_forbidden"] = rate([r["hit_forbidden"] for r in rows])
    d["id_passing_correct"] = rate([r["id_passing_correct"] for r in rows])
    d["stop_correct"] = rate([r["stop_correct"] for r in rows])
    return d


def aggregate(scored):
    agg = {"n_steps": len(scored)}
    agg["overall"] = block(scored)

    # ask_user 精确/召回（全决策点池）
    tp = sum(1 for r in scored if r["should_ask"] and r["asked_user"])
    fp = sum(1 for r in scored if (not r["should_ask"]) and r["asked_user"])
    fn = sum(1 for r in scored if r["should_ask"] and (not r["asked_user"]))
    prec = round(100.0 * tp / (tp + fp), 1) if (tp + fp) else None
    rec = round(100.0 * tp / (tp + fn), 1) if (tp + fn) else None
    agg["ask_user"] = {"precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}

    # 分类拆解
    agg["by_category"] = {}
    for c in ("A_simple", "B_multistep", "C_ambiguous"):
        rows = [r for r in scored if r["category"] == c]
        if rows:
            agg["by_category"][c] = block(rows)

    # 轨迹级全对率
    by_case = {}
    for r in scored:
        by_case.setdefault(r["case_id"], []).append(r["step_correct"])
    all_correct = sum(1 for steps in by_case.values() if all(steps))
    agg["trajectory"] = {"n_cases": len(by_case),
                         "all_correct_rate": round(100.0 * all_correct / len(by_case), 1) if by_case else None}

    # 按步序（决策点在轨迹内的序号）的工具选择正确率 → 误差累积曲线
    pos_rows = {}
    tmp = {}
    for r in scored:
        tmp.setdefault(r["case_id"], []).append(r)
    for cid, rs in tmp.items():
        rs.sort(key=lambda x: x["turn"])
        for i, r in enumerate(rs):
            if r["tool_selection"] is not None:
                pos_rows.setdefault(i + 1, []).append(r["tool_selection"])
    agg["tool_selection_by_position"] = {str(k): rate(v) for k, v in sorted(pos_rows.items())}
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    a = ap.parse_args()
    rd = os.path.join(FC, "results", a.slug)
    names, schemas = load_schemas()
    raw = load_jsonl(os.path.join(rd, "raw_traj.jsonl"))
    scored = [score_step(r, names, schemas) for r in raw]
    with open(os.path.join(rd, "scored_traj.jsonl"), "w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    metrics = aggregate(scored)
    json.dump(metrics, open(os.path.join(rd, "metrics_traj.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[%s] scored ->" % a.slug, rd)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
