"""compare_traj.py — 多步 teacher-forcing 评测三段对比（base / v2-best / v3-best）。

读取 fc_eval/results/<slug>-traj/metrics_traj.json，输出对比表 md + 控制台。
4 必评指标置顶，其余为可选。用法: python compare_traj.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "..", "fc_eval", "results")

STAGES = [
    ("base", "qwen3.5-2b-hf-base-traj", "Base(未训练)"),
    ("v2", "qwen3.5-2b-hf-dpo_v2_step96-traj", "v2-best(DPO ckpt96)"),
    ("v3", "qwen3.5-2b-hf-sft_v3_step50-traj", "v3-best(SFT ckpt50)"),
]


def load(slug):
    p = os.path.join(RES, slug, "metrics_traj.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def pct(cell):
    if not cell or cell[0] is None:
        return "—"
    return "{:.1f}%".format(cell[0])


def main():
    data = [(k, load(s), lbl) for k, s, lbl in STAGES]
    lines = ["# 多步 teacher-forcing 评测三段对比（新 97 例 traj_eval 集）", ""]
    lines.append("> 范式：teacher-forcing 逐步回放；think-off / 贪心 / bf16-base；system prompt 与 SFT/DPO 训练数据一致（训推一致，取自 sft.jsonl）。")
    lines.append("> 决策点汇池口径；轨迹全对率为轨迹级；ask_user 精确/召回为全决策点池。")
    lines.append("")

    labels = [lbl for _, _, lbl in data]
    header = "| 指标 | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join(["---"] * len(labels)) + "|"

    def row(name, getter):
        cells = []
        for _, m, _ in data:
            cells.append(getter(m) if m else "—")
        return "| {} | {} |".format(name, " | ".join(cells))

    lines += ["## 一、四项必评指标（决策点汇池）", "", header, sep]
    lines.append(row("工具选择准确率", lambda m: pct(m["overall"]["tool_selection"])))
    lines.append(row("参数 schema 合法率", lambda m: pct(m["overall"]["schema_valid"])))
    lines.append(row("ask_user 召回率", lambda m: "{:.1f}%".format(m["ask_user"]["recall"]) if m["ask_user"]["recall"] is not None else "—"))
    lines.append(row("ask_user 精确率", lambda m: "{:.1f}%".format(m["ask_user"]["precision"]) if m["ask_user"]["precision"] is not None else "—"))

    lines += ["", "## 二、可选指标", "", header, sep]
    lines.append(row("必填参数完整率", lambda m: pct(m["overall"]["required_complete"])))
    lines.append(row("参数值正确率", lambda m: pct(m["overall"]["value_correct"])))
    lines.append(row("发起调用率", lambda m: pct(m["overall"]["made_call_expected"])))
    lines.append(row("工具幻觉率", lambda m: pct(m["overall"]["hallucinated"])))
    lines.append(row("越界/禁用率", lambda m: pct(m["overall"]["hit_forbidden"])))
    lines.append(row("ID 跨步传递正确率", lambda m: pct(m["overall"]["id_passing_correct"])))
    lines.append(row("停止时机正确率", lambda m: pct(m["overall"]["stop_correct"])))
    lines.append(row("逐步全对率(轨迹级)", lambda m: "{:.1f}%".format(m["trajectory"]["all_correct_rate"]) if m["trajectory"]["all_correct_rate"] is not None else "—"))

    # 分类拆解（工具选择）
    lines += ["", "## 三、分类工具选择准确率", "", header, sep]
    for cat, cn in [("A_simple", "A 简单单步"), ("B_multistep", "B 多步"), ("C_ambiguous", "C 模糊")]:
        lines.append(row(cn, lambda m, c=cat: pct(m["by_category"][c]["tool_selection"]) if c in m["by_category"] else "—"))

    # 误差累积（按步序工具选择）
    lines += ["", "## 四、按步序工具选择准确率（误差累积观察）", "", header, sep]
    positions = set()
    for _, m, _ in data:
        if m:
            positions.update(m.get("tool_selection_by_position", {}).keys())
    for p in sorted(positions, key=lambda x: int(x)):
        lines.append(row("第 {} 决策点".format(p),
                         lambda m, pp=p: pct(m["tool_selection_by_position"].get(pp)) if m.get("tool_selection_by_position") else "—"))

    out = os.path.join(RES, "compare_traj_three_stage.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n-> 写入", out)


if __name__ == "__main__":
    main()
