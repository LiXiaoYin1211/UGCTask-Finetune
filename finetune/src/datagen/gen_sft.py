"""gen_sft.py — 按配比生成 SFT 正例,输出 data/sft.jsonl。

配比(规格,2026-07-22 v4 修复对齐):
  A 65% / B 25% / 通用 10%;
  A 内 简单单步35% / 多步(2-3)50% / 复杂(4步/子agent)15%;
  B 内 该问:不该问 = 1:1。
每条轨迹由 prototypes 原型实例化 + 新场景采样,query 经近义扩展保证多样性。
禁 think:不写 reasoning_content。与 fc_eval 去重交给 validate.py。

2026-07-22 v4 关键修复(方案A):
  ① 旧 build() 只按"简单35/复杂65"两分类抛硬币,导致实际分布严重跑偏——
     A 85% / B 12% / generic 3%、A内 complex 587条(占全库57%)、单步严重不足,
     直接造成 A简单单步评测从 70% 崩到 47.5%。现改为按 类别×难度 精确预算配比。
  ② 单步 A简单 独立成干净桶(不再混入 ask_user/闲聊/多步),对症 A简单退化。
  ③ 扩充 query 多样性池,降低表层句式记忆化。
  ④ 新增 --merge-real:合并真实轨迹种子(system 已统一为短版训练 prompt,训推一致)。

用法: python gen_sft.py --n 1000 [--seed 0] [--merge-real data/real_seed.jsonl]
"""
import argparse
import json
import os
import random
import re

import scene_db
import prototypes as P
import toolset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # finetune/ 根
# 2026-07-22:评测集已从 fc_eval/dataset.jsonl(旧首步集,已删除)迁移到 traj_eval.jsonl(多步集)。
# 去重基准同步更新为 traj_eval.jsonl,与 validate.py 一致,杜绝数据泄漏。
EVAL_PATH = os.path.join(ROOT, "..", "fc_eval", "traj_eval.jsonl")


def _norm(s):
    return re.sub(r"\s+", "", (s or "").lower())


def _eval_queries():
    qs = set()
    if os.path.exists(EVAL_PATH):
        for line in open(EVAL_PATH, encoding="utf-8"):
            line = line.strip()
            if line:
                qs.add(_norm(json.loads(line)["query"]))
    return qs


EVAL_Q = _eval_queries()


def _safe(q):
    """与评测集去重:命中则返回 None。"""
    return None if _norm(q) in EVAL_Q else q

# A-简单:单步查询类 query 模板(query, tool, args_fn, result_fn)
# 严格单步:一句话 -> 单一工具 -> 文本收尾。绝不调多余工具(不查场景/不查上下文)。
SIMPLE_SPECS = [
    ("这屋里现在有多少东西", "ugc_get_scene_summary", lambda s: {}, lambda s: s.scene_summary()),
    ("查一下这个实体有哪些可涂装的表面", "ugc_query_paint_surfaces",
     lambda s: {"unique_id": s.entities[0]["unique_id"]},
     lambda s: s.paint_surfaces(s.entities[0]["unique_id"])),
    ("我现在站在哪", "ugc_get_player_context", lambda s: {}, lambda s: s.player_context()),
    ("当前引擎版本和项目名", "unreal_info", lambda s: {}, lambda s: {"engine_version": "5.3", "project_name": "UGCDemo", "is_editor": False}),
    ("列一下能用的 skill", "list_skills", lambda s: {}, lambda s: {"skills": [{"name": "example-skill", "description": "示例 Skill"}], "count": 1}),
    ("有哪些贴图笔刷", "ugc_query_paint_brushes", lambda s: {}, lambda s: s.paint_brushes()),
    ("看看眼前这个场景什么风格", "ugc_analyze_scene_capture", lambda s: {"prompt": "这个场景什么装修风格"}, lambda s: {"status": "captured", "message": "Captured scene image."}),
    ("给我看下场景摘要", "ugc_get_scene_summary", lambda s: {}, lambda s: s.scene_summary()),
    ("获取一下玩家上下文", "ugc_get_player_context", lambda s: {}, lambda s: s.player_context()),
]
SIMPLE_PARAPHRASE = {
    "这屋里现在有多少东西": ["屋里现在有多少件东西啊", "统计下场景里有多少物件", "这房间总共多少东西",
                     "场景里一共放了多少个物体", "帮我数数屋里的东西", "现在这屋子里堆了多少物件"],
    "查一下这个实体有哪些可涂装的表面": ["这个实体能涂装的表面有哪些", "看下这个实体的涂装表面情况",
                          "这物件哪些面可以上色", "查下这个东西可涂的面"],
    "我现在站在哪": ["我现在在什么位置", "我站哪儿呢", "报下我的坐标和朝向",
               "我人在哪个位置、面朝哪边", "给我当前的站位信息", "我现在朝哪个方向"],
    "当前引擎版本和项目名": ["现在是什么引擎版本", "项目叫什么名字", "查下平台和项目信息",
                   "当前跑的是哪个 UE 版本", "报一下运行环境信息"],
    "列一下能用的 skill": ["有哪些技能可用", "看下 skill 列表", "现在能用什么 skill",
                    "把可加载的技能列出来", "有什么 skill 可以用吗"],
    "有哪些贴图笔刷": ["有什么纹理笔刷能用", "查下可用的贴图刷子", "列下贴图笔刷",
               "都有哪些材质笔刷", "把贴图画笔清单给我"],
    "看看眼前这个场景什么风格": ["眼前这块什么装修风格", "看下当前画面的风格", "帮我分析下这个场景风格",
                     "截个图看看现在的布置风格", "分析下我正看着的这个场景"],
    "给我看下场景摘要": ["查看场景摘要", "输出当前场景摘要", "场景摘要给我看看",
               "概览一下现在的场景", "给我一份场景概况"],
    "获取一下玩家上下文": ["取一下玩家上下文", "查下玩家上下文信息", "player context 给我",
                  "拿一下玩家当前上下文"],
}

# B-该问:模糊请求 -> ask_user(措辞与评测集刻意区分,避免泄漏)
SHOULD_ASK_SPECS = [
    ("帮我装饰得漂亮些", "你想美化哪个区域？", ["客厅", "卧室", "整个家"]),
    ("整点有意思的布置", "你想要什么类型的内容呢？", ["摆点装饰", "搭个建筑", "其他"]),
    ("照着上回那样来一份", "你指的是上次的哪一项操作或物品？", ["最近放置的", "某个具体物品"]),
    ("给我换种装修感觉", "你想换成什么风格，针对哪个区域？", ["客厅", "整个家"]),
    ("帮我收拾布置一番", "你想布置哪个房间、什么用途？", ["客厅", "餐厅", "卧室"]),
    ("营造点氛围出来", "你希望在哪个区域营造什么氛围？", ["温馨客厅", "浪漫卧室"]),
    ("把它调整调整", "你想调整哪个物体、怎么调整？", ["位置", "大小", "颜色"]),
    ("弄个好看的效果", "你想在哪个区域、做成什么效果？", ["客厅换色", "卧室布置", "其他"]),
    ("帮我改改这里", "你想改哪一处、怎么改？", ["挪位置", "换颜色", "换物件"]),
    ("搞点东西上去", "你想在哪个物体上放什么？", ["桌上放摆件", "墙上挂画", "其他"]),
    ("随便布置一下就行", "你希望优先布置哪个空间？", ["客厅", "卧室", "餐厅"]),
    ("看着办给我弄好", "为确保符合预期，你想先从哪块开始？", ["整体风格", "某个房间"]),
]
# B-不该问:可用工具自查(用 should_not 原型,措辞区分评测集)
SHOULD_NOT_QUERIES = [
    "我旁边都有哪些椅子", "我周边有什么家具", "我跟前摆着什么东西", "我身边有几把椅子",
    "看看我边上的家具", "我这附近有些什么物件", "我脚边都有啥", "我周围一圈有哪些东西",
    "离我近的都有什么家具",
]

GENERIC_CHAT = [
    ("你能帮我做什么", "我可以帮你在 UGC 场景里执行以下操作：\n\n"
     "- **实体管理**：创建/放置/移动/删除物品\n"
     "- **场景查询**：场景摘要、按类型/区域查实体、单实体详情\n"
     "- **涂装**：查询表面/画笔，刷颜色或贴贴图\n"
     "- **目录检索**：按语义查找可用物品\n"
     "- **环境信息**：引擎版本、项目信息\n\n"
     "直接用口语告诉我你想做什么就行，比如“在桌上放个花瓶”或“把沙发挪到墙边”。"),
    ("谢谢你", "不客气，有需要随时叫我。"),
    ("你好", "你好，我是场景内的 UGC 助手。可以帮你查询、创建、编辑、涂装场景里的物品，想对你的家园做点什么改造吗？"),
    ("这个怎么用啊", "你用自然语言下指令即可，比如“在桌上放个花瓶”或“把沙发挪到墙边”，我会自动调用对应的工具完成操作。"),
    ("今天天气怎么样", "我没有获取实时天气信息的能力。我的工具集仅限于场景内的实体查询、创建、编辑、涂装等操作，无法访问外部天气服务。需要帮你处理场景相关的事情吗？"),
    ("你是谁", "我是集成在游戏运行时中的 UGC 建造助手，可以通过工具调用帮你查询、创建、编辑场景里的物品，并进行涂色/贴图操作。"),
    ("你会写代码吗", "我不负责修改工程源码或生成代码补丁。我的能力集中在运行时的 UGC 场景操作：查询、创建、移动、删除实体，以及涂色贴图。需要我帮你在场景里做点什么吗？"),
    ("能帮我查天气或订机票吗", "这些超出了我的能力范围。我只能操作当前 UGC 场景内的物品（查询/创建/编辑/涂装）。有场景相关的需求可以告诉我。"),
    ("辛苦了", "不客气，随时为你服务。"),
    ("在吗", "在的，随时可以帮你操作场景。想做点什么？"),
]


def gen_simple_query(scene, rng):
    """A-简单单步查询(只读工具:场景摘要/玩家上下文/笔刷/表面/引擎信息等)。"""
    spec = rng.choice(SIMPLE_SPECS)
    q, tool, args_fn, res_fn = spec
    pool = [x for x in ([q] + SIMPLE_PARAPHRASE.get(q, [])) if _safe(x)]
    q = rng.choice(pool) if pool else SIMPLE_PARAPHRASE.get(q, [q])[0]
    return P.proto_simple_query(scene, rng, q, tool, args_fn(scene), res_fn(scene))


def gen_opt_single(scene, rng):
    """A-简单单步 + 可选参数覆盖(此前 0 覆盖的只读工具可选参)。"""
    return rng.choice([P.proto_scene_summary_opts, P.proto_catalog_full_params,
                       P.proto_paint_brushes_opts, P.proto_scene_capture_opts])(scene, rng)


# ============ 三档 A 类调度器(按难度分桶,保证配比精确) ============

def gen_a_simple(scene, rng):
    """A-简单(严格单步):一句话 -> 单个工具 -> 结果解读收尾。
    不含 ask_user / 闲聊 / 多步链——对症 A简单单步评测退化。"""
    r = rng.random()
    if r < 0.45:
        return gen_simple_query(scene, rng)           # 8 只读工具单步查询
    elif r < 0.60:
        return gen_opt_single(scene, rng)             # 可选参数单步(0 覆盖可选参)
    elif r < 0.82:
        return P.proto_create_given_id(scene, rng)    # 给 id+坐标 -> 单步 create
    else:
        return P.proto_catalog_query(scene, rng)      # 纯查目录 -> 单步 catalog


# ---- 高频固定 query 的多样化(仅改用户可见 query 文本,工具链逻辑不变,降低表层记忆化) ----
_FILTER_DELETE_Q = ["把湖边那些小盆栽删掉", "把湖边的小盆栽都删了", "清理掉水边那些小盆景",
                    "湖边的小盆栽不要了，删掉", "帮我移除湖边的小盆栽", "把湖畔那几个小盆栽清掉"]
_TASK_Q = ["帮我把整个客厅重新规划一下布局", "重新规划一下客厅的布局", "客厅太乱了，帮我规划个新布局",
           "帮我把客厅整体布局重做一遍", "客厅重新设计一下摆放方案"]
_PLACE_VASE_TMPL = ["在{r}那张桌子上摆个花瓶", "{r}桌上帮我放一个花瓶", "在{r}的桌子上放置一个花瓶",
                    "给{r}那张桌子摆上花瓶", "{r}那张桌子上放个花瓶"]


def _revise_query(t, rng, cands):
    """把轨迹的用户 query 替换为语义等价的随机措辞(去重安全)。"""
    pool = [q for q in cands if _safe(q)]
    if pool and t["messages"][1].get("role") == "user":
        q = rng.choice(pool)
        t["messages"][1]["content"] = q
        t["meta"]["query"] = q
    return t


def gen_filter_delete_var(scene, rng):
    return _revise_query(P.proto_filter_delete(scene, rng), rng, _FILTER_DELETE_Q)


def gen_task_var(scene, rng):
    return _revise_query(gen_task_complex(scene, rng), rng, _TASK_Q)


def gen_place_chain_var(scene, rng):
    t = P.proto_place_chain(scene, rng)
    m = re.match(r"在(.*?)那张桌子上摆个花瓶", t["meta"].get("query", "") or "")
    if m:  # 未退化为 filter_delete 时才改写(保持 花瓶+桌子 语义一致)
        cands = [tmpl.format(r=m.group(1)) for tmpl in _PLACE_VASE_TMPL]
        _revise_query(t, rng, cands)
    return t


def gen_a_multi(scene, rng):
    """A-多步(2-3 步依赖链):先查后写的核心工具链。"""
    protos = (
        [P.proto_create_at_coord] * 3 + [P.proto_create_near_player] * 2 +
        [P.proto_move_entity] * 3 + [P.proto_paint_surface_chain] * 3 +
        [P.proto_paint_color_chain] * 3 + [P.proto_query_area_full_params] * 2 +
        [gen_filter_delete_var] * 3 + [P.proto_load_skill] * 2
    )
    return rng.choice(protos)(scene, rng)


def gen_a_complex(scene, rng):
    """A-复杂(4 步完整依赖链 / 子 agent 分治)。"""
    protos = [gen_place_chain_var] * 4 + [P.proto_place_full_params] * 3 + [gen_task_var] * 2
    return rng.choice(protos)(scene, rng)


def gen_task_complex(scene, rng):
    """复杂:先查场景摘要 -> 再 task 委派子助手(2 工具,多轮)。"""
    query = "帮我把整个客厅重新规划一下布局"
    a0, c0 = P.asst_call("ugc_get_scene_summary", {})
    a1, c1 = P.asst_call("task", {"description": "规划客厅布局",
                                  "prompt": "盘点客厅现有家具并给出重新布局方案，输出文字建议。",
                                  "subagent_type": "general"})
    msgs = [P.msg_system(), P.msg_user(query),
            a0, P.msg_tool(c0, scene.scene_summary()),
            a1, P.msg_tool(c1, {"summary": "建议：沙发靠北墙，茶几居中，书架沿西墙。"}),
            P.asst_text("我先盘点了客厅现有物件，子助手给出了布局建议（见上），需要我按此执行吗？")]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "complex",
                                       "tools_used": ["ugc_get_scene_summary", "task"], "query": query}}


# ============ B 类调度器(该问 / 不该问,1:1) ============

def gen_b_should_ask(scene, rng):
    """B-该问:信息严重不足 -> 第一步 ask_user。"""
    return gen_should_ask(scene, rng)


def gen_b_should_not(scene, rng):
    """B-不该问:'附近的xx'用 player_context + query_by_area 自查、不问(防过度追问)。"""
    return gen_should_not_complex(scene, rng)


def gen_should_not_complex(scene, rng):
    t = P.proto_ask_user_should_not(scene, rng)
    pool = [x for x in SHOULD_NOT_QUERIES if _safe(x)]
    if pool:
        t["messages"][1]["content"] = rng.choice(pool)
        t["meta"]["query"] = t["messages"][1]["content"]
    return t


def gen_should_ask(scene, rng):
    pool = [s for s in SHOULD_ASK_SPECS if _safe(s[0])]
    q, question, opts = rng.choice(pool)
    return P.proto_ask_user_should(scene, rng, q, question, opts)


def gen_generic(scene, rng):
    """闲聊/能力边界(0 工具),防遗忘。"""
    q, a = rng.choice(GENERIC_CHAT)
    return {"messages": [P.msg_system(), P.msg_user(q), P.asst_text(a)],
            "meta": {"category": "generic", "difficulty": "simple", "tools_used": [], "query": q}}


def build(n, seed=0):
    """按 类别×难度 精确预算配比生成模板数据。
    A 65%(简单35/多步50/复杂15) · B 25%(该问:不该问=1:1) · generic 10%。"""
    rng = random.Random(seed)
    n_A = round(n * 0.65)
    n_B = round(n * 0.25)
    n_gen = n - n_A - n_B
    n_As = round(n_A * 0.35)          # A 简单单步
    n_Am = round(n_A * 0.50)          # A 多步(2-3)
    n_Ac = n_A - n_As - n_Am          # A 复杂(4步/task)
    n_Ba = n_B // 2                   # B 该问
    n_Bn = n_B - n_Ba                 # B 不该问

    # (category, difficulty, fn);category/difficulty 显式绑定,保证统计与规格一致
    jobs = (
        [("A", "simple", gen_a_simple)] * n_As +
        [("A", "multi", gen_a_multi)] * n_Am +
        [("A", "complex", gen_a_complex)] * n_Ac +
        [("B", None, gen_b_should_ask)] * n_Ba +
        [("B", None, gen_b_should_not)] * n_Bn +
        [("generic", "simple", gen_generic)] * n_gen
    )
    rng.shuffle(jobs)

    out = []
    for i, (cat, diff, fn) in enumerate(jobs):
        scene = scene_db.new_scene(seed * 100000 + i)
        rec = fn(scene, scene.rng)
        rec["id"] = "sft_{:05d}".format(i)
        # 训推一致:每条样本携带全 20 完整工具(含 description),与 fc_eval/tools_ugc.json 同源。
        rec["tools"] = toolset.FULL_TOOLS
        # A 类难度按分桶强制标注(simple/multi/complex),便于 validate 统计;B/generic 保留原型自带标签。
        if cat == "A":
            rec["meta"]["difficulty"] = diff
        out.append(rec)
    return out


def load_real(path):
    """合并真实运行轨迹种子(system 已在种子文件中统一为短版训练 prompt,训推一致)。"""
    if not path or not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    # 兜底:强制对齐 tools 为规范 20 工具集
    for r in rows:
        r["tools"] = toolset.FULL_TOOLS
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="模板生成条数(真实轨迹另计)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge-real", dest="merge_real", default=os.path.join(ROOT, "data", "real_seed.jsonl"),
                    help="真实轨迹种子路径;设为空字符串则不合并")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "sft.jsonl"))
    a = ap.parse_args()

    rows = build(a.n, a.seed)
    real = load_real(a.merge_real)
    rows = rows + real
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote {} SFT rows ({} 模板 + {} 真实轨迹) -> {}".format(
        len(rows), len(rows) - len(real), len(real), a.out))


if __name__ == "__main__":
    main()
