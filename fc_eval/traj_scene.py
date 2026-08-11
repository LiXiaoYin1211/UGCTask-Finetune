"""traj_scene.py — 多步评测集的「场景状态 + 真实风格 observation 渲染器」。

所有工具返回的 JSON 形态严格对齐真实采集轨迹
`finetune/data/update/sft_20260720.jsonl`（hy3-preview 在真实 GameRuntime 采集）：
- unreal_info / list_skills / ugc_get_scene_summary / ugc_get_player_context /
  ugc_get_item_catalog / ugc_query_entities_by_type / ugc_get_entity_detail 均为真实格式。
- 其余工具（写操作/涂装/放置/area 查询）参照工具 schema + 同源约定合成。

场景为一套固定 homestead（HiThirdPerson 工程），实体 unique_id / item_table_id / 坐标
自洽，供依赖链评测（先查后写）产生确定的 gold unique_id。
"""
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))


# ── 评测 SYSTEM PROMPT：训推一致的「唯一真源」────────────────────────────────────
# 直接读取训练数据 finetune/data/sft.jsonl 首条样本的 system，即模型 SFT/DPO 时
# 实际见到的那条 system。评测必须用同一条；所有评测脚本都从这里取，禁止在任何地方
# 硬编码 system 副本，否则会重现训推不一致的评测失真。
#
# ⚠️ 历史 bug（2026-07-21 修复）：本模块曾把 SYSTEM_PROMPT 硬编码为 hy3 生产 prompt
#    （见下方 HY3_PROD_SYSTEM_PROMPT），与训练数据不一致，微调模型在陌生 prompt 下被
#    不成比例惩罚，得出"训练后弱于基线"的错误结论。现改为从训练数据动态载入以杜绝复发。
def _load_train_system_prompt():
    sft_path = os.path.join(_HERE, "..", "finetune", "data", "sft.jsonl")
    with open(sft_path, encoding="utf-8") as f:
        first = json.loads(f.readline())
    for m in first.get("messages", []):
        if m.get("role") == "system":
            return m["content"]
    raise RuntimeError("sft.jsonl 首条样本缺少 system 消息，无法确定训练 system prompt")


SYSTEM_PROMPT = _load_train_system_prompt()


# ── 仅供生产/部署参考（评测严禁使用）─────────────────────────────────────────────
# hy3 线上真实 system prompt（取自 sft_20260720.jsonl）。保留用于部署文档与对照分析，
# 严禁再赋给 SYSTEM_PROMPT 或用于任何评测，否则重现上述训推不一致 bug。
HY3_PROD_SYSTEM_PROMPT = (
    "You are UnrealAIEngine, an assistant integrated into the Unreal Engine editor. "
    "Your job is to help the developer by invoking tools and answering questions about the project; "
    "you do NOT modify source code or generate patches on your own.\n\n"
    "IMPORTANT: You must NEVER fabricate or guess file paths, asset names, API signatures, or URLs. "
    "Only reference content that you have actually read through tools, or that the user provided in the conversation.\n\n"
    "# Tone and style\n"
    "Be concise, direct and to the point. When you run a non-trivial tool call, briefly explain what it does and why. "
    "Your responses can use GitHub-flavored Markdown; they will be rendered in an Unreal editor panel. "
    "Only text you output is visible to the user - tool output is shown separately. Do not use emojis unless explicitly asked.\n"
    "IMPORTANT: Minimise output tokens while staying helpful. Only address the specific query at hand. "
    "If you can answer in 1-3 sentences, please do. Avoid unnecessary preamble or postamble.\n\n"
    "# Proactiveness\n"
    "You are allowed to be proactive, but only when the user asks you to do something.\n\n"
    "# Tool usage policy\n"
    "- Never invent tool names. Only call tools that the host has advertised in this conversation.\n"
    "- If you need more information from the user before you can continue, you MUST call the `ask_user` tool. "
    "DO NOT ask clarifying questions in normal assistant text.\n"
    "- Use `ask_user` whenever a missing required decision, target, asset, object, location, quantity, "
    "or safety-critical preference blocks correct execution.\n"
    "- Before editing/deleting/moving a placed entity you MUST first query it "
    "(ugc_query_entities_by_type / _by_area / ugc_get_scene_summary) to obtain its unique_id.\n"
    "- To place an item onto an existing surface you MUST use ugc_place_on_surface (query the target first). "
    "Do NOT use ugc_create_entity with a guessed coordinate for surface placement.\n"
    "- For vague spatial references (\"nearby\", \"in front of me\") first call ugc_get_player_context.\n\n"
    "You MUST answer concisely with fewer than 4 lines of text (not including tool output), unless the user asks for detail.\n\n"
    "You are powered by model 'new_hy3/hy3'.\n"
    "<env>\n  Unreal project name: HiThirdPerson\n  Unreal project root: D:/My/TGEditorTMR/HiThirdPerson/\n"
    "  Platform: WindowsEditor\n  Today's date: 2026-07-20\n</env>\n\n"
    "<available_skills>\n- name: example-skill\n  description: 示例 Skill：演示 SKILL.md 的 frontmatter 格式与正文写法\n</available_skills>\n"
)

# ── 固定场景实体（unique_id -> 配置/坐标）────────────────────────────────────────
# 每个实体: uid, tid(item_table_id), name, loc(x,y,z), surfaces(可涂/可放面)
ENTITIES = [
    {"uid": 6,  "tid": 2001, "name": "Chair",              "loc": (365, -15, -30),   "surfaces": ["seat", "back"]},
    {"uid": 20, "tid": 2009, "name": "ClothChair",         "loc": (120, -260, -30),  "surfaces": ["seat", "back"]},
    {"uid": 21, "tid": 2010, "name": "CoffeeTable",        "loc": (368, -312, -30),  "surfaces": ["top", "default"]},
    {"uid": 22, "tid": 2021, "name": "Sofa",               "loc": (150, -400, -30),  "surfaces": ["cushion", "default"]},
    {"uid": 24, "tid": 2015, "name": "Lamp",               "loc": (380, -330, 50),   "surfaces": ["default"]},
    {"uid": 25, "tid": 2018, "name": "Plant",              "loc": (-200, 300, -30),  "surfaces": ["default"]},
    {"uid": 27, "tid": 2014, "name": "KitchenIslandTable", "loc": (1000, -100, -30), "surfaces": ["top", "default"]},
    {"uid": 28, "tid": 2011, "name": "Fridge",             "loc": (1200, -300, -30), "surfaces": ["door", "default"]},
    {"uid": 29, "tid": 2019, "name": "Shelves",            "loc": (-300, -100, -30), "surfaces": ["shelf_1", "shelf_2", "default"]},
    {"uid": 31, "tid": 2002, "name": "Table",              "loc": (1090, 230, -30),  "surfaces": ["top", "default"]},
    {"uid": 32, "tid": 2002, "name": "Table",              "loc": (424, 437, -30),   "surfaces": ["top", "default"]},
    {"uid": 33, "tid": 2016, "name": "Picture",            "loc": (-350, 0, 120),    "surfaces": ["default"]},
    {"uid": 35, "tid": 2022, "name": "Vase",               "loc": (368, -312, 40),   "surfaces": ["default"]},
    {"uid": 36, "tid": 2008, "name": "Carpet",             "loc": (200, -200, -31),  "surfaces": ["default"]},
    {"uid": 40, "tid": 2005, "name": "Books",              "loc": (-300, -100, 60),  "surfaces": ["default"]},
]

# 物品目录（配置表，语义关键词 + 类别 + 语义描述）
CATALOG = [
    {"tid": 2001, "name": "Chair",              "cat": "furniture", "kw": ["chair", "椅子", "餐椅"],       "sem": "木质餐椅"},
    {"tid": 2002, "name": "Table",              "cat": "furniture", "kw": ["table", "desk", "桌子", "餐桌"], "sem": "木质餐桌"},
    {"tid": 2005, "name": "Books",              "cat": "furniture", "kw": ["book", "书", "书本"],           "sem": "一摞书"},
    {"tid": 2008, "name": "Carpet",             "cat": "furniture", "kw": ["carpet", "rug", "地毯"],         "sem": "米色地毯"},
    {"tid": 2009, "name": "ClothChair",         "cat": "furniture", "kw": ["cloth chair", "布艺椅", "软椅"], "sem": "浅灰色布艺椅子"},
    {"tid": 2010, "name": "CoffeeTable",        "cat": "furniture", "kw": ["coffee table", "茶几"],          "sem": "圆形茶几"},
    {"tid": 2011, "name": "Fridge",             "cat": "furniture", "kw": ["fridge", "冰箱"],                "sem": "双门冰箱"},
    {"tid": 2012, "name": "HighChair",          "cat": "furniture", "kw": ["high chair", "高脚椅", "吧椅"],  "sem": "浅蓝色高脚吧台椅"},
    {"tid": 2014, "name": "KitchenIslandTable", "cat": "furniture", "kw": ["kitchen island", "中岛", "岛台"], "sem": "厨房中岛台"},
    {"tid": 2015, "name": "Lamp",               "cat": "furniture", "kw": ["lamp", "台灯", "灯"],            "sem": "暖光台灯"},
    {"tid": 2016, "name": "Picture",            "cat": "furniture", "kw": ["picture", "挂画", "画"],          "sem": "风景挂画"},
    {"tid": 2018, "name": "Plant",              "cat": "furniture", "kw": ["plant", "盆栽", "植物"],          "sem": "绿色盆栽"},
    {"tid": 2019, "name": "Shelves",            "cat": "furniture", "kw": ["shelf", "书架", "架子"],          "sem": "开放式书架"},
    {"tid": 2021, "name": "Sofa",               "cat": "furniture", "kw": ["sofa", "couch", "沙发"],          "sem": "三人布艺沙发"},
    {"tid": 2022, "name": "Vase",               "cat": "furniture", "kw": ["vase", "花瓶"],                 "sem": "陶瓷花瓶"},
    {"tid": 1001, "name": "HouseGround",        "cat": "homestead", "kw": ["floor", "ground", "地板", "地面"], "sem": "房屋地面"},
    {"tid": 1002, "name": "HouseWall",          "cat": "homestead", "kw": ["wall", "墙", "墙面"],             "sem": "房屋墙面"},
]

# 涂装画笔目录
PAINT_BRUSHES = [
    {"texture_brush_id": 1, "name": "Wood_Oak",   "keyword": "木纹橡木"},
    {"texture_brush_id": 2, "name": "Marble_White", "keyword": "白色大理石"},
    {"texture_brush_id": 3, "name": "Fabric_Linen", "keyword": "亚麻布料"},
    {"texture_brush_id": 5, "name": "Metal_Brushed", "keyword": "拉丝金属"},
]


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)


# ── observation 渲染器（返回 JSON 字符串，形态对齐真实轨迹）───────────────────────
def r_unreal_info():
    return _dump({
        "engine_version": "5.5.4-40574608+++UE5+Release-5.5",
        "project_name": "HiThirdPerson", "project_dir": "D:/My/TGEditorTMR/HiThirdPerson/",
        "platform": "Windows", "is_editor": True, "is_unattended": False,
        "build_configuration": "Development",
    })


def r_list_skills():
    return _dump({"skills": [
        {"name": "example-skill", "description": "示例 Skill：演示 SKILL.md 的 frontmatter 格式与正文写法", "source": "system"},
    ], "count": 1})


def r_load_skill(name):
    return _dump({"name": name, "content": "<skill_content>\n# {}\n（此处为技能完整指令正文）\n</skill_content>".format(name)})


def r_scene_summary():
    agg = {}
    for e in ENTITIES:
        agg.setdefault(e["tid"], {"item_table_id": e["tid"], "display_name": e["name"], "count": 0})
        agg[e["tid"]]["count"] += 1
    summary = sorted(agg.values(), key=lambda x: x["item_table_id"])
    return _dump({
        "summary": summary, "type_count": len(summary), "total_entity_count": len(ENTITIES),
        "player_gid": 0, "homeland_id": 0,
        "entity_center_transform": {"location": {"x": 0, "y": 0, "z": 0},
                                    "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
                                    "scale": {"x": 1, "y": 1, "z": 1}},
    })


def r_player_context():
    return _dump({
        "world": "UGC_Test", "player_controller": "BP_ThirdPersonController_C_0",
        "pawn": "BP_Character_C_0", "pawn_class": "BP_Character_C",
        "nearby_center": {"x": 300.0, "y": -280.0, "z": 0.0},
        "location": {"x": 300.0, "y": -280.0, "z": 0.0},
        "rotation": {"pitch": 0, "yaw": -88.02, "roll": 0},
        "forward": {"x": 0.034, "y": -0.999, "z": 0},
    })


def r_item_catalog(items, has_text):
    out = []
    for it in items:
        row = {"item_table_id": it["tid"], "display_name": it["name"], "category": it["cat"]}
        if has_text:
            row["similarity"] = 0.87
        row["semantic_text"] = it["sem"]
        out.append(row)
    return _dump({"items": out, "count": len(out)})


def _ent_row(e):
    return {"unique_id": e["uid"], "item_table_id": e["tid"], "display_name": e["name"],
            "location": {"x": e["loc"][0], "y": e["loc"][1], "z": e["loc"][2]},
            "rotation": {"pitch": 0, "yaw": 0, "roll": 0}}


def entities_by_tid(tid):
    return [e for e in ENTITIES if e["tid"] == tid]


def r_query_by_type(tid):
    ents = entities_by_tid(tid)
    d = {"entities": [_ent_row(e) for e in ents], "total_count": len(ents), "is_truncated": False}
    if not ents:
        d["message"] = "No entities found for item_table_id={}.".format(tid)
    return _dump(d)


def r_query_by_area(center, radius, tid=None):
    def within(e):
        dx = e["loc"][0] - center[0]; dy = e["loc"][1] - center[1]; dz = e["loc"][2] - center[2]
        return (dx * dx + dy * dy + dz * dz) ** 0.5 <= radius
    ents = [e for e in ENTITIES if within(e) and (tid is None or e["tid"] == tid)]
    rows = []
    for e in ents:
        r = _ent_row(e)
        d = ((e["loc"][0] - center[0]) ** 2 + (e["loc"][1] - center[1]) ** 2) ** 0.5
        r["distance"] = round(d, 1)
        rows.append(r)
    rows.sort(key=lambda x: x["distance"])
    return _dump({"entities": rows, "total_count": len(rows), "is_truncated": False})


def get_entity(uid):
    for e in ENTITIES:
        if e["uid"] == uid:
            return e
    return None


def r_entity_detail(uid):
    e = get_entity(uid)
    if not e:
        return "Entity not found: unique_id={}".format(uid)
    return _dump({
        "unique_id": e["uid"], "item_table_id": e["tid"], "display_name": e["name"],
        "category": "furniture",
        "transform": {"location": {"x": e["loc"][0], "y": e["loc"][1], "z": e["loc"][2]},
                      "rotation": {"pitch": 0, "yaw": 0, "roll": 0},
                      "scale": {"x": 1, "y": 1, "z": 1}},
        "bounds": {"extent": {"x": 50, "y": 50, "z": 45}},
        "surfaces": [{"surface_index": i, "surface_name": s} for i, s in enumerate(e["surfaces"])],
    })


def r_paint_surfaces(uid):
    e = get_entity(uid)
    if not e:
        return "Entity not found: unique_id={}".format(uid)
    return _dump({"unique_id": e["uid"], "surfaces": [
        {"surface_name": s, "current_brush": None, "current_color": "#FFFFFF"} for s in e["surfaces"]
    ]})


def r_paint_brushes():
    return _dump({"texture_brushes": PAINT_BRUSHES,
                  "color_brush_schema": {"custom_color1": "hex #RRGGBB[AA]", "custom_color2": "optional"}})


def r_create_result(tid, loc):
    new_uid = max(e["uid"] for e in ENTITIES) + 1
    return _dump({"status": "ok", "created": {"unique_id": new_uid, "item_table_id": tid,
                 "location": {"x": loc[0], "y": loc[1], "z": loc[2]}}})


def r_delete_result(uid):
    return _dump({"status": "ok", "deleted_unique_id": uid})


def r_move_result(uid, loc):
    return _dump({"status": "ok", "unique_id": uid, "new_location": {"x": loc[0], "y": loc[1], "z": loc[2]}})


def r_place_result(target_uid, items):
    base = max(e["uid"] for e in ENTITIES)
    placed = [{"unique_id": base + 1 + i, "item_table_id": it["item_table_id"]} for i, it in enumerate(items)]
    return _dump({"status": "ok", "target_entity_id": target_uid, "placed": placed})


def r_paint_color_result(uid, surface):
    return _dump({"status": "ok", "unique_id": uid, "surface_name": surface})


def r_paint_texture_result(uid, surface, brush):
    return _dump({"status": "ok", "unique_id": uid, "surface_name": surface, "texture_brush_id": brush})


def r_task_result():
    return _dump({"status": "ok", "summary": "子任务已完成，详见返回文本。"})


def r_analyze_capture():
    return _dump({"status": "ok", "description": "视角中可见：一张餐桌、两把椅子与一盏台灯。",
                  "image_width": 1024, "jpeg_quality": 80})


def catalog_match(keyword):
    """按关键词匹配目录条目（模拟语义/关键词检索）。"""
    kw = keyword.lower()
    hits = [c for c in CATALOG if any(kw in k.lower() or k.lower() in kw for k in c["kw"] + [c["name"].lower(), c["sem"]])]
    return hits or CATALOG[:3]


def catalog_by_category(cat, limit):
    return [c for c in CATALOG if c["cat"] == cat][:limit]
