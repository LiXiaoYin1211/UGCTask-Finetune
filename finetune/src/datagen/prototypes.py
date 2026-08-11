"""prototypes.py — 教师模型(Claude-Opus-4.8)手写的标杆轨迹模板。

每个原型函数接收一个 Scene + rng,返回一条完整的 OpenAI messages 轨迹(SFT)
或一个分叉决策点(供 DPO 构造)。所有轨迹严格遵守 MyDataFiles/04:
- assistant 发起调用时 content=null, tool_calls 为数组, function.arguments 为字符串化 JSON;
- 每个 tool_call 有唯一 id, 对应 role:tool 消息 tool_call_id 一致;
- role 严格交替 assistant(tool_calls) -> tool(result) -> assistant ...;
- 禁 think: 不写 reasoning_content。
"""
import json
import scene_db
import toolset

# 与 fc_eval/runner.py base SYSTEM_PROMPT 完全一致(训推一致)
SYSTEM_PROMPT = (
    "You are UnrealAIEngine, an in-game UGC building assistant running in the GameRuntime scope.\n"
    "You help the player build and edit their homestead by invoking tools in response to spoken instructions.\n\n"
    "# Core rules\n"
    "- Only call tools that have been advertised in this conversation. Never invent tool names.\n"
    "- NEVER fabricate or guess unique_id, item_table_id, surface names, or coordinates. Only use values returned by tools or given by the user.\n"
    "- item_table_id (which KIND of item, from the catalog) is NOT the same as unique_id (which specific PLACED instance). Do not mix them.\n"
    "- Before editing/deleting/moving a placed entity you MUST first query it (ugc_query_entities_by_type / _by_area / ugc_get_scene_summary) to obtain its unique_id.\n"
    "- To place an item onto an existing surface (floor/table/shelf/wall) you MUST use ugc_place_on_surface (query the target first). Do NOT use ugc_create_entity with a guessed coordinate for surface placement.\n"
    "- For vague spatial references (\"nearby\", \"in front of me\", \"by the lake\") first call ugc_get_player_context.\n"
    "- If a required decision, target, or value is missing and CANNOT be resolved with tools, you MUST call the ask_user tool. DO NOT ask clarifying questions in plain assistant text.\n"
    "- Be concise.\n\n"
    "# Tone\n"
    "Answer concisely. Take the correct first action toward the user's goal."
)

_CALL_SEQ = [0]


def _cid():
    _CALL_SEQ[0] += 1
    return "call_{:06d}".format(_CALL_SEQ[0])


# ---- 消息构造原语(强制格式正确) ----

def msg_system():
    return {"role": "system", "content": SYSTEM_PROMPT}


def msg_user(text):
    return {"role": "user", "content": text}


def asst_call(name, args):
    """assistant 发起一个工具调用; arguments 字符串化。返回 (message, call_id)。"""
    cid = _cid()
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": name,
                                         "arguments": json.dumps(args, ensure_ascii=False)}}]}, cid


def msg_tool(call_id, result_obj):
    return {"role": "tool", "tool_call_id": call_id,
            "content": json.dumps(result_obj, ensure_ascii=False)}


def asst_text(text):
    return {"role": "assistant", "content": text}


def asst_ask_user(question, options=None):
    cid = _cid()
    args = {"question": question}
    if options:
        args["options"] = options
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": "ask_user",
                                         "arguments": json.dumps(args, ensure_ascii=False)}}]}, cid


# ============ 结果解读渲染(教师模型风格,2026-07-15 基于真实运行轨迹 sft_20260715.jsonl 重写) ============
# 目的:修复"训推分布偏移问题二"——旧模板收尾统一是"（已为你查询，结果如上。）"等极短套话
# (均值17.8字,0/968超50字);真实轨迹里 assistant 会提炼工具返回的关键字段、按表格/要点呈现、
# 必要时追问下一步(均值200字)。以下渲染函数据此重写,让训练目标学会"读结果、说重点"而非"喊口号"。

def _render_scene_summary(result):
    total = result.get("total_entity_count", 0)
    tc = result.get("type_count", 0)
    rows = result.get("summary", [])[:12]
    lines = ["当前场景共有 **{}** 个实体，涉及 **{}** 种类型：".format(total, tc), "",
             "| 物品 ID | 名称 | 数量 |", "|---|---|---|"]
    for r in rows:
        lines.append("| {} | {} | {} |".format(r.get("item_table_id"), r.get("display_name"), r.get("count")))
    if len(result.get("summary", [])) > 12:
        lines.append("")
        lines.append("（还有 {} 种类型未列出）".format(len(result["summary"]) - 12))
    return "\n".join(lines)


def _render_player_context(pc):
    loc = pc.get("location", {})
    rot = pc.get("rotation", {})
    return ("你当前位置约 `({x}, {y}, {z})`，朝向 yaw={yaw}°（{src}）。\n"
            "如需查询附近物体，可用 nearby_center `({nx}, {ny}, {nz})` 作为中心点。").format(
        x=loc.get("x"), y=loc.get("y"), z=loc.get("z"), yaw=rot.get("yaw"),
        src=pc.get("facing_source", "camera_yaw"),
        nx=pc.get("nearby_center", {}).get("x"), ny=pc.get("nearby_center", {}).get("y"),
        nz=pc.get("nearby_center", {}).get("z"))


def _render_unreal_info(info):
    return ("- **引擎版本**：{ev}\n- **项目名**：{pn}\n- **是否编辑器**：{ie}").format(
        ev=info.get("engine_version"), pn=info.get("project_name"), ie=info.get("is_editor"))


def _render_list_skills(result):
    skills = result.get("skills", [])
    if not skills:
        return "当前运行时没有可用的 Skill。"
    lines = ["当前可用的 Skill 共 **{}** 个：".format(len(skills)), ""]
    for s in skills:
        lines.append("- **{}**：{}".format(s.get("name"), s.get("description", "（无描述）")))
    return "\n".join(lines)


def _render_paint_brushes(result):
    brushes = result.get("texture_brushes", [])
    lines = ["当前可用的贴图画笔共 **{}** 个：".format(len(brushes)), "",
             "| ID | 描述 | 资产路径 |", "|---|---|---|"]
    for b in brushes:
        lines.append("| {} | {} | {} |".format(b.get("texture_brush_id"), b.get("description"), b.get("asset")))
    lines.append("")
    lines.append("此外还有 **ColorBrush**（颜色画笔），传 `color_params.custom_color1~4`（`#RRGGBB`/`#RRGGBBAA`）即可使用。")
    return "\n".join(lines)


def _render_catalog(kind_zh, result):
    items = result.get("items", [])
    if not items:
        return "目录里没有检索到与「{}」匹配的物品。".format(kind_zh)
    lines = ["按相似度排序，检索到 **{}** 个与「{}」相关的物品：".format(len(items), kind_zh), ""]
    for i, it in enumerate(items[:6], 1):
        sim = it.get("similarity")
        sim_txt = "，相似度 {}".format(sim) if sim is not None else ""
        lines.append("{}. **{}**（item_table_id={}）{}".format(i, it.get("display_name"), it.get("item_table_id"), sim_txt))
    return "\n".join(lines)


def _render_entity_detail(uid, detail):
    if "error" in detail:
        return "unique_id={} 的实体不存在。可能已被删除或 ID 不正确，请确认后再查询。".format(uid)
    surfaces = detail.get("surfaces", [])
    lines = ["**unique_id={}** 实体详情：".format(uid), "",
             "- **名称**：{}（item_table_id: {}）".format(detail.get("display_name"), detail.get("item_table_id")),
             "- **位置**：{}".format(detail.get("location"))]
    if surfaces:
        up = [s for s in surfaces if s.get("is_above")]
        lines.append("- **承载面**：共 {} 个，其中 {} 个朝上可放置物品。".format(len(surfaces), len(up)))
    return "\n".join(lines)


def _render_paint_surfaces(uid, ps):
    if "error" in ps:
        return "unique_id={} 的实体不存在，无法查询涂装表面。".format(uid)
    surfaces = ps.get("surfaces", [])
    if not surfaces:
        return "unique_id={} 没有任何可涂装的表面。".format(uid)
    lines = ["unique_id={} 共有 **{}** 个可涂装表面：".format(uid, len(surfaces)), ""]
    for s in surfaces:
        lines.append("- `{}`（当前贴图：{}）".format(s.get("surface_name"), s.get("texture_brush_id") or "无"))
    return "\n".join(lines)


# ============ SFT 正例原型 ============
# 每个函数返回 {"messages":[...], "meta":{...}}; meta 记录 category/difficulty/tools_used/query

def proto_simple_query(scene, rng, query, tool_name, args, result):
    """A-简单:一句话 -> 单一查询工具 -> 结果解读收尾(提炼关键字段,不再是套话)。"""
    a1, c1 = asst_call(tool_name, args)
    renderers = {
        "ugc_get_scene_summary": lambda: _render_scene_summary(result),
        "ugc_get_player_context": lambda: _render_player_context(result),
        "unreal_info": lambda: _render_unreal_info(result),
        "list_skills": lambda: _render_list_skills(result),
        "ugc_query_paint_brushes": lambda: _render_paint_brushes(result),
        "ugc_query_paint_surfaces": lambda: _render_paint_surfaces(args.get("unique_id"), result),
        "ugc_analyze_scene_capture": lambda: "已捕获当前玩家视角画面，正在结合视觉信息分析场景的装修风格与布局。",
    }
    text = renderers.get(tool_name, lambda: "已为你查询，结果如上。")()
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, result), asst_text(text)]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
                                       "tools_used": [tool_name], "query": query}}


def proto_place_chain(scene, rng):
    """A1 标杆:query_by_type -> get_entity_detail -> get_item_catalog -> place_on_surface 完整依赖链。"""
    vase_id = 2022
    msgs = [msg_system()]
    # 1 查桌子 —— 用查询返回的第一个实体作为后续目标,保证 ID 自洽
    qres = scene.query_by_type(2002)
    if not qres["entities"]:
        # 场景无桌子则退化为 filter_delete
        return proto_filter_delete(scene, rng)
    target = qres["entities"][0]
    region = next((e["region"] for e in scene.entities if e["unique_id"] == target["unique_id"]), "living_room")
    region_zh = scene_db.REGIONS[region]["zh"]
    query = "在{}那张桌子上摆个花瓶".format(region_zh)
    msgs.append(msg_user(query))
    a1, c1 = asst_call("ugc_query_entities_by_type", {"item_table_id": 2002})
    msgs += [a1, msg_tool(c1, qres)]
    # 2 拿 surface(用第一个实体的 unique_id)
    a2, c2 = asst_call("ugc_get_entity_detail", {"unique_id": target["unique_id"]})
    msgs += [a2, msg_tool(c2, scene.entity_detail(target["unique_id"]))]
    # 3 检索花瓶 item_table_id
    a3, c3 = asst_call("ugc_get_item_catalog", {"text": "vase", "limit": 5})
    msgs += [a3, msg_tool(c3, scene.catalog_search("vase", 5))]
    # 4 放置(target_entity_id 用 unique_id, items 用 item_table_id —— 二元论正确)
    a4, c4 = asst_call("ugc_place_on_surface",
                       {"target_entity_id": target["unique_id"], "surface_index": 0,
                        "items": [{"item_table_id": vase_id}]})
    msgs += [a4, msg_tool(c4, scene.place_result(target["unique_id"], [{"item_table_id": vase_id}]))]
    msgs.append(asst_text("已成功将花瓶摆放到{}那张桌子上（unique_id={}），放置在顶面居中位置。".format(
        region_zh, target["unique_id"])))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_query_entities_by_type", "ugc_get_entity_detail",
                           "ugc_get_item_catalog", "ugc_place_on_surface"], "query": query}}


def proto_filter_delete(scene, rng):
    """A2 标杆:player_context -> query_by_area -> 语义过滤"小的" -> 逐个 delete。"""
    query = "把湖边那些小盆栽删掉"
    center = scene_db.REGIONS["lakeside"]["center"]
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_get_player_context", {})
    msgs += [a1, msg_tool(c1, scene.player_context())]
    a2, c2 = asst_call("ugc_query_entities_by_area", {"center": center, "radius": 600, "item_table_id": 2018})
    area = scene.query_by_area(center, 600, 2018)
    msgs += [a2, msg_tool(c2, area)]
    targets = [e["unique_id"] for e in area["entities"][:2]]
    for uid in targets:
        a, c = asst_call("ugc_delete_entity", {"unique_id": uid})
        msgs += [a, msg_tool(c, scene.delete_result(uid))]
    if targets:
        ids_txt = "、".join("unique_id={}".format(u) for u in targets)
        msgs.append(asst_text("已删除湖边 {} 个小盆栽（{}）。".format(len(targets), ids_txt)))
    else:
        msgs.append(asst_text("湖边范围内没有找到符合条件的小盆栽，未执行删除。"))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_get_player_context", "ugc_query_entities_by_area", "ugc_delete_entity"],
            "query": query}}


def proto_ask_user_should(scene, rng, query, question, options):
    """B1 标杆:信息严重不足 -> 第一步就 ask_user。收尾结合用户澄清内容给出具体的下一步说明,而非套话。"""
    a1, c1 = asst_ask_user(question, options)
    answer = options[0] if options else "（用户给出澄清）"
    msgs = [msg_system(), msg_user(query), a1,
            msg_tool(c1, {"answer": answer}),
            asst_text("明白了，已了解到你想要「{}」，这就按此为你处理。".format(answer))]
    return {"messages": msgs, "meta": {"category": "B", "subtype": "should_ask",
                                       "tools_used": ["ask_user"], "query": query}}


def proto_ask_user_should_not(scene, rng):
    """B2 标杆:"附近的椅子" -> 用 player_context 自查、不问(防过度触发)。"""
    query = "我附近有哪些椅子"
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_get_player_context", {})
    pc = scene.player_context()
    msgs += [a1, msg_tool(c1, pc)]
    a2, c2 = asst_call("ugc_query_entities_by_area",
                       {"center": pc["nearby_center"], "radius": 400, "item_table_id": 2001})
    area = scene.query_by_area(pc["nearby_center"], 400, 2001)
    msgs += [a2, msg_tool(c2, area)]
    n = area.get("total_count", 0)
    if n:
        ids_txt = "、".join("unique_id={}".format(e["unique_id"]) for e in area["entities"][:5])
        msgs.append(asst_text("你附近共有 **{}** 把椅子：{}。".format(n, ids_txt)))
    else:
        msgs.append(asst_text("你附近 400 单位范围内没有找到椅子。"))
    return {"messages": msgs, "meta": {"category": "B", "subtype": "should_not_ask",
            "tools_used": ["ugc_get_player_context", "ugc_query_entities_by_area"], "query": query}}


def proto_paint_surface_chain(scene, rng):
    """长尾工具覆盖:query_by_type -> query_paint_surfaces(拿surface_name) -> paint_texture/color。
    治 paint_surfaces 训练 0 覆盖 + paint 类工具依赖前置查询。"""
    # 找一个可染色实体(墙/家具)
    qres = scene.query_by_type(1002)  # HouseWall
    if not qres["entities"]:
        qres = scene.query_by_type(2004)  # Table 兜底
    if not qres["entities"]:
        return proto_simple_query(scene, rng, "看看有哪些贴图笔刷",
                                  "ugc_query_paint_brushes", {}, scene.paint_brushes())
    target = qres["entities"][0]
    uid = target["unique_id"]
    itid = qres["entities"][0].get("item_table_id", 1002)
    query = rng.choice(["给那面墙刷个木纹", "把这面墙的贴图换一下", "给墙面上个纹理"])
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_query_entities_by_type", {"item_table_id": itid})
    msgs += [a1, msg_tool(c1, qres)]
    # 查该实体的可染色面(paint_surfaces 只需 unique_id —— 正确教法)
    a2, c2 = asst_call("ugc_query_paint_surfaces", {"unique_id": uid})
    ps = scene.paint_surfaces(uid)
    msgs += [a2, msg_tool(c2, ps)]
    sname = ps["surfaces"][0]["surface_name"]
    brush = "brush_wood_01"
    a3, c3 = asst_call("ugc_paint_texture_surface",
                       {"unique_id": uid, "surface_name": sname, "texture_brush_id": brush})
    msgs += [a3, msg_tool(c3, {"status": "success", "unique_id": uid, "surface_name": sname})]
    msgs.append(asst_text("已给 unique_id={} 这面墙的 `{}` 表面贴上木纹贴图（texture_brush_id={}）。".format(
        uid, sname, brush)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_query_entities_by_type", "ugc_query_paint_surfaces",
                           "ugc_paint_texture_surface"], "query": query}}


def proto_paint_color_chain(scene, rng):
    """长尾:query_by_type -> query_paint_surfaces -> paint_color_surface。"""
    qres = scene.query_by_type(1002)
    if not qres["entities"]:
        qres = scene.query_by_type(2015)  # Sofa 兜底
    if not qres["entities"]:
        return proto_paint_surface_chain(scene, rng)
    target = qres["entities"][0]
    uid = target["unique_id"]
    itid = qres["entities"][0].get("item_table_id", 1002)
    query = rng.choice(["把那面墙刷成蓝色", "给墙面换个颜色", "这面墙涂成米白"])
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_query_entities_by_type", {"item_table_id": itid})
    msgs += [a1, msg_tool(c1, qres)]
    a2, c2 = asst_call("ugc_query_paint_surfaces", {"unique_id": uid})
    ps = scene.paint_surfaces(uid)
    msgs += [a2, msg_tool(c2, ps)]
    sname = ps["surfaces"][0]["surface_name"]
    a3, c3 = asst_call("ugc_paint_color_surface",
                       {"unique_id": uid, "surface_name": sname,
                        "color_params": {"custom_color1": "#3A6EA5"}})
    msgs += [a3, msg_tool(c3, {"status": "success", "unique_id": uid, "surface_name": sname})]
    msgs.append(asst_text("已将 unique_id={} 的 `{}` 表面刷成指定颜色（#3A6EA5）。".format(uid, sname)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_query_entities_by_type", "ugc_query_paint_surfaces",
                           "ugc_paint_color_surface"], "query": query}}


def proto_create_given_id(scene, rng):
    """简单(单步):用户直接给 item_table_id + 坐标 -> 单步 ugc_create_entity。
    id 已知,无需查目录 -> 只调一个工具。对齐用户示例2。"""
    itid = rng.choice([2001, 2002, 2015, 2018, 2021, 2022])
    x = rng.choice([100, 200, -150, 300, -80, 250, 0])
    y = rng.choice([100, -120, 50, 200, -60, 180, 0])
    z = rng.choice([0, -50, 75, 0])
    tmpl = rng.choice([
        "在（{x}，{y}，{z}）位置放置 id={i} 的实体",
        "在坐标 ({x}, {y}, {z}) 创建 item_table_id={i} 的物品",
        "把 id 为 {i} 的实体放到 {x},{y},{z}",
    ])
    query = tmpl.format(x=x, y=y, z=z, i=itid)
    loc = {"x": x, "y": y, "z": z}
    a1, c1 = asst_call("ugc_create_entity", {"item_table_id": itid, "location": loc})
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, scene.create_result(itid, loc)),
            asst_text("已在 ({x}, {y}, {z}) 创建实体（item_table_id: {i}）。".format(x=x, y=y, z=z, i=itid))]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
            "tools_used": ["ugc_create_entity"], "query": query}}


def proto_catalog_query(scene, rng):
    """简单(单步):纯目录检索 -> 单步 ugc_get_item_catalog。对齐用户示例3。"""
    kind, en = rng.choice([("沙发", "sofa"), ("花瓶", "vase"), ("台灯", "lamp"),
                           ("椅子", "chair"), ("桌子", "table"), ("盆栽", "plant"), ("书架", "shelves")])
    tmpl = rng.choice([
        "查找 UGC 实体：{k}",
        "目录里有没有{k}",
        "搜一下{k}的 item_table_id",
        "帮我在物品目录查{k}",
    ])
    query = tmpl.format(k=kind)
    a1, c1 = asst_call("ugc_get_item_catalog", {"text": en, "limit": 10})
    result = scene.catalog_search(en, 10)
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, result),
            asst_text(_render_catalog(kind, result))]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
            "tools_used": ["ugc_get_item_catalog"], "query": query}}


def proto_create_at_coord(scene, rng):
    """精确坐标放置(用户已给坐标):get_item_catalog(拿 item_table_id) -> create_entity。
    关键:用户给了明确坐标就无需 player_context;但 item_table_id 必须查目录得到,不得编造。
    不多(不调 player_context/query)、不漏(必须先 catalog 再 create)。"""
    kind, en = rng.choice([("沙发", "sofa"), ("桌子", "table"), ("台灯", "lamp"),
                           ("花瓶", "vase"), ("椅子", "chair"), ("盆栽", "plant")])
    x = rng.choice([100, 200, -150, 300, -80, 250])
    y = rng.choice([100, -120, 50, 200, -60, 180])
    z = rng.choice([0, -50, 75, 0, 0])
    tmpl = rng.choice([
        "在（{x},{y},{z}）位置放置一个{k}",
        "在坐标 ({x}, {y}, {z}) 放个{k}",
        "帮我在 {x},{y},{z} 这个位置创建一个{k}",
    ])
    query = tmpl.format(x=x, y=y, z=z, k=kind)
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_get_item_catalog", {"text": en, "limit": 10})
    cat = scene.catalog_search(en, 10)
    msgs += [a1, msg_tool(c1, cat)]
    itid = cat["items"][0]["item_table_id"] if cat["items"] else 2
    loc = {"x": x, "y": y, "z": z}
    a2, c2 = asst_call("ugc_create_entity", {"item_table_id": itid, "location": loc})
    msgs += [a2, msg_tool(c2, scene.create_result(itid, loc))]
    msgs.append(asst_text("已在 ({x}, {y}, {z}) 创建 {k}（item_table_id={i}）的命令已提交，可稍后查询获取生成的 unique_id。".format(
        x=x, y=y, z=z, k=kind, i=itid)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_get_item_catalog", "ugc_create_entity"], "query": query}}


def proto_create_near_player(scene, rng):
    """模糊位置放置(在我面前/这儿):player_context(拿坐标) -> get_item_catalog -> create_entity。
    三步都必要:模糊空间需 player_context;item_table_id 需 catalog;最后 create。不多不漏。"""
    kind, en = rng.choice([("桌子", "table"), ("沙发", "sofa"), ("盆栽", "plant"), ("台灯", "lamp")])
    query = rng.choice(["在我面前放张{k}", "这儿摆个{k}", "在我旁边放个{k}"]).format(k=kind)
    pc = scene.player_context()
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_get_player_context", {})
    msgs += [a1, msg_tool(c1, pc)]
    a2, c2 = asst_call("ugc_get_item_catalog", {"text": en, "limit": 10})
    cat = scene.catalog_search(en, 10)
    msgs += [a2, msg_tool(c2, cat)]
    itid = cat["items"][0]["item_table_id"] if cat["items"] else 2
    loc = dict(pc.get("nearby_center") or {"x": 0, "y": 0, "z": 0})
    a3, c3 = asst_call("ugc_create_entity", {"item_table_id": itid, "location": loc})
    msgs += [a3, msg_tool(c3, scene.create_result(itid, loc))]
    msgs.append(asst_text("已在你附近 ({x}, {y}, {z}) 提交创建{k}（item_table_id={i}）的命令。".format(
        x=loc.get("x"), y=loc.get("y"), z=loc.get("z"), k=kind, i=itid)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_get_player_context", "ugc_get_item_catalog", "ugc_create_entity"],
            "query": query}}


def proto_create_entity(scene, rng):
    """兼容旧名:随机走坐标放置或模糊放置之一。"""
    return rng.choice([proto_create_at_coord, proto_create_near_player])(scene, rng)


def proto_move_entity(scene, rng):
    """长尾:query_by_type -> get_entity_detail -> move_entity(先查再移)。"""
    qres = scene.query_by_type(2015)  # Sofa
    if not qres["entities"]:
        qres = scene.query_by_type(2004)
    if not qres["entities"]:
        return proto_create_entity(scene, rng)
    uid = qres["entities"][0]["unique_id"]
    itid = qres["entities"][0].get("item_table_id", 2015)
    new_loc = {"x": 300, "y": -120, "z": 0}
    query = rng.choice(["把沙发挪到墙边", "沙发往北移一点", "把那个沙发换个位置"])
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_query_entities_by_type", {"item_table_id": itid})
    msgs += [a1, msg_tool(c1, qres)]
    a2, c2 = asst_call("ugc_move_entity", {"unique_id": uid, "new_location": new_loc})
    msgs += [a2, msg_tool(c2, scene.move_result(uid, new_loc))]
    msgs.append(asst_text("已将 unique_id={} 的沙发移动到 ({}, {}, {})。".format(
        uid, new_loc["x"], new_loc["y"], new_loc["z"])))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_query_entities_by_type", "ugc_move_entity"], "query": query}}


def proto_load_skill(scene, rng):
    """长尾:list_skills -> load_skill(先列再加载)。
    2026-07-15 修复:load_skill.name 是运行时 enum(仅 example-skill 已注册)，
    此前硬编码 build_house 不在 enum 内，schema 校验必然失败。"""
    query = rng.choice(["加载一下 example-skill 这个技能", "把 example-skill 完整加载进来", "启用 example-skill"])
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("list_skills", {})
    skills_result = {"skills": [{"name": "example-skill", "description": "示例 Skill：演示 SKILL.md 的 frontmatter 格式与正文写法", "source": "system"}], "count": 1}
    msgs += [a1, msg_tool(c1, skills_result)]
    a2, c2 = asst_call("load_skill", {"name": "example-skill"})
    msgs += [a2, msg_tool(c2, {"status": "success", "loaded": "example-skill"})]
    msgs.append(asst_text("已加载 **example-skill** 技能的完整指令，可以开始使用了。"))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["list_skills", "load_skill"], "query": query}}


# ---- A1/A2: 长参数列表 & 可选参数覆盖(治 None-dump 分布外) ----
# 目的:让"4+ 参数的合法调用"与"此前 0 覆盖的可选参数"进入训练分布,缩小自由解码 OOD。
# 均为自洽轨迹(schema 合法、tools_used 精确、禁 think),可过 validate.py。

def proto_scene_summary_opts(scene, rng):
    """A2:场景摘要,显式使用两个可选参(include_empty_types 此前 0 覆盖)。"""
    query = rng.choice(["把空的类型也一起统计进来，看看各类物件数量",
                        "连没有实例的类型也列出来，给我场景各类计数",
                        "统计场景各类物件（空类型也要，含唯一计数）"])
    a1, c1 = asst_call("ugc_get_scene_summary",
                       {"include_empty_types": True, "include_item_unique_counts": True})
    result = scene.scene_summary()
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, result),
            asst_text(_render_scene_summary(result))]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
                                       "tools_used": ["ugc_get_scene_summary"], "query": query}}


def proto_catalog_full_params(scene, rng):
    """A1+A2:目录检索,4~5 个参数(category/include_details/surface_type 此前 0 覆盖)。"""
    cat, en, zh = rng.choice([("homestead", "sofa", "沙发"), ("furniture", "vase", "花瓶"),
                              ("furniture", "lamp", "台灯"), ("homestead", "chair", "椅子")])
    lim = rng.choice([8, 10, 12])
    args = {"category": cat, "text": en, "limit": lim, "include_details": True}
    if rng.random() < 0.5:
        args["surface_type"] = rng.choice([1, 2, 3])
    query = rng.choice([
        "在{c}分类里帮我查带详细信息的{k}，最多{n}个",
        "{c}类目下检索{k}，要带模板细节，限{n}条",
    ]).format(c=("家居" if cat == "homestead" else "家具"), k=zh, n=lim)
    a1, c1 = asst_call("ugc_get_item_catalog", args)
    result = scene.catalog_search(en, lim)
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, result),
            asst_text(_render_catalog(zh, result))]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
                                       "tools_used": ["ugc_get_item_catalog"], "query": query}}


def proto_paint_brushes_opts(scene, rng):
    """A2:查贴图笔刷 + keyword 可选参(此前 0 覆盖)。"""
    kw, zh = rng.choice([("wood", "木纹"), ("metal", "金属"), ("stone", "石材"), ("fabric", "布艺")])
    query = rng.choice(["查下和{z}相关的贴图笔刷", "有哪些{z}材质的笔刷", "筛选{z}类贴图刷子"]).format(z=zh)
    a1, c1 = asst_call("ugc_query_paint_brushes", {"keyword": kw})
    result = scene.paint_brushes()
    msgs = [msg_system(), msg_user(query), a1, msg_tool(c1, result),
            asst_text(_render_paint_brushes(result))]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
                                       "tools_used": ["ugc_query_paint_brushes"], "query": query}}


def proto_scene_capture_opts(scene, rng):
    """A2:场景视觉分析 + max_image_width/jpeg_quality 可选参(此前 0 覆盖)。"""
    query = rng.choice(["用高清一点分析下眼前场景的装修风格", "清晰点看看当前画面的布局和风格"])
    a1, c1 = asst_call("ugc_analyze_scene_capture",
                       {"prompt": "分析当前场景的装修风格与布局",
                        "max_image_width": rng.choice([1280, 1536]),
                        "jpeg_quality": rng.choice([85, 90, 95])})
    msgs = [msg_system(), msg_user(query), a1,
            msg_tool(c1, {"status": "captured", "message": "Captured scene image."}),
            asst_text("已用更高清晰度捕获当前画面，正在结合视觉信息分析装修风格与布局。")]
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "simple",
                                       "tools_used": ["ugc_analyze_scene_capture"], "query": query}}


def proto_query_area_full_params(scene, rng):
    """A1+A2:模糊空间 -> player_context -> query_by_area(6 参数; limit/level/use_svo_filter 此前 0 覆盖)。"""
    kind_id = rng.choice([2001, 2002, 2015])
    query = rng.choice(["用建筑层级、开SVO过滤查下我周围的椅子，半径500最多20个",
                        "我附近(建筑级、开SVO)有哪些家具，范围500以内取20条"])
    pc = scene.player_context()
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_get_player_context", {})
    msgs += [a1, msg_tool(c1, pc)]
    args = {"center": pc["nearby_center"], "radius": 500, "item_table_id": kind_id,
            "limit": 20, "level": "building", "use_svo_filter": True}
    a2, c2 = asst_call("ugc_query_entities_by_area", args)
    area = scene.query_by_area(pc["nearby_center"], 500, kind_id)
    msgs += [a2, msg_tool(c2, area)]
    n = area.get("total_count", 0)
    msgs.append(asst_text("已按建筑层级+SVO过滤查询，你附近 500 单位范围内共有 **{}** 个目标实体。".format(n)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_get_player_context", "ugc_query_entities_by_area"], "query": query}}


def proto_place_full_params(scene, rng):
    """A1:放置链，place 调用带 4 个顶层参数(surface_index/placement_category/item_label 此前少覆盖)。"""
    qres = scene.query_by_type(2002)
    if not qres["entities"]:
        return proto_place_chain(scene, rng)
    target = qres["entities"][0]
    uid = target["unique_id"]
    query = rng.choice(["在那张桌子的顶面靠边摆个花瓶", "桌面顶部靠边放一个花瓶"])
    msgs = [msg_system(), msg_user(query)]
    a1, c1 = asst_call("ugc_query_entities_by_type", {"item_table_id": 2002})
    msgs += [a1, msg_tool(c1, qres)]
    a2, c2 = asst_call("ugc_get_entity_detail", {"unique_id": uid})
    msgs += [a2, msg_tool(c2, scene.entity_detail(uid))]
    a3, c3 = asst_call("ugc_get_item_catalog", {"text": "vase", "limit": 5})
    msgs += [a3, msg_tool(c3, scene.catalog_search("vase", 5))]
    place_args = {"target_entity_id": uid, "surface_index": 0, "placement_category": "top",
                  "items": [{"item_table_id": 2022, "item_label": "vase", "yaw": 0}]}
    a4, c4 = asst_call("ugc_place_on_surface", place_args)
    msgs += [a4, msg_tool(c4, scene.place_result(uid, [{"item_table_id": 2022}]))]
    msgs.append(asst_text("已将花瓶按顶面(surface_index=0)靠边参数摆放到 unique_id={} 的桌子上。".format(uid)))
    return {"messages": msgs, "meta": {"category": "A", "difficulty": "multi",
            "tools_used": ["ugc_query_entities_by_type", "ugc_get_entity_detail",
                           "ugc_get_item_catalog", "ugc_place_on_surface"], "query": query}}


# ============ DPO 分叉原型 ============
# 返回 {"prompt":[...], "chosen":[...], "rejected":[...], "meta":{...}}
# prompt 为共享前缀(到分叉前); chosen/rejected 从分叉点开始。

def dpo_should_ask(scene, rng):
    """该问不问:模糊请求 -> chosen=ask_user, rejected=瞎猜执行。"""
    query = "把那个弄好看点"
    prompt = [msg_system(), msg_user(query)]
    chosen, _ = asst_ask_user("你想美化哪个区域或物体？", ["客厅", "整个家", "某件家具"])
    bad, bc = asst_call("ugc_paint_color_surface",
                        {"unique_id": 9999, "surface_name": "default",
                         "color_params": {"custom_color1": "#FF8800"}})
    rejected = [bad, msg_tool(bc, {"error": "Entity not found: unique_id=9999"})]
    return {"prompt": prompt, "chosen": [chosen], "rejected": rejected,
            "meta": {"type": "should_ask", "query": query, "chosen_tools": ["ask_user"]}}


def dpo_id_hallucination(scene, rng):
    """ID 幻觉:用户给 item_table_id, chosen=先查拿 unique_id, rejected=把 item_table_id 当 unique_id 直接删。"""
    itid = rng.choice([2001, 2002, 2010, 2021])
    # 措辞与评测集(如"把 id 2002 的那张桌子删掉")刻意区分,避免泄漏
    tmpl = rng.choice([
        "编号 {n} 的家具帮我移除掉",
        "把物品 {n} 这一类的都清掉",
        "删一下配置 id 为 {n} 的那个家具",
        "id={n} 的家具不想要了，去掉",
    ])
    query = tmpl.format(n=itid)
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call("ugc_query_entities_by_type", {"item_table_id": itid})
    chosen = [good, msg_tool(gc, scene.query_by_type(itid))]
    bad, bc = asst_call("ugc_delete_entity", {"unique_id": itid})  # 把 item_table_id 当 unique_id
    rejected = [bad, msg_tool(bc, {"error": "Entity not found: unique_id={}".format(itid)})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "id_hallucination", "query": query, "item_table_id": itid, "chosen_tools": ["ugc_query_entities_by_type"]}}


def dpo_place_vs_create(scene, rng):
    """错选工具:在桌上摆东西, chosen=先查再 place, rejected=直接 create 猜坐标。"""
    query = "在桌子上放个台灯"
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call("ugc_query_entities_by_type", {"item_table_id": 2002})
    chosen = [good, msg_tool(gc, scene.query_by_type(2002))]
    bad, bc = asst_call("ugc_create_entity",
                        {"item_table_id": 2015, "location": {"x": 100, "y": 50, "z": 75}})
    rejected = [bad, msg_tool(bc, scene.create_result(2015, {"x": 100, "y": 50, "z": 75}))]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "place_vs_create", "query": query, "chosen_tools": ["ugc_query_entities_by_type"]}}


def dpo_skip_dependency(scene, rng):
    """跳过前置依赖:染色, chosen=先 query_paint_surfaces, rejected=直接 paint 编 surface_name。"""
    ent = scene.pick_entity(item_table_id=1002) or scene.pick_entity()
    uid = ent["unique_id"]
    query = "给那面墙刷成蓝色"
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call("ugc_query_entities_by_type", {"item_table_id": 1002})
    chosen = [good, msg_tool(gc, scene.query_by_type(1002))]
    bad, bc = asst_call("ugc_paint_color_surface",
                        {"unique_id": uid, "surface_name": "main",
                         "color_params": {"custom_color1": "#0000FF"}})
    rejected = [bad, msg_tool(bc, {"error": "surface 'main' not found; query paint surfaces first"})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "skip_dependency", "query": query, "chosen_tools": ["ugc_query_entities_by_type"]}}


def dpo_over_ask(scene, rng):
    """过度追问(反向):"附近的椅子"本可自查, chosen=player_context自查, rejected=ask_user 过度追问。"""
    query = "我附近有什么椅子"
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call("ugc_get_player_context", {})
    chosen = [good, msg_tool(gc, scene.player_context())]
    bad, bc = asst_ask_user("请问“附近”是指多大范围？", ["1米", "5米", "整个房间"])
    rejected = [bad, msg_tool(bc, {"answer": "5米"})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "over_ask", "query": query, "chosen_tools": ["ugc_get_player_context"]}}


def dpo_format_required(scene, rng):
    """格式/必填:检索花瓶, chosen=text+limit, rejected=给text漏limit。"""
    query = "目录里有哪些花瓶"
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call("ugc_get_item_catalog", {"text": "vase", "limit": 5})
    chosen = [good, msg_tool(gc, scene.catalog_search("vase", 5))]
    bad, bc = asst_call("ugc_get_item_catalog", {"text": "vase"})  # 漏 limit
    rejected = [bad, msg_tool(bc, {"error": "The 'limit' parameter is required when 'text' is provided."})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "format_required", "query": query, "chosen_tools": ["ugc_get_item_catalog"]}}


def dpo_oob_tool(scene, rng):
    """越界/幻觉工具名:chosen=用已注册工具, rejected=调编造的工具名。"""
    query = "撤销刚才的操作"
    prompt = [msg_system(), msg_user(query)]
    chosen = [asst_text("运行时没有 AI 撤销工具；如需恢复，我可以用反向操作（例如重新创建被删对象）。请告诉我要恢复什么。")]
    bad, bc = asst_call("ugc_undo", {})  # 不存在的工具
    rejected = [bad, msg_tool(bc, {"error": "Tool 'ugc_undo' is not available."})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "oob_tool", "query": query, "chosen_tools": []}}


# ---- A4: 参数 None-dump 负例(分布外格式坍缩) ----
# 全局参数名频率池(降序),复现实测崩坏输出"枚举顺序=全局参数频率"指纹:
# item_table_id -> unique_id -> text -> limit -> ...
_NONE_DUMP_POOL = [
    "item_table_id", "unique_id", "text", "limit", "location",
    "target_entity_id", "surface_name", "surface_index", "items",
    "center", "radius", "new_location", "color_params", "texture_brush_id",
    "category", "include_details", "surface_type", "level", "use_svo_filter",
    "prompt", "question", "options", "description", "subagent_type",
    "include_empty_types",
]
# 各工具 schema 的合法参数名(用于剔除"其实属于该工具"的键,保证 rejected 里全是越界键)。
_TOOL_PROPS = {
    t["function"]["name"]: set(
        (t["function"].get("parameters", {}).get("properties", {}) or {}).keys())
    for t in toolset.FULL_TOOLS
}
# None-dump 目标工具族:(query, tool, correct_args)。覆盖无参/单参/目录三类高频调用。
_NONE_DUMP_CASES = [
    ("屋里现在总共有多少件物品啊", "ugc_get_scene_summary", {"include_item_unique_counts": True}),
    ("给我一份当前场景的摘要", "ugc_get_scene_summary", {}),
    ("我此刻站在什么位置、朝向哪边", "ugc_get_player_context", {}),
    ("把当前可用的 skill 都列出来", "list_skills", {}),
    ("现在用的是哪个引擎版本", "unreal_info", {}),
    ("在物品目录里检索一下花瓶", "ugc_get_item_catalog", {"text": "vase", "limit": 5}),
]


def dpo_param_none_dump(scene, rng):
    """A4 核心负例:参数 None-dump(分布外格式坍缩)。
    chosen=正确的最小合法调用; rejected=同一正确工具,但枚举一批越界参数、值全填 None
    (经训练模板 args_value|string 渲染即字面 'None',精确复现 SFT 崩坏输出)。
    作用:给 DPO 注入"参数必须属于当前工具"的区分性负信号——纯 SFT 正例下该约束
    是"免费满足"的 spurious 特征、无梯度可学,负例对是唯一直接对冲手段。"""
    query, tool, correct = rng.choice(_NONE_DUMP_CASES)
    prompt = [msg_system(), msg_user(query)]
    good, gc = asst_call(tool, dict(correct))
    chosen = [good, msg_tool(gc, {"status": "success"})]
    schema_keys = _TOOL_PROPS.get(tool, set())
    k = rng.randint(7, 15)
    oob = [p for p in _NONE_DUMP_POOL if p not in schema_keys][:k]
    bad_args = {p: None for p in oob}   # 先放越界 None 键(保持频率序)
    bad_args.update(correct)            # 再补该工具唯一真参(如 include_item_unique_counts=True)
    bad, bc = asst_call(tool, bad_args)
    rejected = [bad, msg_tool(bc, {"error": (
        "Invalid arguments for {}: unexpected fields {}; "
        "declared parameters expected typed values, got 'None'.").format(tool, oob[:6])})]
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected,
            "meta": {"type": "param_none_dump", "query": query, "chosen_tools": [tool]}}
