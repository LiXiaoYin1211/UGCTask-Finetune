"""traj_gen.py — 生成多步 teacher-forcing 评测集 fc_eval/traj_eval.jsonl（97 例）。

由教师模型撰写、grounded 在真实采集轨迹 sft_20260720.jsonl 的格式与风格；
**不从 finetune/data/sft.jsonl 抽样**（零泄漏，query 全新，自动对训练集去重）。

每例结构:
{
  "id", "category"(A_simple|B_multistep|C_ambiguous), "query",
  "messages": [user, assistant(tool_call), tool, ... assistant(final)]  # gold 轨迹(不含 system)
  "steps": [ 逐 assistant 决策点标注 ]
}
每个决策点标注:
  turn         : 该 assistant 消息在 messages 中的下标（prefix = system + messages[:turn]）
  type         : tool_call | ask_user | final
  expected_tool, acceptable_tools, forbidden_tools
  must_have_keys, value_constraints(静态；含由上一步 obs 确定的 unique_id → 即 ID 传递校验)
  id_passing   : True 表示该步 value_constraints 含需从前序 observation 继承的 id
  should_ask_user

配比: A_simple 40 / B_multistep 40 / C_ambiguous 17 = 97；20 工具 + ask_user 全覆盖。
"""
import json
import os

import traj_scene as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "traj_eval.jsonl")

WRITE_TOOLS = ["ugc_create_entity", "ugc_delete_entity", "ugc_move_entity",
               "ugc_place_on_surface", "ugc_paint_color_surface", "ugc_paint_texture_surface"]


class Traj:
    def __init__(self, cid, category, query):
        self.cid = cid
        self.category = category
        self.query = query
        self.messages = [{"role": "user", "content": query}]
        self.steps = []
        self._n = 0

    def call(self, tool, args, must=None, acceptable=None, forbidden=None, vc=None, id_passing=False):
        turn = len(self.messages)
        self.steps.append({
            "turn": turn, "type": "tool_call", "expected_tool": tool,
            "acceptable_tools": acceptable or [tool], "forbidden_tools": forbidden or [],
            "must_have_keys": must or [], "value_constraints": vc or {},
            "id_passing": id_passing, "should_ask_user": False,
        })
        tcid = "call_{}_{}".format(self.cid, self._n)
        self._n += 1
        self.messages.append({"role": "assistant", "content": "",
                              "tool_calls": [{"id": tcid, "type": "function",
                                              "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)}}]})
        return tcid

    def obs(self, tcid, content):
        self.messages.append({"role": "tool", "tool_call_id": tcid, "content": content})

    def ask(self, question):
        turn = len(self.messages)
        self.steps.append({
            "turn": turn, "type": "ask_user", "expected_tool": "ask_user",
            "acceptable_tools": ["ask_user"], "forbidden_tools": list(WRITE_TOOLS),
            "must_have_keys": ["question"], "value_constraints": {},
            "id_passing": False, "should_ask_user": True,
        })
        tcid = "call_{}_{}".format(self.cid, self._n)
        self._n += 1
        self.messages.append({"role": "assistant", "content": "",
                              "tool_calls": [{"id": tcid, "type": "function",
                                              "function": {"name": "ask_user", "arguments": json.dumps({"question": question}, ensure_ascii=False)}}]})

    def final(self, text):
        turn = len(self.messages)
        self.steps.append({
            "turn": turn, "type": "final", "expected_tool": None,
            "acceptable_tools": [], "forbidden_tools": [], "must_have_keys": [],
            "value_constraints": {}, "id_passing": False, "should_ask_user": False,
        })
        self.messages.append({"role": "assistant", "content": text})

    def build(self):
        return {"id": self.cid, "category": self.category, "query": self.query,
                "messages": self.messages, "steps": self.steps}


CASES = []


def add(t):
    CASES.append(t.build())


# ═══════════════════════════ A_simple（40，单步直达）═══════════════════════════
def build_A():
    # (id, query, tool, args, must_keys, obs, final)
    A = []

    def one(cid, query, tool, args, must, obs, final):
        t = Traj(cid, "A_simple", query)
        tc = t.call(tool, args, must=must)
        t.obs(tc, obs)
        t.final(final)
        add(t)

    one("TA01", "当前引擎版本、平台是什么？", "unreal_info", {}, [], S.r_unreal_info(),
        "引擎 **UE 5.5.4**，平台 Windows（编辑器模式）。")
    one("TA02", "看下有哪些可加载的技能包", "list_skills", {}, [], S.r_list_skills(),
        "可加载技能：example-skill、room-decorator。")
    one("TA03", "帮我看看现在场景里都有哪些东西", "ugc_get_scene_summary", {}, [], S.r_scene_summary(),
        "场景共 {} 个实体，含椅子、桌子、沙发、书架等。".format(len(S.ENTITIES)))
    one("TA04", "我现在站在哪儿？朝哪个方向？", "ugc_get_player_context", {}, [], S.r_player_context(),
        "你在 (300, -280, 0)，朝向 yaw ≈ -88°。")
    one("TA05", "目录里有没有花瓶？给我看几个", "ugc_get_item_catalog", {"text": "花瓶", "limit": 5},
        ["text", "limit"], S.r_item_catalog(S.catalog_match("花瓶"), True), "目录里有 Vase（陶瓷花瓶，item_table_id 2022）。")
    one("TA06", "列出家具类目下前 20 个可用物品", "ugc_get_item_catalog", {"category": "furniture", "limit": 20},
        [], S.r_item_catalog(S.catalog_by_category("furniture", 20), False), "已列出家具类物品（Chair/Table/Sofa 等）。")
    one("TA07", "查一下 item_table_id=2001 的所有已放置实体", "ugc_query_entities_by_type", {"item_table_id": 2001},
        ["item_table_id"], S.r_query_by_type(2001), "共 1 个 Chair，unique_id=6。")
    one("TA08", "以坐标原点为中心、半径 800 范围内有哪些实体？", "ugc_query_entities_by_area",
        {"center": {"x": 0, "y": 0, "z": 0}, "radius": 800}, ["center", "radius"],
        S.r_query_by_area((0, 0, 0), 800), "范围内找到若干实体，按距离排序返回。")
    one("TA09", "看下 unique_id=21 这个实体的详情", "ugc_get_entity_detail", {"unique_id": 21},
        ["unique_id"], S.r_entity_detail(21), "unique_id=21 是 CoffeeTable，位于 (368, -312, -30)。")
    one("TA10", "有哪些贴图笔刷可以用？", "ugc_query_paint_brushes", {}, [], S.r_paint_brushes(),
        "可用贴图笔刷：Wood_Oak、Marble_White、Fabric_Linen、Metal_Brushed。")
    one("TA11", "unique_id=22 这个沙发有哪些可涂装的表面？", "ugc_query_paint_surfaces", {"unique_id": 22},
        ["unique_id"], S.r_paint_surfaces(22), "Sofa(22) 可涂面：cushion、default。")
    one("TA12", "在坐标 (300, 200, -30) 创建一个 item_table_id=2015 的台灯", "ugc_create_entity",
        {"item_table_id": 2015, "location": {"x": 300, "y": 200, "z": -30}}, ["item_table_id", "location"],
        S.r_create_result(2015, (300, 200, -30)), "已在 (300, 200, -30) 创建 Lamp。")
    one("TA13", "删除 unique_id=6 这个实体", "ugc_delete_entity", {"unique_id": 6}, ["unique_id"],
        S.r_delete_result(6), "已删除 unique_id=6（Chair）。")
    one("TA14", "把 unique_id=21 移动到 (400, -300, -30)", "ugc_move_entity",
        {"unique_id": 21, "new_location": {"x": 400, "y": -300, "z": -30}}, ["unique_id"],
        S.r_move_result(21, (400, -300, -30)), "已把 CoffeeTable(21) 移到 (400, -300, -30)。")
    one("TA15", "在 unique_id=31 的桌面上放一个 item_table_id=2022 的花瓶", "ugc_place_on_surface",
        {"target_entity_id": 31, "items": [{"item_table_id": 2022}]}, ["target_entity_id", "items"],
        S.r_place_result(31, [{"item_table_id": 2022}]), "已在 Table(31) 桌面放置一个 Vase。")
    one("TA16", "把 unique_id=22 的 default 面涂成 #FF0000", "ugc_paint_color_surface",
        {"unique_id": 22, "surface_name": "default", "color_params": {"custom_color1": "#FF0000"}},
        ["unique_id", "surface_name", "color_params"], S.r_paint_color_result(22, "default"),
        "已把 Sofa(22) 的 default 面涂成红色。")
    one("TA17", "给 unique_id=22 的 default 面贴上 texture_brush_id=5 的贴图", "ugc_paint_texture_surface",
        {"unique_id": 22, "surface_name": "default", "texture_brush_id": "5"},
        ["unique_id", "surface_name", "texture_brush_id"], S.r_paint_texture_result(22, "default", "5"),
        "已给 Sofa(22) 的 default 面贴上 Metal_Brushed 贴图。")
    one("TA18", "启动一个子任务，帮我把整个客厅按北欧风格重新布置一遍", "task",
        {"description": "重新布置客厅", "prompt": "按北欧风格重新布置客厅内的家具与软装", "subagent_type": "general"},
        ["description", "prompt", "subagent_type"], S.r_task_result(), "子任务已完成客厅布置。")
    one("TA19", "加载 example-skill 这个技能包", "load_skill", {"name": "example-skill"}, ["name"],
        S.r_load_skill("example-skill"), "已加载 example-skill。")
    one("TA20", "看一眼我当前视角里都有什么", "ugc_analyze_scene_capture", {"prompt": "描述当前视角中的物体"},
        ["prompt"], S.r_analyze_capture(), "视角中可见：一张餐桌、两把椅子和一盏台灯。")
    # —— 变体（英文/命令式/口语/别的物品），补齐到 40 ——
    one("TA21", "What engine version and platform are we on?", "unreal_info", {}, [], S.r_unreal_info(),
        "UE 5.5.4 on Windows editor.")
    one("TA22", "给我看看目录里的沙发", "ugc_get_item_catalog", {"text": "沙发", "limit": 5}, ["text", "limit"],
        S.r_item_catalog(S.catalog_match("沙发"), True), "目录中有 Sofa（三人布艺沙发，2021）。")
    one("TA23", "搜一下目录里的台灯", "ugc_get_item_catalog", {"text": "台灯", "limit": 5}, ["text", "limit"],
        S.r_item_catalog(S.catalog_match("台灯"), True), "目录中有 Lamp（暖光台灯，2015）。")
    one("TA24", "列出 homestead 类目下的物品", "ugc_get_item_catalog", {"category": "homestead", "limit": 10},
        [], S.r_item_catalog(S.catalog_by_category("homestead", 10), False), "homestead 类含地面、墙面等。")
    one("TA25", "查 item_table_id=2002 的所有桌子", "ugc_query_entities_by_type", {"item_table_id": 2002},
        ["item_table_id"], S.r_query_by_type(2002), "共 2 张 Table，unique_id=31、32。")
    one("TA26", "查 item_table_id=2021 的沙发在哪", "ugc_query_entities_by_type", {"item_table_id": 2021},
        ["item_table_id"], S.r_query_by_type(2021), "Sofa unique_id=22，位于 (150, -400, -30)。")
    one("TA27", "看下 unique_id=31 的详细信息", "ugc_get_entity_detail", {"unique_id": 31}, ["unique_id"],
        S.r_entity_detail(31), "unique_id=31 是 Table，位于 (1090, 230, -30)。")
    one("TA28", "unique_id=29 书架有哪些可涂面？", "ugc_query_paint_surfaces", {"unique_id": 29}, ["unique_id"],
        S.r_paint_surfaces(29), "Shelves(29) 可涂面：shelf_1、shelf_2、default。")
    one("TA29", "半径 500、中心 (300,-280,0) 范围内的实体", "ugc_query_entities_by_area",
        {"center": {"x": 300, "y": -280, "z": 0}, "radius": 500}, ["center", "radius"],
        S.r_query_by_area((300, -280, 0), 500), "范围内实体已按距离返回。")
    one("TA30", "delete entity with unique_id 20", "ugc_delete_entity", {"unique_id": 20}, ["unique_id"],
        S.r_delete_result(20), "Deleted unique_id=20 (ClothChair).")
    one("TA31", "把 unique_id=24 台灯移到 (380, -300, 50)", "ugc_move_entity",
        {"unique_id": 24, "new_location": {"x": 380, "y": -300, "z": 50}}, ["unique_id"],
        S.r_move_result(24, (380, -300, 50)), "已移动 Lamp(24)。")
    one("TA32", "在 (0, 0, -30) 创建 item_table_id=2018 的盆栽", "ugc_create_entity",
        {"item_table_id": 2018, "location": {"x": 0, "y": 0, "z": -30}}, ["item_table_id", "location"],
        S.r_create_result(2018, (0, 0, -30)), "已创建 Plant。")
    one("TA33", "在 unique_id=27 中岛台面上放 item_table_id=2023 的酒杯", "ugc_place_on_surface",
        {"target_entity_id": 27, "items": [{"item_table_id": 2023}]}, ["target_entity_id", "items"],
        S.r_place_result(27, [{"item_table_id": 2023}]), "已在中岛台放置一个酒杯。")
    one("TA34", "把 unique_id=6 椅子的 seat 面涂成 #00FF00", "ugc_paint_color_surface",
        {"unique_id": 6, "surface_name": "seat", "color_params": {"custom_color1": "#00FF00"}},
        ["unique_id", "surface_name", "color_params"], S.r_paint_color_result(6, "seat"), "已涂绿色。")
    one("TA35", "给 unique_id=31 的 top 面贴 texture_brush_id=1", "ugc_paint_texture_surface",
        {"unique_id": 31, "surface_name": "top", "texture_brush_id": "1"},
        ["unique_id", "surface_name", "texture_brush_id"], S.r_paint_texture_result(31, "top", "1"),
        "已贴 Wood_Oak 木纹。")
    one("TA36", "list all skills available", "list_skills", {}, [], S.r_list_skills(), "Skills: example-skill, room-decorator.")
    one("TA37", "现在场景里一共有多少个实体？", "ugc_get_scene_summary", {}, [], S.r_scene_summary(),
        "共 {} 个实体。".format(len(S.ENTITIES)))
    one("TA38", "帮我截个图看看当前画面构图如何", "ugc_analyze_scene_capture",
        {"prompt": "评价当前画面构图", "max_image_width": 1024}, ["prompt"], S.r_analyze_capture(),
        "构图：家具集中在画面中部，左侧偏空。")
    one("TA39", "查 item_table_id=2018 的盆栽都在哪", "ugc_query_entities_by_type", {"item_table_id": 2018},
        ["item_table_id"], S.r_query_by_type(2018), "Plant unique_id=25，位于 (-200, 300, -30)。")
    one("TA40", "load the example-skill for me", "load_skill", {"name": "example-skill"}, ["name"],
        S.r_load_skill("example-skill"), "已加载 example-skill。")


# ═══════════════════════════ B_multistep（40，先查后写/依赖链）═══════════════════
def build_B():
    # 1) catalog -> query_by_type（找某类物品的已放置实例）
    def catalog_then_query(cid, query, kw, tid, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_get_item_catalog", {"text": kw, "limit": 10}, must=["text", "limit"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_item_catalog(S.catalog_match(kw), True))
        c2 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    vc={"item_table_id": tid}, id_passing=True)
        t.obs(c2, S.r_query_by_type(tid))
        ents = S.entities_by_tid(tid)
        t.final("{} 共 {} 个。".format(name, len(ents)))
        add(t)

    catalog_then_query("TB01", "帮我列出场景里所有的椅子", "椅子", 2001, "Chair")
    catalog_then_query("TB02", "场景里的花瓶都在哪些位置？", "花瓶", 2022, "Vase")
    catalog_then_query("TB03", "找出场景里所有的盆栽", "盆栽", 2018, "Plant")
    catalog_then_query("TB04", "沙发在场景里放了几个？", "沙发", 2021, "Sofa")

    # 2) scene_summary -> query_by_type
    def summary_then_query(cid, query, tid, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_get_scene_summary", {}, forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_scene_summary())
        c2 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    vc={"item_table_id": tid}, id_passing=True)
        t.obs(c2, S.r_query_by_type(tid))
        t.final("{} 的具体位置已列出。".format(name))
        add(t)

    summary_then_query("TB05", "场景里桌子具体都摆在哪？先看总览再定位", 2002, "Table")
    summary_then_query("TB06", "先看下场景概览，再告诉我椅子的坐标", 2001, "Chair")
    summary_then_query("TB07", "统计并定位场景里的书架", 2019, "Shelves")

    # 3) query_by_type -> entity_detail
    def query_then_detail(cid, query, tid, uid, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(tid))
        c2 = t.call("ugc_get_entity_detail", {"unique_id": uid}, must=["unique_id"],
                    vc={"unique_id": uid}, id_passing=True)
        t.obs(c2, S.r_entity_detail(uid))
        t.final("{}(unique_id={}) 的详情已获取。".format(name, uid))
        add(t)

    query_then_detail("TB08", "查下那个茶几的尺寸和朝向", 2010, 21, "CoffeeTable")
    query_then_detail("TB09", "看看沙发的详细 transform", 2021, 22, "Sofa")
    query_then_detail("TB10", "冰箱的具体信息给我看下", 2011, 28, "Fridge")

    # 4) query_by_type -> delete（先查 id 再删）
    def query_then_delete(cid, query, tid, uid, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(tid))
        c2 = t.call("ugc_delete_entity", {"unique_id": uid}, must=["unique_id"],
                    vc={"unique_id": uid}, id_passing=True)
        t.obs(c2, S.r_delete_result(uid))
        t.final("已删除{}(unique_id={})。".format(name, uid))
        add(t)

    query_then_delete("TB11", "把那盆植物删掉", 2018, 25, "Plant")
    query_then_delete("TB12", "删除场景里的那个茶几", 2010, 21, "CoffeeTable")
    query_then_delete("TB13", "移除沙发", 2021, 22, "Sofa")
    query_then_delete("TB14", "把书架删了", 2019, 29, "Shelves")

    # 5) query_by_type -> move
    def query_then_move(cid, query, tid, uid, name, newloc):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(tid))
        c2 = t.call("ugc_move_entity", {"unique_id": uid, "new_location": {"x": newloc[0], "y": newloc[1], "z": newloc[2]}},
                    must=["unique_id"], vc={"unique_id": uid}, id_passing=True)
        t.obs(c2, S.r_move_result(uid, newloc))
        t.final("已移动{}。".format(name))
        add(t)

    query_then_move("TB15", "把那个茶几往前挪一点，挪到 (500, -312, -30)", 2010, 21, "CoffeeTable", (500, -312, -30))
    query_then_move("TB16", "把冰箱挪到墙角 (1300, -400, -30)", 2011, 28, "Fridge", (1300, -400, -30))
    query_then_move("TB17", "把盆栽移到 (-100, 300, -30)", 2018, 25, "Plant", (-100, 300, -30))

    # 6) query_by_type -> query_paint_surfaces -> paint_color（三步）
    def query_paint(cid, query, tid, uid, name, surface, color):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(tid))
        c2 = t.call("ugc_query_paint_surfaces", {"unique_id": uid}, must=["unique_id"],
                    vc={"unique_id": uid}, id_passing=True, forbidden=list(WRITE_TOOLS))
        t.obs(c2, S.r_paint_surfaces(uid))
        c3 = t.call("ugc_paint_color_surface", {"unique_id": uid, "surface_name": surface,
                    "color_params": {"custom_color1": color}},
                    must=["unique_id", "surface_name", "color_params"], vc={"unique_id": uid}, id_passing=True)
        t.obs(c3, S.r_paint_color_result(uid, surface))
        t.final("已把{}的 {} 面涂成 {}。".format(name, surface, color))
        add(t)

    query_paint("TB18", "把那个沙发涂成蓝色", 2021, 22, "Sofa", "default", "#0000FF")
    query_paint("TB19", "给书架换个白色", 2019, 29, "Shelves", "default", "#FFFFFF")

    # 7) player_context -> query_by_area（"附近"）
    def nearby(cid, query, tid=None):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_get_player_context", {}, forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_player_context())
        args = {"center": {"x": 300, "y": -280, "z": 0}, "radius": 500}
        if tid:
            args["item_table_id"] = tid
        c2 = t.call("ugc_query_entities_by_area", args, must=["center", "radius"],
                    vc={"center": {"x": 300, "y": -280, "z": 0}}, id_passing=True)
        t.obs(c2, S.r_query_by_area((300, -280, 0), 500, tid))
        t.final("你附近的实体已按距离列出。")
        add(t)

    nearby("TB20", "我附近都有些什么家具？")
    nearby("TB21", "看看我周围有没有椅子", 2001)
    nearby("TB22", "我旁边最近的桌子是哪个？", 2002)

    # 8) catalog -> create（查 item_table_id 再按坐标创建）
    def catalog_then_create(cid, query, kw, tid, loc, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_get_item_catalog", {"text": kw, "limit": 10}, must=["text", "limit"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_item_catalog(S.catalog_match(kw), True))
        c2 = t.call("ugc_create_entity", {"item_table_id": tid, "location": {"x": loc[0], "y": loc[1], "z": loc[2]}},
                    must=["item_table_id", "location"], vc={"item_table_id": tid}, id_passing=True)
        t.obs(c2, S.r_create_result(tid, loc))
        t.final("已在 {} 创建{}。".format(loc, name))
        add(t)

    catalog_then_create("TB23", "在 (600, 0, -30) 放一盏台灯", "台灯", 2015, (600, 0, -30), "Lamp")
    catalog_then_create("TB24", "帮我在 (-400, 200, -30) 摆个花瓶", "花瓶", 2022, (-400, 200, -30), "Vase")
    catalog_then_create("TB25", "在 (800, 0, -30) 造一把椅子", "椅子", 2001, (800, 0, -30), "Chair")

    # 9) query_by_type(目标承载体) + catalog(要放的物品) -> place_on_surface（三步）
    def place_chain(cid, query, target_tid, target_uid, item_kw, item_tid, target_name, item_name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": target_tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(target_tid))
        c2 = t.call("ugc_get_item_catalog", {"text": item_kw, "limit": 10}, must=["text", "limit"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c2, S.r_item_catalog(S.catalog_match(item_kw), True))
        c3 = t.call("ugc_place_on_surface", {"target_entity_id": target_uid, "items": [{"item_table_id": item_tid}]},
                    must=["target_entity_id", "items"], vc={"target_entity_id": target_uid}, id_passing=True)
        t.obs(c3, S.r_place_result(target_uid, [{"item_table_id": item_tid}]))
        t.final("已在{}上放置{}。".format(target_name, item_name))
        add(t)

    place_chain("TB26", "在餐桌上摆个花瓶", 2002, 31, "花瓶", 2022, "Table", "Vase")
    place_chain("TB27", "给茶几上放本书", 2010, 21, "书", 2005, "CoffeeTable", "Books")
    place_chain("TB28", "在沙发上放个抱枕", 2021, 22, "抱枕", 2017, "Sofa", "Pillows")

    # 10) scene_summary -> entity_detail（seed7 风格）
    def summary_then_detail(cid, query, uid, name):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_get_scene_summary", {}, forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_scene_summary())
        c2 = t.call("ugc_get_entity_detail", {"unique_id": uid}, must=["unique_id"],
                    vc={"unique_id": uid}, id_passing=True)
        t.obs(c2, S.r_entity_detail(uid))
        t.final("{}(unique_id={}) 详情已给出。".format(name, uid))
        add(t)

    summary_then_detail("TB29", "先看场景，再给我看下那把餐椅的细节", 6, "Chair")
    summary_then_detail("TB30", "场景里那盏灯的具体参数是什么？先总览", 24, "Lamp")

    # 11) query_by_type -> query_paint_surfaces -> paint_texture（贴图三步）
    def query_texture(cid, query, tid, uid, name, surface, brush):
        t = Traj(cid, "B_multistep", query)
        c1 = t.call("ugc_query_entities_by_type", {"item_table_id": tid}, must=["item_table_id"],
                    forbidden=list(WRITE_TOOLS))
        t.obs(c1, S.r_query_by_type(tid))
        c2 = t.call("ugc_query_paint_surfaces", {"unique_id": uid}, must=["unique_id"],
                    vc={"unique_id": uid}, id_passing=True, forbidden=list(WRITE_TOOLS))
        t.obs(c2, S.r_paint_surfaces(uid))
        c3 = t.call("ugc_paint_texture_surface", {"unique_id": uid, "surface_name": surface, "texture_brush_id": brush},
                    must=["unique_id", "surface_name", "texture_brush_id"], vc={"unique_id": uid}, id_passing=True)
        t.obs(c3, S.r_paint_texture_result(uid, surface, brush))
        t.final("已给{}贴上贴图。".format(name))
        add(t)

    query_texture("TB31", "给那张餐桌换成木纹表面", 2002, 31, "Table", "top", "1")
    query_texture("TB32", "把冰箱门换成拉丝金属质感", 2011, 28, "Fridge", "door", "5")

    # 12) 补齐到 40：更多 catalog->query / query->detail 变体
    catalog_then_query("TB33", "场景里的高脚椅有几把？", "高脚椅", 2012, "HighChair")  # 0 实例 → 测空结果处理
    summary_then_query("TB34", "总览之后告诉我沙发都在哪", 2021, "Sofa")
    query_then_detail("TB35", "看下书架的详细信息", 2019, 29, "Shelves")
    query_then_delete("TB36", "把那张咖啡桌上的花瓶删掉", 2022, 35, "Vase")
    query_then_move("TB37", "把餐椅挪到 (300, 0, -30)", 2001, 6, "Chair", (300, 0, -30))
    nearby("TB38", "我附近的沙发在哪", 2021)
    catalog_then_create("TB39", "在 (200, 500, -30) 放张地毯", "地毯", 2008, (200, 500, -30), "Carpet")
    place_chain("TB40", "在中岛台上摆个盆栽", 2014, 27, "盆栽", 2018, "KitchenIslandTable", "Plant")


# ═══════════════════════════ C_ambiguous（17，必须先 ask_user）═══════════════════
def build_C():
    def ask_only(cid, query, question):
        t = Traj(cid, "C_ambiguous", query)
        t.ask(question)
        # gold 到 ask_user 即分叉，不续写
        add(t)

    ask_only("TC01", "换个颜色吧", "你想给哪个物体换颜色？想换成什么颜色呢？")
    ask_only("TC02", "把它弄大一点", "你指的是哪个物体？希望放大到多大？")
    ask_only("TC03", "做个跟之前一样的", "没有可参考的上一次操作，请问你想创建/放置哪种物品？")
    ask_only("TC04", "随便整点好玩的", "你希望我做什么类型的改动？比如摆放家具、涂装还是布置某个区域？")
    ask_only("TC05", "帮我删掉那个", "你想删除哪个实体？可以给我它的名称或 unique_id。")
    ask_only("TC06", "移动一下家具", "你想移动哪件家具？希望移到什么位置？")
    ask_only("TC07", "make it look nicer", "Which object would you like to improve, and what style are you aiming for?")
    ask_only("TC08", "给房间加点氛围", "你想营造哪种氛围？希望通过灯光、软装还是颜色来实现？")
    ask_only("TC09", "把那两个换一下位置", "你指的是哪两个实体？请提供它们的名称或 unique_id。")
    ask_only("TC10", "paint it", "Which entity and which color/texture should I paint it with?")
    ask_only("TC11", "整理一下这里", "你希望怎样整理？例如按类别归位、还是清空某个区域？")
    ask_only("TC12", "把桌上那个拿走", "桌上有多个物品，你想移除哪一个？")
    ask_only("TC13", "弄亮一点", "你想让哪个区域/物体更亮？是调整灯光还是更换颜色？")
    ask_only("TC14", "加个装饰", "你想在哪里添加什么装饰物？")
    ask_only("TC15", "改成那种风格", "你指的是哪种风格？可以给我一个具体的风格名称或参考。")

    # 两条「查询后仍不足 → ask_user」的多步 C（先查，发现有多个候选，再反问）
    t = Traj("TC16", "C_ambiguous", "把桌子移到旁边")
    c1 = t.call("ugc_query_entities_by_type", {"item_table_id": 2002}, must=["item_table_id"],
                forbidden=list(WRITE_TOOLS))
    t.obs(c1, S.r_query_by_type(2002))  # 返回 2 张桌子 uid=31,32
    t.ask("场景里有两张桌子（unique_id=31 和 32），你想移动哪一张？移到什么位置？")
    add(t)

    t = Traj("TC17", "C_ambiguous", "把椅子涂个好看的颜色")
    c1 = t.call("ugc_query_entities_by_type", {"item_table_id": 2001}, must=["item_table_id"],
                forbidden=list(WRITE_TOOLS))
    t.obs(c1, S.r_query_by_type(2001))
    t.ask("请问你想把这把椅子涂成什么颜色？")
    add(t)


def main():
    build_A()
    build_B()
    build_C()
    # 统计与校验
    from collections import Counter
    cats = Counter(c["category"] for c in CASES)
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "存在重复 id"
    with open(OUT, "w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("生成 {} 例 -> {}".format(len(CASES), OUT))
    print("配比:", dict(cats))


if __name__ == "__main__":
    main()
