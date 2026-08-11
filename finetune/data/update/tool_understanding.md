# UGC UnrealEngine Agent —— 20 个工具理解自检表

> 批次编号: batch_001
> 生成时间: 2026-07-15
> 说明: SFT Query 生成前的强制自检环节，逐一对齐 20 个工具的参数与用法。

| # | tool_name | 主要参数 | 一句话说明 |
| --- | --- | --- | --- |
| 1 | `ask_user` | `question`(必填, string), `options`(可选, string[]) | 缺参/歧义时向用户反问一个明确问题 |
| 2 | `list_skills` | 无 | 运行时列出可加载的 Skill 目录（name/description/source） |
| 3 | `load_skill` | `name`(必填, string, enum 已注册 skill) | 加载指定 Skill 的完整指令内容，返回 `<skill_content>` 块 |
| 4 | `task` | `description`(必填), `prompt`(必填), `subagent_type`(必填 enum) | 启动子 Agent 会话处理复杂多步任务，返回一段文本总结 |
| 5 | `unreal_info` | 无 | 返回引擎版本 / 项目名 / 项目目录 / 平台 / is_editor 等运行时信息 |
| 6 | `ugc_analyze_scene_capture` | `prompt`(必填), `max_image_width`(256-1536, 默认1024), `jpeg_quality`(40-95, 默认80) | 抓取玩家当前视角 JPEG 附加到会话做多模态视觉分析 |
| 7 | `ugc_get_scene_summary` | `include_empty_types`(可选 bool), `include_item_unique_counts`(可选 bool, 默认 true) | 返回场景内按 item_table_id 聚合的实体计数与 homeland 边界 |
| 8 | `ugc_get_player_context` | 无 | 返回玩家 pawn 世界坐标、朝向 yaw、相机位置/朝向；`nearby_center` 用于"附近"查询 |
| 9 | `ugc_query_entities_by_type` | `item_table_id`(必填 int), `limit`(可选, 默认50, 1-200) | 按物品配置 ID 检索场景中所有已放置的该类实体 |
| 10 | `ugc_query_entities_by_area` | `center`{x,y,z}(必填), `radius`(必填), `item_table_id`(可选), `limit`(可选), `level`(entity/building), `use_svo_filter`(可选) | 以球体范围空间检索实体或建筑，按距离排序 |
| 11 | `ugc_get_entity_detail` | `unique_id`(必填 int) | 返回单实体详情（transform / category / bounds / surfaces 列表） |
| 12 | `ugc_get_item_catalog` | `text`(可选), `category`(可选 homestead/furniture), `include_details`(可选), `surface_type`(可选 int), `limit`(text 存在时必填, 1-50) | 语义/关键词/全量三档检索可用 UGC 物品目录 |
| 13 | `ugc_create_entity` | `item_table_id`(必填), `location`{x,y,z}(必填, cm), `rotation`(可选 pitch/yaw/roll 度) | 按精确世界坐标原子化创建实体，**不自动贴地、不吸附** |
| 14 | `ugc_delete_entity` | `unique_id`(必填) | 删除指定 unique_id 实体 |
| 15 | `ugc_move_entity` | `unique_id`(必填), `new_location`(可选), `new_rotation`(可选) | 修改指定实体位置或朝向，至少给一个新变换字段 |
| 16 | `ugc_place_on_surface` | `target_entity_id`(必填 unique_id), `items`[](必填, 每项含 `item_table_id`, 可选 `offset`{x,y 0~1}, `yaw`), `surface_index`(可选), `item_label`/`placement_category`(top/wall/ceiling)/`surface_context`(可选) | 在已有实体的承载面上批量放置物品（推荐用法，代替 create_entity 落地） |
| 17 | `ugc_query_paint_surfaces` | `unique_id`(必填) | 查询实体可涂装表面（surface_name/current brush/current color） |
| 18 | `ugc_query_paint_brushes` | `texture_brush_id`(可选), `keyword`(可选) | 列出全局可用贴图画笔目录 + ColorBrush 参数 schema |
| 19 | `ugc_paint_color_surface` | `unique_id`(必填), `surface_name`(必填 string), `color_params`{custom_color1..4}(必填, hex `#RRGGBB[AA]`) | 用颜色画笔给指定实体的表面上色 |
| 20 | `ugc_paint_texture_surface` | `unique_id`(必填), `surface_name`(必填), `texture_brush_id`(必填) | 用贴图画笔给指定实体的表面贴贴图 |

## 关键约束提醒（生成 Query 时必须遵守）

1. 所有指向实体的写入类工具都使用 `unique_id` 或 `target_entity_id`，**不是** `entity_id`。
2. `location` 单位为 cm；`rotation` 用 pitch/yaw/roll 度数。
3. 涂装颜色必须为 hex 字符串（如 `#FF0000` / `#RRGGBBAA`），且是 `color_params.custom_color1..4` 结构，不能直接给 `"red"`。
4. `ugc_paint_color_surface` / `ugc_paint_texture_surface` 使用 `surface_name`（字符串，如 `"default"`），不是 index；而 `ugc_place_on_surface` 用 `surface_index`（整数）——二者不能混淆。
5. `ugc_get_item_catalog` 当 `text` 存在时，`limit` 必须提供（1-50）。
6. `ugc_place_on_surface` 是把物品放到已有承载面上的**首选工具**，不要退化到 `ugc_create_entity` 手算坐标。
7. 已从白名单移除：`ugc_get_indoor_info`、`ugc_get_house_info`、`ugc_get_entities_in_view_frustum`、`ugc_search_scene_entities_by_text`、`ugc_generate_pcg_building` 等（仓库内仍有源码，但不在 DataCollection 20 工具集合内）。
