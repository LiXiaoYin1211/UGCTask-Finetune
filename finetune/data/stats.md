# 训练数据统计报告（validate.py 自动生成）

## SFT（1034 条）— 校验通过

| 项 | 值 |
|----|----|
| 总数 | 1034 |
| 与评测集重复 | 0 |
| 校验错误 | 0 |
| 类别配比 | {'A': 684, 'B': 250, 'generic': 100} |
| A 内难度 | {'multi': 325, 'complex': 103, 'simple': 231, 'medium': 25} |
| B 子类(该问:不该问) | {'should_ask': 125, 'should_not_ask': 125} |

### 工具覆盖（升序）

| 工具 | 出现轨迹数 |
|------|-----------|
| ugc_analyze_scene_capture | 11 |
| ugc_query_paint_brushes | 19 |
| unreal_info | 19 |
| task | 22 |
| load_skill | 34 |
| ugc_delete_entity | 41 |
| ugc_paint_color_surface | 44 |
| ugc_paint_texture_surface | 46 |
| ugc_move_entity | 48 |
| list_skills | 49 |
| ugc_get_scene_summary | 61 |
| ugc_place_on_surface | 79 |
| ugc_get_entity_detail | 83 |
| ugc_query_paint_surfaces | 104 |
| ask_user | 126 |
| ugc_create_entity | 142 |
| ugc_query_entities_by_area | 192 |
| ugc_get_item_catalog | 218 |
| ugc_query_entities_by_type | 218 |
| ugc_get_player_context | 249 |

## DPO（1000 对）— 校验通过

| 失败类型 | 对数 | 占比 |
|----------|------|------|
| param_none_dump | 180 | 18% |
| place_vs_create | 140 | 14% |
| should_ask | 180 | 18% |
| id_hallucination | 160 | 16% |
| oob_tool | 40 | 4% |
| format_required | 70 | 7% |
| skip_dependency | 120 | 12% |
| over_ask | 110 | 11% |
| 与评测集重复 | 0 | - |
| 校验错误 | 0 | - |
