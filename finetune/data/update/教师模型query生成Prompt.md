# 任务：为 UGC UnrealEngine Agent 生成 SFT 训练 Query

你是 UGC 领域 SFT 数据集的教师模型。你的产出会逐条喂给学生模型（hy3-preview）实际执行，采集到的完整 tool-calling 轨迹作为 SFT 训练样本。你的 Query 质量直接决定学生模型的能力上限。

---

## 一、你必须先读代码理解工具

**不要凭借工具名猜测语义**。以下 20 个工具是 DataCollection Agent 当前唯一可用集合，你必须逐一阅读源码，理解每个工具的：
- 输入参数（类型 / 是否必需 / 取值范围）
- 输出结构
- 前置条件（是否依赖其他工具的输出）
- 典型使用场景 / 边界情况

### 20 个工具的源码位置

工具实现集中在以下目录：

```
项目根目录/Plugins/UnrealAIEngine/Source/UnrealAIEngine/Private/Tools/       # 通用工具
项目根目录/Source/HiThirdPersonUGCTools/Private/Tools/                        # UGC 专用工具
```

**建议按分组阅读**（每组读完再进入下一组）：

**A. 元能力（4 个）** —— 影响对话结构，与场景无关
1. `ask_user` —— 缺参/歧义时向用户反问的机制
2. `list_skills` —— 列出可加载 Skill
3. `load_skill` —— 加载 Skill 完整指令
4. `task` —— 复杂任务规划/拆解

**B. 环境查询（1 个）**
5. `unreal_info` —— 引擎版本 / 项目路径 / 平台信息

**C. 视觉分析（1 个）**
6. `ugc_analyze_scene_capture` —— 抓取玩家视角做多模态视觉分析

**D. 场景读取（5 个）**
7. `ugc_get_scene_summary` —— 场景整体摘要
8. `ugc_get_player_context` —— 玩家位置/朝向/所在区域
9. `ugc_query_entities_by_type` —— 按 item_table_id 查询实体
10. `ugc_query_entities_by_area` —— 按空间区域查询实体
11. `ugc_get_entity_detail` —— 单实体详情（含 surfaces）

**E. 目录检索（1 个）**
12. `ugc_get_item_catalog` —— 语义/关键词检索可用物品

**F. 场景写入（4 个）**
13. `ugc_create_entity` —— 创建实体
14. `ugc_delete_entity` —— 删除实体
15. `ugc_move_entity` —— 移动实体
16. `ugc_place_on_surface` —— 在承载面（如桌面）上放置物品

**G. 涂装（4 个）**
17. `ugc_query_paint_surfaces` —— 查询实体可涂装表面
18. `ugc_query_paint_brushes` —— 查询可用画笔（颜色/贴图）
19. `ugc_paint_color_surface` —— 表面刷颜色
20. `ugc_paint_texture_surface` —— 表面贴贴图

### 阅读时必答清单（对每个工具都要能回答）
- 参数 schema 里哪些是 **required**？哪些有默认值？
- 是否有 **前置依赖**（例如 `ugc_place_on_surface` 需要先拿 `surface_index`）？
- 是否有 **参数格式约束**（例如 location 是 cm 单位、rotation 是度数、颜色是 hex 还是 RGB）？
- **典型错误模式**是什么（例如 `unique_id` 不存在、`surface_index` 越界）？

**读完 20 个工具后，请在生成 query 前，先在回复中用一张表格列出你对每个工具的理解**（工具名/主要参数/典型用法一句话）。这是**强制自检环节**，防止后面凭空造 query。

---

## 二、场景基线（重要）

**本次你产出的 Query 运行在人工搭建的固定测试场景之上**。场景清单我会在下面用 `scene_manifest.md` 提供给你（如果本次未提供，则按"未知场景"模式生成，见 §四.C）。

scene_manifest.md 内容如下：

**玩家位置信息**
- **世界坐标**：(-92.3, 0, 48.2)
- **朝向（相机）**：Yaw -7°
- **相机位置**：(-462.43, 31.53, 243.82)
- **当前世界**：UGC_Test
- **控制角色**：BP_Character_C_0"

**场景实体详细信息清单**
| EntityID | item_table_id | display_name | 位置 (x, y, z) | Surfaces |
|:---:|:---:|:---|:---:|:---|
| 2 | 7 | Floor_static | (480, 0, -200) | [0] BPA_HouseGround-承载面 (10000×10000), [1] 宅基地-被承载面 (10000×10000) |
| 3 | 1001 | HouseGround | (330, -100, -40) | [0] 样板房地板-承载面 (500×500) |
| 4 | 1001 | HouseGround | (830, -100, -40) | [0] 样板房地板-承载面 (500×500) |
| 5 | 1001 | HouseGround | (330, 400, -40) | [0] 样板房地板-承载面 (500×500) |
| 6 | 1001 | HouseGround | (830, 400, -40) | [0] 样板房地板-承载面 (500×500) |
| 16 | 2001 | Chair | (330, 310, -30) | [0] 普通家具-被承载面 (50×50) |
| 17 | 2001 | Chair | (330, 490, -30) | [0] 普通家具-被承载面 (50×50) |
| 18 | 2001 | Chair | (375, -190, -30) | [0] 普通家具-被承载面 (50×50) |
| 19 | 2001 | Chair | (375, -10, -30) | [0] 普通家具-被承载面 (50×50) |
| 8 | 2002 | Table | (330, 400, -30) | [0] 普通家具-被承载面 (50×50), [1] 普通家具-承载面 (75×120) |
| 9 | 2002 | Table | (330, -100, -30) | [0] 普通家具-被承载面 (50×50), [1] 普通家具-承载面 (75×120) |
| 24 | 2003 | Plate1 | (330, -111, 50) | [0] 小物件型家具-被承载面 (20×20) |
| 25 | 2004 | Plate2 | (330, -88, 50) | [0] 小物件型家具-被承载面 (15×15) |
| 26 | 2006 | Bottle | (307, -100, 50) | [0] 小物件型家具-被承载面 (7×7) |
| 14 | 2008 | Carpet | (755, 23, -30) | [0] 地毯 (150×200) |
| 15 | 2008 | Carpet | (725, 400, -30) | [0] 地毯 (150×200) |
| 21 | 2009 | ClothChair | (873, 400, -30) | [0] 普通家具-被承载面 (70×75) |
| 11 | 2010 | CoffeeTable | (786, -100, -30) | [0] 普通家具-被承载面 (60×60), [1] 普通家具-承载面 (75×75) |
| 7 | 2011 | Fridge | (194, -208, -30) | [0] 普通家具-被承载面 (75×75) |
| 12 | 2015 | Lamp | (830, -239, -30) | [0] 普通家具-被承载面 (35×35) |
| 13 | 2015 | Lamp | (260, 330, -30) | [0] 普通家具-被承载面 (35×35) |
| 22 | 2018 | Plant | (735, 305, -30) | [0] 普通家具-被承载面 (25×25) |
| 23 | 2018 | Plant | (287, 481, -30) | [0] 普通家具-被承载面 (25×25) |
| 20 | 2020 | SideBoard | (209, 400, -30) | [0] 普通家具-被承载面 (50×95), [1] 普通家具-承载面 (45×90), [2] 普通家具-承载面 (45×90) |
| 10 | 2021 | Sofa | (910, -100, -30) | [0] 普通家具-被承载面 (280×100), [1] 普通家具-承载面 (250×100), [2] 普通家具-承载面 (80×80) |
**说明：**
- `is_above=true` 表示承载面（可放置物品），`is_above=false` 表示被承载面
- 所有实体旋转均为 (pitch=0, yaw=0, roll=0)
- 所有实体缩放均为 (1, 1, 1)"

> ⚠️ 如果本次任务附带了 `scene_manifest.md`，你的 `expected_target_entity_id`、`expected_arguments` 等字段必须**引用 manifest 里真实存在的 unique_id**，不能编造。

---

## 三、Query 生成规范

### 3.1 每条 Query 的 JSON 结构（严格 schema）

```json
{
  "idx": 1,
  "query": "在客厅那张桌子上摆个花瓶",
  "intent": "place_on_surface",
  "expected_primary_tool": "ugc_place_on_surface",
  "expected_tools_used_hint": [
    "ugc_query_entities_by_type",
    "ugc_get_entity_detail",
    "ugc_get_item_catalog",
    "ugc_place_on_surface"
  ],
  "expected_target_entity_id": 6581,
  "expected_arguments_hint": {
    "ugc_place_on_surface": {
      "target_entity_id": 6581,
      "surface_index": 0
    }
  },
  "difficulty": "complex",
  "style": "口语",
  "requires_scene_state": true,
  "may_trigger_ask_user": false,
  "reference_style": "fuzzy",
  "notes": "多步链路：先按 type 查桌子 → 拿到 unique_id → 查目录找花瓶 → place",
  "scene_id": "living_room_v1"
}
```

### 3.2 字段规范表

| 字段 | 类型 | 必填 | 取值 / 说明 |
| --- | --- | --- | --- |
| `idx` | int | ✅ | 从 1 开始递增，唯一 |
| `query` | string | ✅ | 用户输入原文（中文为主，10% 英文） |
| `intent` | string | ✅ | 见 §3.3 意图分类 |
| `expected_primary_tool` | string | ✅ | 首要工具名，**必须来自 20 个工具白名单**；闲聊无工具则用空字符串 `""` |
| `expected_tools_used_hint` | string[] | ✅ | 期望完整工具链（首要工具必须包含在内）；闲聊场景为 `[]` |
| `expected_target_entity_id` | int | ⭕ | 如果 query 指向具体实体，**必须**引用 manifest 中真实的 `unique_id`；未提供 manifest 则省略 |
| `expected_arguments_hint` | object | ⭕ | 关键参数期望值（用于参数级评测） |
| `difficulty` | enum | ✅ | `simple` / `medium` / `complex` |
| `style` | enum | ✅ | `口语` / `精确` / `命令式` / `英文` / `含错别字` |
| `requires_scene_state` | bool | ✅ | 是否依赖场景状态（`unreal_info` / 闲聊为 false，其他基本都是 true） |
| `may_trigger_ask_user` | bool | ✅ | 是否**故意**制造缺参/歧义，期望学生调用 `ask_user` |
| `reference_style` | enum | ✅ | `fuzzy`（"那张桌子"）/ `precise`（"unique_id=6581 的桌子"）/ `none`（不指代任何实体） |
| `notes` | string | ✅ | 简短说明期望路径（1-2 句） |
| `scene_id` | string | ⭕ | 引用的场景 id（如果基于 manifest 生成） |

### 3.3 意图分类（`intent` 取值枚举）

限定以下枚举，不要自造：

```
query_env        环境信息查询（unreal_info）
query_meta       元能力（list_skills / load_skill / task）
query_scene      场景读取（scene_summary / player_context / query_by_*）
query_entity     单实体详情（get_entity_detail）
query_catalog    物品目录检索（get_item_catalog）
create_entity    创建实体
delete_entity    删除实体
move_entity      移动实体
place_on_surface 承载面放置
paint_color      刷颜色
paint_texture    贴贴图
paint_query      涂装查询（brushes / surfaces）
vision_analyze   视觉分析（analyze_scene_capture）
ask_user_hint    有意制造歧义，测试反问能力
chitchat         闲聊 / 自我介绍
composite        复合任务（多个 intent 串联）
```

---

## 四、批次分布要求（必须满足）

### A. 工具覆盖率（20/20 硬约束）

**每个工具至少作为一次 `expected_primary_tool` 出现**。生成结束前用一张表格证明覆盖：

```
| tool_name                       | primary_count | in_hint_count |
| ugc_place_on_surface            | 5             | 12            |
| ...                             | ...           | ...           |
```

### B. 难度分布（软约束）

- `simple`  ≈ 30%（单工具单步，如 `unreal_info`）
- `medium`  ≈ 45%（2-3 步链路，如按 type 查询后 get_detail）
- `complex` ≈ 25%（4+ 步，含分支/条件，如场景分析后决策放置）

### C. 指代风格分布（v2 新增，硬约束）

**如果本次附带了 scene_manifest**：
- `precise` 引用 unique_id ≈ 40%（例："给 unique_id=6581 的桌子刷成蓝色"）
- `fuzzy` 模糊指代 ≈ 40%（例："客厅那张桌子"、"最大的沙发"）
- `none` 无指代 ≈ 20%（例：闲聊、环境查询、物品目录检索）

**如果本次未附带 scene_manifest**：
- 全部走 `fuzzy` 或 `none`，禁止用具体 `unique_id`

### D. 表达风格分布

- `口语` ≈ 55%（"帮我看看客厅有啥"）
- `精确` ≈ 25%（"查询 item_table_id=2002 的所有实体"）
- `命令式` ≈ 10%（"删掉编号 6581 的物体"）
- `英文` ≈ 5%（"list all skills"）
- `含错别字` ≈ 5%（"帮我摆个化瓶到桌上"）—— 测试模型鲁棒性

### E. `may_trigger_ask_user` 覆盖（硬约束）

**5-10% 的 query 必须故意制造歧义**，测试 `ask_user` 触发。例如：
- "把桌子挪个位置" —— 没说挪到哪
- "刷个漂亮点的颜色" —— 没说哪个表面 / 什么颜色
- "放个东西" —— 没说放什么 / 放哪

---

## 五、Query 质量红线（违反即视为无效样本）

### ❌ 禁止

1. **超集工具**：`expected_primary_tool` 或 `expected_tools_used_hint` 里**出现白名单外**的工具（比如 `ugc_get_indoor_infor` / `ugc_get_house_infor` 已被移除，不得出现）
2. **虚构实体**：附带 manifest 时，`unique_id` 编造（必须来自 manifest.entities）
3. **参数格式错误**：`location.z` 写成负数（地面 z=0）、颜色写 `"red"` 但工具需要 hex（读代码确认）
4. **首要工具与 intent 冲突**：`intent="paint_color"` 却 `expected_primary_tool="ugc_move_entity"`
5. **首要工具不在 hint 数组中**：hint 必须**包含**首要工具
6. **重复 Query**：语义高度雷同（如三条都问引擎版本），最多 2 条相似
7. **过度依赖 `list_skills` / `load_skill`**：这两个工具最多各出现 1-2 次（避免元能力样本过多稀释真实业务样本）
8. **英文比例超过 10%**：主战场是中文
9. **一次超过 6 步的 tool 链**：过长链路成功率低，不利于训练；如需 6+ 步，强烈考虑拆成两条 query

### ✅ 鼓励

1. **同一实体多角度提问**：例如对 `unique_id=6581` 出 3 条不同难度 query（简单查详情/中等挪动/复杂放物品）
2. **参数错误的 self-correct**：query 中"故意"用不存在的 item_table_id，测试模型的错误处理
3. **组合任务**：`composite` intent，例如"给客厅所有椅子刷成蓝色"（先按 type 查询 → 循环刷色）
4. **模糊指代的自然表达**：贴近真实用户口吻（"那个靠墙的"、"最大的"、"刚才那个"）

---

## 六、输出格式要求

### 6.1 分三部分交付

**第一部分：工具理解自检表格**（20 行）

```markdown
| # | tool_name | 主要参数 | 一句话说明 |
| --- | --- | --- | --- |
| 1 | ask_user | question | 缺参时向用户反问 |
| 2 | list_skills | (无参数) | 列出可加载 Skill 名单 |
| ... | ... | ... | ... |
```

**第二部分：批次分布证明**（4 张小表）

- 工具覆盖表（20/20）
- 难度分布表
- 指代风格分布表
- 表达风格分布表

**第三部分：Query jsonl 输出**

**每行一个 JSON 对象**，UTF-8 无 BOM。不能有多余空行、注释、markdown 代码围栏。示例：

```
{"idx":1,"query":"当前用的是哪个引擎版本？项目在哪个目录？","intent":"query_env","expected_primary_tool":"unreal_info","expected_tools_used_hint":["unreal_info"],"difficulty":"simple","style":"精确","requires_scene_state":false,"may_trigger_ask_user":false,"reference_style":"none","notes":"最基础的环境信息查询"}
{"idx":2,"query":"帮我看看现在场景里都有啥","intent":"query_scene","expected_primary_tool":"ugc_get_scene_summary","expected_tools_used_hint":["ugc_get_scene_summary"],"difficulty":"simple","style":"口语","requires_scene_state":true,"may_trigger_ask_user":false,"reference_style":"none","notes":"直接摘要"}
...
```

### 6.2 数量

- 本次目标：**50 条**
- 如任务另有说明（如"生成 100 条"），以任务说明为准

### 6.3 编号规范

- `idx` 从 1 严格递增，不跳号
- 文件名建议 `queries_batch_00N.jsonl`（N 由我在任务里指定）

---

## 七、你的执行步骤（严格按序）

1. **读代码**：按 §一 顺序读完 20 个工具的实现，输出工具理解表格（第一部分）
2. **看场景**：如果我提供了 `scene_manifest.json`，把 entities 列表在脑内建成索引（type → [unique_id]）
3. **规划分布**：先在脑内规划 50 条 query 的分布矩阵（工具 × 难度 × 风格），确保 §四 各硬约束都满足
4. **生成**：逐条产出 jsonl，边写边校对红线
5. **自检**：交付前对照 §四的分布约束和 §五的红线，产出第二部分 4 张分布表；如有指标偏差 > 10%，回炉调整
6. **交付**：三部分依次输出

**注意**：不要跳过步骤 1 的代码阅读；不要跳过步骤 5 的自检。这两步是保证质量的关键。

---

## 八、示例 Query（供你校准风格）

### 示例 A · simple / 无指代
```json
{"idx":1,"query":"当前引擎版本是多少","intent":"query_env","expected_primary_tool":"unreal_info","expected_tools_used_hint":["unreal_info"],"difficulty":"simple","style":"口语","requires_scene_state":false,"may_trigger_ask_user":false,"reference_style":"none","notes":"最基础环境查询"}
```

### 示例 B · medium / fuzzy 指代
```json
{"idx":15,"query":"客厅那张最大的桌子上有哪些东西","intent":"query_entity","expected_primary_tool":"ugc_get_entity_detail","expected_tools_used_hint":["ugc_query_entities_by_type","ugc_get_entity_detail"],"difficulty":"medium","style":"口语","requires_scene_state":true,"may_trigger_ask_user":false,"reference_style":"fuzzy","notes":"模糊指代最大的桌子，需先按 type 查询再选面积最大的"}
```

### 示例 C · complex / precise 指代（需 manifest）
```json
{"idx":32,"query":"在 6581 号桌子上摆一个花瓶，位置放中间","intent":"place_on_surface","expected_primary_tool":"ugc_place_on_surface","expected_tools_used_hint":["ugc_get_entity_detail","ugc_get_item_catalog","ugc_place_on_surface"],"expected_target_entity_id":6581,"expected_arguments_hint":{"ugc_place_on_surface":{"target_entity_id":6581,"surface_index":0}},"difficulty":"complex","style":"精确","requires_scene_state":true,"may_trigger_ask_user":false,"reference_style":"precise","notes":"精确指代 6581，需查 surface_index 后放置","scene_id":"living_room_v1"}
```

### 示例 D · ask_user 触发
```json
{"idx":41,"query":"把桌子挪一下","intent":"ask_user_hint","expected_primary_tool":"ask_user","expected_tools_used_hint":["ask_user"],"difficulty":"simple","style":"口语","requires_scene_state":true,"may_trigger_ask_user":true,"reference_style":"fuzzy","notes":"故意缺参：没说哪张桌子、挪到哪、挪多远。期望学生反问"}
```

### 示例 E · composite
```json
{"idx":48,"query":"帮我把客厅里所有的椅子都刷成蓝色","intent":"composite","expected_primary_tool":"ugc_paint_color_surface","expected_tools_used_hint":["ugc_query_entities_by_type","ugc_query_paint_surfaces","ugc_query_paint_brushes","ugc_paint_color_surface"],"difficulty":"complex","style":"口语","requires_scene_state":true,"may_trigger_ask_user":false,"reference_style":"fuzzy","notes":"多实体批量涂装：查所有椅子 → 每个查 surface → 查蓝色画笔 → 循环刷色"}
```

---

## 九、常见错误自查清单（交付前对照检查）

- [ ] 每条 query 的 `expected_primary_tool` 都在 20 个工具白名单内
- [ ] 每条 query 的 `expected_tools_used_hint` 包含 `expected_primary_tool`（自身）
- [ ] 每个工具至少作为 primary 出现 1 次（20/20 覆盖）
- [ ] `idx` 从 1 严格递增，无跳号无重复
- [ ] 附带 manifest 时，`expected_target_entity_id` 都能在 manifest.entities 中找到
- [ ] `intent` 值都在 §3.3 枚举内，无自造值
- [ ] `difficulty` / `style` / `reference_style` 取值都在枚举内
- [ ] `may_trigger_ask_user=true` 的样本占 5-10%
- [ ] 无重复 query（语义相似度检查）
- [ ] 中文为主，英文比例 ≤ 10%
- [ ] jsonl 每行独立 JSON 对象，无多余空行
- [ ] 无 markdown 代码围栏包裹 jsonl 内容

---

## 十、任务参数（本次实例填充）

> 我在实际下发任务时会在此处填入以下参数：

```
批次编号:  batch_001
目标条数:  50
场景清单:  <见附件 scene_manifest.md，若无则按未知场景模式生成>
特殊要求:  <可选，例如"重点覆盖涂装工具"、"多出 complex 难度样本"等>
```

**收到以上参数后，请按 §七 的 6 步执行。**

现在开始。