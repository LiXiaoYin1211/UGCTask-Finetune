# deploy/ — 微调模型推理服务操作手册

**服务信息**

| 项 | 值 |
|---|---|
| 服务器 IP | 基于实际情况填写 |
| SSH 端口 | `36000` |
| 推理服务端口 | `8765` |
| SSH 用户名 | `root` |
| 模型 | Qwen3.5-2B + SFT_v4(checkpoint-195)，bf16，think-off，constrained-decoding=True（2026-07-28 起，替换此前 v2 SFT189+DPO96） |
| 开发机本地映射端口 | `19999`（SSH 转发后使用） |

---

## 一、服务端：服务开启 / 查看 / 关闭

### 1-1. 开启服务

```bash
cd /apdcephfs/private_hynnzhang/ServerFiles/deploy
bash start.sh
```

启动后终端会进入日志 tail 模式，**等待出现以下两行**后服务就绪：

```
[INFO] model_worker — Model ready: PeftModelForCausalLM | device: cuda:0
[INFO] server — === Model ready, server accepting requests ===
```

首次加载约需 **30~35 秒**。就绪后按 `Ctrl+C` 离开日志 tail，服务继续在后台运行（`nohup` 保证 SSH 断连后不消失）。

---

### 1-2. 查看服务状态

```bash
# 方法1：健康检查（最直接）
curl http://localhost:8765/health
# 正常：{"status":"ok","model_loaded":true,"device":"cuda:0"}
# 未就绪：{"status":"error",...}  或  连接被拒绝

# 方法2：查看进程
ps aux | grep "python server.py" | grep -v grep

# 方法3：查看端口监听
ss -tlnp | grep 8765
# 正常输出含：0.0.0.0:8765 ... python

# 方法4：查看 PID 文件
cat /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.pid
```

---

### 1-3. 关闭服务

```bash
bash /apdcephfs/private_hynnzhang/ServerFiles/deploy/stop.sh
```

或直接 kill：

```bash
kill $(cat /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.pid)
```

---

### 1-4. 查看服务日志

```bash
# 实时追踪（Ctrl+C 退出追踪，不影响服务）
tail -f /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.log

# 查看最近 50 行
tail -50 /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.log

# 查看报错
grep -E "ERROR|Traceback|Exception|500" \
  /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.log | tail -20

# 查看每次请求延迟
grep "finish_reason" \
  /apdcephfs/private_hynnzhang/ServerFiles/deploy/logs/server.log | tail -20
```

正常请求日志格式：
```
2026-07-14 10:38:xx [INFO] server — finish_reason=tool_calls prompt_tokens=447 completion_tokens=17 latency=1.23s
```

---

### 1-5. 重启服务（代码更新后）

```bash
bash /apdcephfs/private_hynnzhang/ServerFiles/deploy/stop.sh
cd /apdcephfs/private_hynnzhang/ServerFiles/deploy
bash start.sh
```

---

### 1-6. 故障排查速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `curl /health` 连接被拒绝 | 服务未启动 | `bash start.sh` |
| `curl /health` 返回 503 | 模型还在加载（35s 内）| 等待日志出现 `Model ready` |
| 推理请求 500 有 detail | 代码/模板异常 | 查 `logs/server.log` 中的 `ERROR` |
| 推理请求超时 | 上一请求未完成（单 GPU 串行）| 等待前一请求结束 |
| 日志中出现 SIGFPE / divide error | cuBLASLt 版本问题 | `pip install nvidia-cublas-cu12==12.4.5.8` 后重启 |
| 多个 `python server.py` 进程 | `start.sh` 被多次执行 | `pkill -9 -f "python server.py"` 后重新 `bash start.sh` |

---

## 二、开发机：建立 SSH 端口转发

服务器推理端口 8765 不对外直接暴露，通过 SSH 本地端口转发访问。

### 2-1. 建立转发（Windows PowerShell / CMD）

```powershell
ssh -p 36000 -L 19999:localhost:8765 -N root@28.39.82.98
```

- `-p 36000`：服务器 SSH 端口
- `-L 19999:localhost:8765`：将本机 `19999` 端口转发到服务器的 `localhost:8765`
- `-N`：只做转发，不执行命令
- 窗口会**挂住不返回**，这是正常现象，**保持该窗口开着**

如需后台运行（Windows 不支持 `-f`，可用以下替代）：

```powershell
# 新开一个最小化的 PowerShell 窗口执行转发
Start-Process powershell -ArgumentList "-NoExit -Command `"ssh -p 36000 -L 19999:localhost:8765 -N root@28.39.82.98`""
```

### 2-2. 验证转发是否成功（新开 PowerShell 窗口）

```powershell
curl http://localhost:19999/health
```

期望输出：
```json
{"status":"ok","model_loaded":true,"device":"cuda:0"}
```

> **如果出现 `bind [127.0.0.1]:19999: Permission denied`**，说明本机 19999 端口被占用，
> 换一个端口号重新执行，例如 `-L 18888:localhost:8765`，后续所有请求改用 `18888`。

### 2-3. 关闭转发

直接关闭执行转发命令的 PowerShell 窗口即可。

---

## 三、开发机：curl 快速验证测试

以下所有命令在开发机 **PowerShell** 中执行（端口 `19999`，SSH 转发须已建立）。

### 3-1. 健康检查

```powershell
curl http://localhost:19999/health
```

---

### 3-2. 查看模型信息

```powershell
curl http://localhost:19999/v1/models
```

---

### 3-3. 单轮工具调用（A 类——工具选择）

测试模型是否能正确选择 `ugc_get_scene_summary`：

```powershell
curl -s http://localhost:19999/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3.5-2b-finetuned\",\"messages\":[{\"role\":\"system\",\"content\":\"You are UnrealAIEngine, an in-game UGC building assistant. Only call advertised tools. Never fabricate IDs. If intent is unclear call ask_user.\"},{\"role\":\"user\",\"content\":\"帮我看看场景里有什么\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ugc_get_scene_summary\",\"description\":\"获取场景内所有已放置实体的概览列表（名称、类型、unique_id）\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}},{\"type\":\"function\",\"function\":{\"name\":\"ask_user\",\"description\":\"当信息不足无法确定意图时向用户提澄清问题\",\"parameters\":{\"type\":\"object\",\"properties\":{\"question\":{\"type\":\"string\"}},\"required\":[\"question\"]}}}],\"temperature\":0,\"stream\":false}'
```

期望结果：`finish_reason=tool_calls`，`tool_calls[0].function.name=ugc_get_scene_summary`

---

### 3-4. 模糊指令（C 类——ask_user 召回）

测试模型在信息不足时是否主动追问：

```powershell
curl -s http://localhost:19999/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3.5-2b-finetuned\",\"messages\":[{\"role\":\"system\",\"content\":\"You are UnrealAIEngine, an in-game UGC building assistant. Only call advertised tools. Never fabricate IDs. If intent is unclear call ask_user.\"},{\"role\":\"user\",\"content\":\"换个颜色吧\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ugc_get_scene_summary\",\"description\":\"获取场景内所有已放置实体的概览列表\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}},{\"type\":\"function\",\"function\":{\"name\":\"ask_user\",\"description\":\"当信息不足无法确定意图时向用户提澄清问题\",\"parameters\":{\"type\":\"object\",\"properties\":{\"question\":{\"type\":\"string\"}},\"required\":[\"question\"]}}}],\"temperature\":0,\"stream\":false}'
```

期望结果：`finish_reason=tool_calls`，`tool_calls[0].function.name=ask_user`

---

### 3-5. 多轮工具调用（B 类——回传工具结果）

测试 Step2：把第一步的工具返回结果回传，模型继续推理：

```powershell
curl -s http://localhost:19999/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3.5-2b-finetuned\",\"messages\":[{\"role\":\"system\",\"content\":\"You are UnrealAIEngine, an in-game UGC building assistant. Only call advertised tools. Never fabricate IDs. If intent is unclear call ask_user.\"},{\"role\":\"user\",\"content\":\"把场景里的红椅子删掉\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"ugc_get_scene_summary\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_0\",\"content\":\"{\\\"entities\\\":[{\\\"unique_id\\\":\\\"chair_001\\\",\\\"name\\\":\\\"红木椅\\\",\\\"type\\\":\\\"chair\\\"},{\\\"unique_id\\\":\\\"table_001\\\",\\\"name\\\":\\\"木桌\\\",\\\"type\\\":\\\"table\\\"}]}\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ugc_get_scene_summary\",\"description\":\"获取场景内所有已放置实体的概览列表\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}},{\"type\":\"function\",\"function\":{\"name\":\"ugc_delete_entity\",\"description\":\"删除一个已放置的实体\",\"parameters\":{\"type\":\"object\",\"properties\":{\"unique_id\":{\"type\":\"string\",\"description\":\"实体的 unique_id\"}},\"required\":[\"unique_id\"]}}}],\"temperature\":0,\"stream\":false}'
```

期望结果：`finish_reason=tool_calls`，`tool_calls[0].function.name=ugc_delete_entity`，`arguments={"unique_id":"chair_001"}`

---

### 3-6. SSE 流式测试

测试 `stream=true` 是否正常返回 SSE chunks：

```powershell
curl -s http://localhost:19999/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3.5-2b-finetuned\",\"messages\":[{\"role\":\"system\",\"content\":\"You are UnrealAIEngine, an in-game UGC building assistant. Only call advertised tools. Never fabricate IDs. If intent is unclear call ask_user.\"},{\"role\":\"user\",\"content\":\"帮我看看场景里有什么\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ugc_get_scene_summary\",\"description\":\"获取场景内所有已放置实体的概览列表\",\"parameters\":{\"type\":\"object\",\"properties\":{},\"required\":[]}}}],\"temperature\":0,\"stream\":true}'
```

期望：返回若干 `data: {...}` 行，最后一行为 `data: [DONE]`

---

## 附录

### 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、端口、推理参数（改这里切换 adapter / 端口） |
| `model_worker.py` | 模型加载 + 推理核心 |
| `server.py` | FastAPI 主服务（OpenAI 兼容，含 SSE 流式） |
| `start.sh` | 一键启动 |
| `stop.sh` | 停止服务 |
| `client_example.py` | Python 调用示例（urllib 零依赖版 + openai SDK 版） |
| `logs/server.log` | 服务运行日志 |
| `logs/server.pid` | 当前服务进程 PID |

### 切换 adapter

编辑 `config.py` 中的 `ADAPTER_PATH`，然后重启服务：

```python
# 当前线上（2026-07-28 起，v4 全产物选优后的最佳）
ADAPTER_PATH = ".../finetune/outputs/sft_lora_v4/checkpoint-195"

# 回退候选（v2 SFT+DPO 完整产物，schema/ask_user 更优但工具选择更弱）
ADAPTER_PATH = ".../finetune/outputs/dpo_lora_v2/checkpoint-96"
```

> v4-SFT schema 合法率偏低（~43.8%），**务必保持 `CONSTRAINED=True`** 护栏兜底越界参数；若切换回 v2，可视情况关闭护栏。

### 开放端点

| 端点 | 方法 | 说明 |
|---|---|---|
| `/v1/chat/completions` | POST | 主推理接口（非流式 + SSE 流式） |
| `/v1/models` | GET | 模型信息 |
| `/health` | GET | 健康检查 |
| `/docs` | GET | Swagger 交互文档 |
