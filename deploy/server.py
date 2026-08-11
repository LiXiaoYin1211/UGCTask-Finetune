"""
server.py — OpenAI 兼容 FastAPI 推理服务。

修复记录（2026-07-14）：
  P0-1  实现 SSE 流式（stream=true），以 token 粒度 yield delta chunk
  P0-2  完整 Pydantic 模型：tool_calls / tool_call_id / content=None / reasoning_content
        + extra="ignore" 容忍未知字段；messages 转 dict 时 exclude_none=True
  P1-1  全局 exception_handler，500 带 detail + type，日志记完整 traceback
  P1-2  usage 返回真实 prompt_tokens / completion_tokens / total_tokens
  P2-1  ChatCompletionRequest extra="ignore"，兼容 stream_options / response_format 等
  P2-2  finish_reason 由实际解析结果决定，不依赖请求是否带 tools

兼容端点：
  POST /v1/chat/completions    主推理接口（非流式 + SSE 流式）
  GET  /v1/models              模型列表
  GET  /health                 健康检查
  GET  /docs                   FastAPI Swagger 文档
"""
import asyncio
import json
import logging
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import config
import model_worker

# ── 日志 ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("server")


# ── 生命周期 ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Loading model (this may take ~30s) ===")
    model_worker.load_model()
    logger.info("=== Model ready, server accepting requests ===")
    yield
    logger.info("=== Server shutting down ===")


app = FastAPI(
    title="Qwen3.5-2B Finetuned — OpenAI Compatible API",
    version="1.1.0",
    lifespan=lifespan,
)


# ── 全局 exception handler（P1-1）────────────────────────────────────────────
@app.exception_handler(Exception)
async def unhandled_exc_handler(request: Request, exc: Exception):
    logger.error(
        "Unhandled error [%s %s]: %s\n%s",
        request.method, request.url.path,
        exc, traceback.format_exc(),
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": str(exc),
                "type": exc.__class__.__name__,
                "code": 500,
            }
        },
    )


# ── Pydantic 模型（P0-2 / P2-1）──────────────────────────────────────────────

class FunctionCallObject(BaseModel):
    """assistant 消息里 tool_calls[i].function 的结构。"""
    name: str
    arguments: str = "{}"      # OpenAI 规范：JSON 字符串


class ToolCallObject(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCallObject


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")   # P2-1：忽略未知字段，不报 422

    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[Union[str, List[Any]]] = None  # 允许 None（assistant+tool_calls 时）
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCallObject]] = None   # assistant 回传工具调用
    tool_call_id: Optional[str] = None                  # tool role 回传结果时对应的 call id
    reasoning_content: Optional[str] = None             # 兼容 DeepSeek / o1 风格


class FunctionDef(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = "function"
    function: FunctionDef


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")   # P2-1：忽略 stream_options / response_format 等

    model: Optional[str] = "qwen3.5-2b-finetuned"
    messages: List[ChatMessage]
    tools: Optional[List[ToolDef]] = None
    tool_choice: Optional[Union[str, Dict]] = None
    temperature: Optional[float] = Field(default=None)
    top_p: Optional[float] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None)
    stream: bool = False
    stream_options: Optional[Dict[str, Any]] = None     # 忽略但接收，不报 422
    response_format: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    seed: Optional[int] = None
    # 本服务专用扩展参数
    constrained: Optional[bool] = None


# ── 格式转换工具函数 ──────────────────────────────────────────────────────────

def _tool_def_to_dict(t: ToolDef) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": t.function.name,
            "description": t.function.description or "",
            "parameters": t.function.parameters or {"type": "object", "properties": {}},
        },
    }


def _messages_to_dicts(messages: List[ChatMessage]) -> List[Dict[str, Any]]:
    """
    Pydantic → 纯 Python dict，供 tokenizer.apply_chat_template 使用。

    关键处理：
      1. exclude_none=True + mode="json"：防止 None 进入 jinja 上下文，
         所有嵌套对象递归转为 plain dict/list/str。
      2. Qwen3.5 chat_template 特殊要求（第 119 行）：
         assistant 消息 tool_calls[i].function.arguments 必须是 dict，
         而 OpenAI 规范传入的是 JSON 字符串 → 在此 parse 回 dict。
    """
    result = []
    for m in messages:
        d = m.model_dump(exclude_none=True, mode="json")
        # 修复 Qwen3.5 模板 arguments|items 要求
        if d.get("role") == "assistant" and d.get("tool_calls"):
            for tc in d["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args)
                    except Exception:
                        fn["arguments"] = {}   # parse 失败降级为空 dict
        result.append(d)
    return result


# ── 辅助：构造标准响应体 ──────────────────────────────────────────────────────

def _make_response(
    result: Dict[str, Any],
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency: float,
) -> Dict[str, Any]:
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:12]
    created = int(time.time())

    choice_message: Dict[str, Any] = {"role": "assistant"}
    if result["tool_calls"]:
        choice_message["content"] = None
        choice_message["tool_calls"] = result["tool_calls"]
    else:
        choice_message["content"] = result["content"]

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": choice_message,
            "finish_reason": result["finish_reason"],
        }],
        "usage": {                          # P1-2：真实 token 计数
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "_raw_text": result.get("raw_text", ""),
        "_latency_s": latency,
    }


# ── SSE 流式生成器（P0-1）────────────────────────────────────────────────────

async def _stream_generator(
    req: ChatCompletionRequest,
    messages: List[Dict],
    tools: Optional[List[Dict]],
    max_new: int,
    temperature: float,
    constrained: bool,
):
    """
    将 model_worker.chat_completion（同步阻塞）放到线程池执行，
    模拟 token 级 SSE delta。

    当前推理内核是整句生成（非真正 token streaming），
    拿到完整输出后按字符切分模拟 delta 流，满足客户端 SSE 协议要求。
    客户端体验：首 chunk 延迟 = 推理总耗时，之后瞬间推送所有 delta。
    如需真正 token streaming，需改 model_worker 使用 TextIteratorStreamer。
    """
    completion_id = "chatcmpl-" + uuid.uuid4().hex[:12]
    created = int(time.time())
    model_name = req.model or "qwen3.5-2b-finetuned"
    include_usage = (req.stream_options or {}).get("include_usage", False)

    # 在线程池中执行阻塞推理
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(
            None,
            lambda: model_worker.chat_completion(
                messages=messages,
                tools=tools,
                max_new_tokens=max_new,
                temperature=temperature,
                constrained=constrained,
            ),
        )
    except Exception as e:
        # 推理异常：发送 error chunk 后结束
        logger.exception("Stream inference error")
        err_chunk = json.dumps({
            "error": {"message": str(e), "type": e.__class__.__name__}
        }, ensure_ascii=False)
        yield f"data: {err_chunk}\n\n"
        yield "data: [DONE]\n\n"
        return

    tok = model_worker._tok
    prompt_tokens = result.get("prompt_tokens", 0)
    completion_tokens = result.get("completion_tokens", 0)

    # ── 情况 1：工具调用 → 单个 chunk 带完整 tool_calls ─────────────────────
    if result["tool_calls"]:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": result["tool_calls"],
                },
                "finish_reason": None,
            }],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        # finish chunk
        finish_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "tool_calls",
            }],
        }
        yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"

    # ── 情况 2：纯文本 → 逐字符 delta ────────────────────────────────────────
    else:
        content = result["content"] or ""

        # role delta（首包）
        role_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

        # 按字符逐个推送（模拟流式；真实 streaming 需 TextIteratorStreamer）
        CHUNK_SIZE = 4   # 每次推送 4 个字符，平衡包数和实时感
        for i in range(0, len(content), CHUNK_SIZE):
            piece = content[i: i + CHUNK_SIZE]
            text_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(text_chunk, ensure_ascii=False)}\n\n"

        # finish chunk
        finish_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"

    # ── usage chunk（stream_options.include_usage=true 时发送）──────────────
    if include_usage:
        usage_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"


# ── 端点：POST /v1/chat/completions ──────────────────────────────────────────

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    messages = _messages_to_dicts(req.messages)
    tools = [_tool_def_to_dict(t) for t in req.tools] if req.tools else None

    max_new     = req.max_tokens   if req.max_tokens   is not None else config.MAX_NEW_TOKENS_DEFAULT
    temperature = req.temperature  if req.temperature  is not None else config.TEMPERATURE_DEFAULT
    constrained = req.constrained  if req.constrained  is not None else config.CONSTRAINED

    # ── 流式响应（P0-1）──────────────────────────────────────────────────────
    if req.stream:
        return StreamingResponse(
            _stream_generator(req, messages, tools, max_new, temperature, constrained),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",   # 禁止 nginx 缓冲 SSE
            },
        )

    # ── 非流式响应 ────────────────────────────────────────────────────────────
    t0 = time.time()
    result = model_worker.chat_completion(
        messages=messages,
        tools=tools,
        max_new_tokens=max_new,
        temperature=temperature,
        constrained=constrained,
    )
    latency = round(time.time() - t0, 3)
    logger.info(
        "finish_reason=%s prompt_tokens=%d completion_tokens=%d latency=%.2fs",
        result["finish_reason"],
        result.get("prompt_tokens", 0),
        result.get("completion_tokens", 0),
        latency,
    )
    response = _make_response(
        result,
        model_name=req.model or "qwen3.5-2b-finetuned",
        prompt_tokens=result.get("prompt_tokens", 0),
        completion_tokens=result.get("completion_tokens", 0),
        latency=latency,
    )
    return JSONResponse(content=response)


# ── 端点：GET /v1/models ──────────────────────────────────────────────────────

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "qwen3.5-2b-finetuned",
            "object": "model",
            "created": 1720000000,
            "owned_by": "local",
            "description": (
                "Qwen3.5-2B + SFT_v4(checkpoint-195) LoRA adapter, "
                "bf16 base, tool-calling fine-tuned, think-off, constrained-decoding=True."
            ),
        }],
    }


# ── 端点：GET /health ─────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    try:
        m, _ = model_worker.get_model_tok()
        device = str(next(m.parameters()).device)
        return {"status": "ok", "model_loaded": True, "device": device}
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "detail": str(e)},
        )


# ── 本地直接运行入口 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "server:app",
        host=config.HOST,
        port=config.PORT,
        workers=config.WORKERS,
        log_level=config.LOG_LEVEL,
    )
