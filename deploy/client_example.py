#!/usr/bin/env python3
"""
client_example.py — 开发机调用示例（无需任何特殊库，标准库 urllib 即可）。

同时提供：
  1. urllib 版本（零依赖）
  2. openai SDK 版本（pip install openai）

用法（在开发机上）：
  python client_example.py --host <SERVER_IP> --port 8765
"""
import argparse
import json
import urllib.request
import urllib.error


# ── 22 工具中的 3 个（演示用，生产使用完整 tools_ugc.json）──────────────────
DEMO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ugc_get_scene_summary",
            "description": "获取场景内所有已放置实体的概览列表（名称、类型、unique_id）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "area": {
                        "type": "string",
                        "description": "可选，按区域过滤（如 'indoor'/'outdoor'）"
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "当信息不足无法确定用户意图时，向用户提一个澄清问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "向用户提出的澄清问题"
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ugc_get_player_context",
            "description": "获取玩家当前位置、朝向、周围实体等上下文信息。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are UnrealAIEngine, an in-game UGC building assistant. "
    "Only call tools that have been advertised. Never fabricate IDs. "
    "If intent is unclear, call ask_user."
)


def call_api_urllib(base_url: str, messages: list, tools: list) -> dict:
    """用标准库 urllib 调用 /v1/chat/completions（零依赖）。"""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = json.dumps({
        "model": "qwen3.5-2b-finetuned",
        "messages": messages,
        "tools": tools,
        "temperature": 0,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def call_api_openai_sdk(base_url: str, messages: list, tools: list) -> object:
    """用 openai SDK 调用（需 pip install openai）。"""
    from openai import OpenAI  # noqa: import here to avoid hard dependency
    client = OpenAI(base_url=base_url.rstrip("/") + "/v1", api_key="none")
    return client.chat.completions.create(
        model="qwen3.5-2b-finetuned",
        messages=messages,
        tools=tools,
        temperature=0,
        stream=False,
    )


def pretty_print(resp: dict) -> None:
    choices = resp.get("choices", [])
    if not choices:
        print("[No choices in response]")
        return
    msg = choices[0].get("message", {})
    finish = choices[0].get("finish_reason")
    print(f"finish_reason : {finish}")
    if msg.get("tool_calls"):
        for tc in msg["tool_calls"]:
            fn = tc.get("function", {})
            print(f"tool_call     : {fn.get('name')}")
            try:
                args = json.loads(fn.get("arguments", "{}"))
                print(f"arguments     : {json.dumps(args, ensure_ascii=False, indent=2)}")
            except Exception:
                print(f"arguments(raw): {fn.get('arguments')}")
    else:
        print(f"content       : {msg.get('content')}")
    print(f"latency       : {resp.get('_latency_s', '?')}s")


def main():
    ap = argparse.ArgumentParser(description="Demo client for Qwen3.5-2B finetuned API")
    ap.add_argument("--host", default="127.0.0.1", help="Server IP or hostname")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--query", default="帮我看一下场景里有什么东西", help="User query")
    ap.add_argument("--sdk", action="store_true", help="Use openai SDK instead of urllib")
    args = ap.parse_args()

    base_url = f"http://{args.host}:{args.port}"

    # ── 健康检查 ──────────────────────────────────────────────────────────────
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=5) as r:
            health = json.load(r)
        print(f"[Health] {health}\n")
    except Exception as e:
        print(f"[WARN] Health check failed: {e}")
        print(f"  Is the server running at {base_url}?\n")

    # ── 发送请求 ──────────────────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": args.query},
    ]

    print(f"Query: {args.query}\n")
    print("─" * 50)

    if args.sdk:
        resp_obj = call_api_openai_sdk(base_url, messages, DEMO_TOOLS)
        # openai SDK 返回 Pydantic 对象，手动转 dict 输出
        resp = json.loads(resp_obj.model_dump_json())
        pretty_print(resp)
    else:
        resp = call_api_urllib(base_url, messages, DEMO_TOOLS)
        pretty_print(resp)


if __name__ == "__main__":
    main()
