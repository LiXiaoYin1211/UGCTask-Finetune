"""
model_worker.py — 模型加载 + 推理核心。

复用 finetune/src/eval/eval_hf.py 中已验证的推理逻辑：
  - bf16 全精度基座 + PEFT LoRA adapter
  - Qwen3.5 <tool_call> 格式解析
  - prefix_allowed_tokens_fn 约束护栏（治 None-dump）
  - StopOnToolCallEnd 提前停止

全局单例模型，threading.Lock 保证单 GPU 串行推理。
"""
import json
import logging
import re
import threading
from typing import List, Dict, Any, Optional, Tuple

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
)

import config

logger = logging.getLogger("model_worker")

# ── 全局单例 ──────────────────────────────────────────────────────────────────
_model = None
_tok   = None
_lock  = threading.Lock()   # 单 GPU 串行推理锁

# ── Qwen3.5 tool_call 解析正则 ────────────────────────────────────────────────
_RE_FUNC  = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_RE_PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


# ─────────────────────────────────────────────────────────────────────────────
# 模型加载
# ─────────────────────────────────────────────────────────────────────────────

def load_model() -> None:
    """启动时调用一次，将模型加载到 GPU。"""
    global _model, _tok
    logger.info("Loading base model from %s (bf16=%s)", config.BASE_MODEL_PATH, config.BF16_BASE)
    if config.BF16_BASE:
        model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_PATH,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
    else:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_PATH,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )

    logger.info("Loading LoRA adapter from %s", config.ADAPTER_PATH)
    model = PeftModel.from_pretrained(model, config.ADAPTER_PATH)
    model.eval()

    tok = AutoTokenizer.from_pretrained(config.BASE_MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    _model = model
    _tok   = tok
    logger.info("Model ready: %s | device: %s", model.__class__.__name__, next(model.parameters()).device)


def get_model_tok():
    """返回已加载的 (model, tokenizer)，未加载则报错。"""
    if _model is None or _tok is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _model, _tok


# ─────────────────────────────────────────────────────────────────────────────
# 推理辅助
# ─────────────────────────────────────────────────────────────────────────────

def _build_schemas(tools: List[Dict]) -> Dict[str, Dict]:
    """从 tools 列表构建 {tool_name: {param_name: prop_schema}} 字典。"""
    schemas = {}
    for t in tools:
        fn = t.get("function", t)          # 兼容 {"type":"function","function":{...}} 和裸 dict
        props = fn.get("parameters", {}).get("properties", {})
        schemas[fn["name"]] = props
    return schemas


def _coerce(val: str, prop: Dict) -> Any:
    """按 schema type 将字符串 VALUE 还原为对应 Python 类型。"""
    val = val.strip()
    typ = (prop or {}).get("type")
    try:
        if typ == "integer":
            return int(val)
        if typ == "number":
            return float(val)
        if typ == "boolean":
            return val.lower() in ("true", "1", "yes")
        if typ in ("object", "array"):
            return json.loads(val)
    except Exception:
        pass
    try:
        return json.loads(val)
    except Exception:
        return val


def _parse_tool_call(
    text: str,
    schemas: Dict[str, Dict],
    constrained: bool = False,
) -> Tuple[Optional[str], Dict]:
    """从模型输出文本解析首个 <tool_call>，返回 (name, args_dict) 或 (None, {})。"""
    pos = text.find("<tool_call>")
    if pos == -1:
        return None, {}
    seg = text[pos:]
    m = _RE_FUNC.search(seg)
    if not m:
        return None, {}
    name = m.group(1).strip()
    body = m.group(2)
    props = schemas.get(name, {})
    args: Dict[str, Any] = {}
    for pm in _RE_PARAM.finditer(body):
        k = pm.group(1).strip()
        v = pm.group(2)
        if constrained and k not in props:
            continue   # 护栏：丢弃越界参数名
        args[k] = _coerce(v, props.get(k, {}))
    return name, args


class _StopOnToolCallEnd(StoppingCriteria):
    """生成出 </tool_call> 即提前停止（单步评测只需第一个工具调用）。"""
    def __init__(self, tok, prompt_len: int):
        self.tok = tok
        self.plen = prompt_len

    def __call__(self, input_ids, scores, **kw):
        gen = input_ids[0][self.plen:]
        if gen.shape[0] == 0:
            return False
        tail = self.tok.decode(gen[-12:], skip_special_tokens=True)
        return "</tool_call>" in tail


def _make_param_name_constraint(tok, schemas: Dict[str, Dict], plen: int):
    """
    prefix_allowed_tokens_fn：结构性禁止越界参数名（与 eval_hf.py 完全一致）。
    在 <parameter=NAME> 的 NAME 区只允许合法参数名前缀，治 None-dump。
    """
    all_ids = list(range(len(tok)))
    tools_valid = {name: list((props or {}).keys()) for name, props in schemas.items()}

    strs = {"=", ">", "\n", "</function>", "\n</function>", "<parameter=", "\n<parameter="}
    for names in tools_valid.values():
        for n in names:
            strs.add("=" + n + ">")
            strs.add("<parameter=" + n + ">")
    cand = set()
    for s in strs:
        for tid in tok.encode(s, add_special_tokens=False):
            cand.add(tid)
    cand_piece = {tid: tok.decode([tid]) for tid in cand}

    def fn(batch_id, input_ids):
        gen = tok.decode(input_ids[plen:].tolist(), skip_special_tokens=False)
        fpos = gen.rfind("<function=")
        if fpos == -1:
            return all_ids
        after_f = gen[fpos + len("<function="):]
        gt = after_f.find(">")
        if gt == -1:
            return all_ids
        tool = after_f[:gt].strip()
        if tool not in tools_valid:
            return all_ids
        valid = tools_valid[tool]
        body = after_f[gt + 1:]
        if "</function>" in body:
            return all_ids
        last_p  = body.rfind("<parameter")
        last_pc = body.rfind("</parameter>")
        if last_p > last_pc:
            rem = body[last_p + len("<parameter"):]
            if ">" in rem:
                return all_ids
            targets = ["=" + n + ">" for n in valid]
            if not targets:
                return all_ids
            allowed = [tid for tid, pc in cand_piece.items()
                       if pc and any(t.startswith(rem + pc) for t in targets)]
            return allowed or all_ids
        else:
            tail = body if last_pc == -1 else body[last_pc + len("</parameter>"):]
            targets = ["\n</function>"] + (["\n<parameter="] if valid else [])
            allowed = [tid for tid, pc in cand_piece.items()
                       if pc and any(t.startswith(tail + pc) for t in targets)]
            return allowed or all_ids

    return fn


# ─────────────────────────────────────────────────────────────────────────────
# 对外推理接口
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def chat_completion(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict]] = None,
    max_new_tokens: int = config.MAX_NEW_TOKENS_DEFAULT,
    temperature: float = config.TEMPERATURE_DEFAULT,
    constrained: bool = config.CONSTRAINED,
) -> Dict[str, Any]:
    """
    执行一次 chat completion 推理，返回结构化结果字典：
    {
        "content": str,           # 模型原始文本输出
        "tool_calls": [...] | None,  # OpenAI tool_calls 格式（有工具调用时）
        "finish_reason": "tool_calls" | "stop",
    }
    线程安全：通过全局 _lock 保证单 GPU 串行。
    """
    model, tok = get_model_tok()
    schemas = _build_schemas(tools or [])

    # think-off：在 add_generation_prompt 后注入空 <think></think> 块
    # apply_chat_template 时附带 tools（Qwen3.5 支持原生 tool 渲染）
    try:
        prompt = tok.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # 部分版本 apply_chat_template 不接受 tools=None，降级处理
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # 禁 think：注入空 think 块
    prompt = prompt + "<think>\n</think>\n"

    with _lock:
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        plen = inputs["input_ids"].shape[1]

        stopper = StoppingCriteriaList([_StopOnToolCallEnd(tok, plen)])
        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=stopper,
        )
        # 温度控制
        if temperature == 0.0:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            gen_kwargs.update(do_sample=True, temperature=temperature)

        # 约束护栏
        if constrained and schemas:
            gen_kwargs["prefix_allowed_tokens_fn"] = _make_param_name_constraint(
                tok, schemas, plen
            )

        out = model.generate(**inputs, **gen_kwargs)

    completion_ids = out[0][plen:]
    raw_text = tok.decode(completion_ids, skip_special_tokens=True)

    # P1-2：真实 token 计数
    prompt_tokens     = plen
    completion_tokens = len(completion_ids)

    # 解析工具调用（P2-2：finish_reason 由实际输出决定，不依赖请求是否带 tools）
    tool_name, tool_args = _parse_tool_call(raw_text, schemas, constrained=constrained)

    if tool_name:
        tool_calls = [{
            "id": "call_0",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(tool_args, ensure_ascii=False),
            },
        }]
        return {
            "content": None,
            "tool_calls": tool_calls,
            "finish_reason": "tool_calls",
            "raw_text": raw_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    else:
        return {
            "content": raw_text,
            "tool_calls": None,
            "finish_reason": "stop",
            "raw_text": raw_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
