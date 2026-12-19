"""回归：qwen4-max 混写 ANTML 方言（<tool_call>/<function=NAME>/</function_call>）。

2026-11-25 事故：会话 session-84fea88c turn 6 step 63，qwen4-max 输出了

    <tool_call>
    <function=bash>
    <parameter=description>
    Verify expanded state restores native layout after final fix
    </parameter>
    <parameter=command>
    cd /tmp && ...
    </parameter>
    </function_call>

开标记是 Anthropic ANTML（<function=NAME>），收尾却写成 </function_call>：
既没有 </function>，也没有 </tool_call>。三个缺陷叠加：

1. _ANT_CALL_RE 只认 </function>+</tool_call>，整块被当正文；
2. _classify_fc_failure 只按 trigger signal 判定，无 trigger 直接返回 no_fc，
   于是重试被跳过（即便 _should_attempt_fc_retry 已经放行）；
3. _has_fc_leak 不认 <tool_call>/<function=，兜底 sanitize 空转。

结果：客户端收到的是那坨标记原文 —— 用户眼里的「乱码」。

运行： .venv/bin/python test_antml_hybrid_toolcall.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.disable(logging.CRITICAL)

import httpx  # noqa: E402

import main  # noqa: E402

TRIG = "<Function_Antml9_Start/>"
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata_qwen4_antml_hybrid.txt")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "跑命令",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["command", "description"],
            },
        },
    }
]

with open(FIXTURE, encoding="utf-8") as _fh:
    HYBRID_REPLY = _fh.read()

# 同一混写家族的另一条线上变体（session-085ba3d9 turn 2 step 80，20:55）：
# 开标记 ANTML，收尾却写成了容器闭合。
_LT = "<"
_GT = ">"
CONTAINER_CLOSE_REPLY = (
    _LT + "tool_call" + _GT + "\n"
    + _LT + "function=skill" + _GT + "\n"
    + _LT + "parameter=name" + _GT + "\n"
    + "genui\n"
    + _LT + "/parameter" + _GT + "\n"
    + _LT + "/function_calls" + _GT
)

# 2026-11-25 22:05 线上失败样本：模型把整个参数对象又包了一层 args_json，
# 工具要的是 spec，于是 schema 报 missing 'spec' + unexpected 'args_json'。
ARGS_JSON_WRAPPED = (
    _LT + "tool_call" + _GT + "\n"
    + _LT + "function=validate_dsh_ui" + _GT + "\n"
    + _LT + "parameter=args_json" + _GT + "\n"
    + '{"spec": {"ok": true}}' + "\n"
    + _LT + "/parameter" + _GT + "\n"
    + _LT + "/function_call" + _GT
)

# 模型把参数闭合也写坏时的兜底样本：绝不能把标记原文交给用户。
BROKEN_REPLY = (
    "<tool_call>\n"
    "<function=bash>\n"
    "<parameter=description>\n"
    "看下目录\n"
    "</parameter>\n"
    "<parameter=command>\n"
    "ls -la\n"
)


# ── 解析 ────────────────────────────────────────────────────────────────────


def test_hybrid_is_recognised_as_antml():
    assert main._has_antml_tool_call(HYBRID_REPLY) is True


def test_hybrid_parses_to_one_bash_call():
    parsed = main.parse_function_calls_xml(HYBRID_REPLY, TRIG)
    assert parsed, "线上原文必须能解析出工具调用，实际 None"
    assert len(parsed) == 1, f"预期 1 个调用，实际 {len(parsed)}"
    call = parsed[0]
    assert call["name"] == "bash", f"工具名错: {call['name']!r}"
    args = call["args"]
    assert args["description"] == "Verify expanded state restores native layout after final fix", args.get("description")
    assert args["command"].startswith("cd /tmp && timeout 120 opencli browser dshv eval"), f"command 被截断: {args['command'][:60]!r}"


def test_hybrid_passes_schema_validation():
    parsed = main.parse_function_calls_xml(HYBRID_REPLY, TRIG)
    tools = [main.Tool(**t) for t in TOOLS]
    assert main.validate_parsed_tools(parsed, tools) is None


def test_hybrid_multi_argument_not_swallowed():
    """两个参数都必须拿到值，不能被前一个参数吞掉。"""
    parsed = main.parse_function_calls_xml(HYBRID_REPLY, TRIG)
    args = parsed[0]["args"]
    assert "</parameter>" not in args["command"], "参数值里混进了闭合标签"
    assert "description" not in args["command"], "第二个参数被第一个吞掉"


def test_container_close_variant_parses():
    """收尾写成容器闭合的混写变体也要能解析（2026-11-25 20:55 线上新样本）。"""
    parsed = main.parse_function_calls_xml(CONTAINER_CLOSE_REPLY, TRIG)
    assert parsed, "容器闭合变体必须能解析，实际 None"
    assert len(parsed) == 1, f"预期 1 个调用，实际 {len(parsed)}"
    assert parsed[0]["name"] == "skill", parsed[0]
    assert parsed[0]["args"] == {"name": "genui"}, parsed[0]["args"]


def test_container_close_variant_sanitizes():
    out = main._sanitize_fc_leak(CONTAINER_CLOSE_REPLY, TRIG)
    _assert_no_leak(out, "sanitize(container-close)")


# ── 重试判定 ────────────────────────────────────────────────────────────────


def test_args_json_parameter_is_unwrapped():
    """模型把参数包成 <parameter=args_json>{…}</parameter> 时应展开成真实参数。"""
    parsed = main.parse_function_calls_xml(ARGS_JSON_WRAPPED, TRIG)
    assert parsed, "args_json 包装样本必须能解析"
    assert len(parsed) == 1, parsed
    assert parsed[0]["name"] == "validate_dsh_ui", parsed[0]
    assert parsed[0]["args"] == {"spec": {"ok": True}}, f"参数没展开: {parsed[0]['args']!r}"


def test_hybrid_failure_is_retriable_not_no_fc():
    """无 trigger 的方言不能被判成 no_fc，否则重试直接被 abort。"""
    kind = main._classify_fc_failure(HYBRID_REPLY, TRIG)
    assert kind != "no_fc", f"方言样本被判 no_fc，重试永远不会发生: {kind!r}"
    assert main._should_attempt_fc_retry(HYBRID_REPLY, TRIG) is True


# ── 泄漏兜底 ────────────────────────────────────────────────────────────────


def _assert_no_leak(text: str, where: str) -> None:
    assert text is not None, f"{where}: content 为 None"
    assert text.strip(), f"{where}: 剥完变空了"
    low = text.lower()
    for bad in ("<tool_call", "<function=", "<parameter=", "<function_call", "<args_json"):
        assert bad not in low, f"{where}: 仍残留协议标记 {bad!r} -> {text[:160]!r}"


def _assert_no_leak_allow_empty(text: str, where: str) -> None:
    """成功转成 tool_calls 时 content 理应空，只要求没有标记残留。"""
    low = (text or "").lower()
    for bad in ("<tool_call", "<function=", "<parameter=", "<function_call", "<args_json"):
        assert bad not in low, f"{where}: 仍残留协议标记 {bad!r} -> {(text or '')[:160]!r}"


def test_hybrid_has_fc_leak():
    assert main._has_fc_leak(HYBRID_REPLY, TRIG) is True


def test_hybrid_sanitize_does_not_leak():
    out = main._sanitize_fc_leak(HYBRID_REPLY, TRIG)
    _assert_no_leak(out, "sanitize(hybrid)")


def test_broken_dialect_sanitize_does_not_leak():
    out = main._sanitize_fc_leak(BROKEN_REPLY, TRIG)
    _assert_no_leak(out, "sanitize(broken)")


def test_plain_text_untouched():
    plain = "反向代理是位于客户端与后端服务器之间的代理服务器。"
    assert main._sanitize_fc_leak(plain, TRIG) == plain


# ── 端到端 ──────────────────────────────────────────────────────────────────


def _upstream_handler(request: httpx.Request) -> httpx.Response:
    try:
        body = json.loads(request.content)
    except Exception:
        body = {}

    if body.get("stream"):
        chunk = {"choices": [{"index": 0, "delta": {"content": HYBRID_REPLY}}]}
        stop = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        sse = (
            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            f"data: {json.dumps(stop, ensure_ascii=False)}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode())

    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": HYBRID_REPLY},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        },
    )


async def _run_case(stream: bool) -> dict:
    main.GLOBAL_TRIGGER_SIGNAL = TRIG
    main.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream_handler))
    try:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://toolify-test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-toolify-tabbit"},
                json={
                    "model": "tabbit-default",
                    "messages": [{"role": "user", "content": "验证一下展开后的布局"}],
                    "tools": TOOLS,
                    "tool_choice": "auto",
                    "stream": stream,
                    "max_tokens": 300,
                },
                timeout=120,
            )
        assert resp.status_code == 200, f"预期 200，实际 {resp.status_code}: {resp.text[:300]}"
        if stream:
            return _collect_stream(resp.text)
        return resp.json()["choices"][0]
    finally:
        await main.http_client.aclose()


def _collect_stream(sse_text: str) -> dict:
    content = ""
    tool_calls: dict[int, dict] = {}
    finish = None
    for line in sse_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if "error" in obj:
            continue
        choice = (obj.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        content += delta.get("content") or ""
        for tc in delta.get("tool_calls") or []:
            idx = tc.get("index", 0)
            slot = tool_calls.setdefault(idx, {"name": None, "arguments": ""})
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if fn.get("arguments"):
                slot["arguments"] += fn["arguments"]
        finish = choice.get("finish_reason") or finish
    return {"content": content, "tool_calls": tool_calls, "finish_reason": finish}


def test_stream_returns_tool_calls():
    out = asyncio.run(_run_case(stream=True))
    assert out["finish_reason"] == "tool_calls", f"流式没给 tool_calls，finish={out['finish_reason']!r} content={out['content'][:200]!r}"
    calls = list(out["tool_calls"].values())
    assert len(calls) == 1, f"预期 1 个工具调用，实际 {len(calls)}"
    assert calls[0]["name"] == "bash", calls[0]
    args = json.loads(calls[0]["arguments"])
    assert args["command"].startswith("cd /tmp && timeout 120 opencli browser dshv eval")
    _assert_no_leak_allow_empty(out["content"], "stream content")


def test_non_stream_returns_tool_calls():
    choice = asyncio.run(_run_case(stream=False))
    assert choice["finish_reason"] == "tool_calls", f"非流式没给 tool_calls，finish={choice['finish_reason']!r} content={(choice.get('message') or {}).get('content')!r}"
    calls = (choice.get("message") or {}).get("tool_calls") or []
    assert len(calls) == 1, f"预期 1 个工具调用，实际 {len(calls)}"
    assert calls[0]["function"]["name"] == "bash"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["command"].startswith("cd /tmp && timeout 120 opencli browser dshv eval")
    _assert_no_leak_allow_empty((choice.get("message") or {}).get("content") or "", "non-stream content")


def main_() -> int:
    tests = [
        test_hybrid_is_recognised_as_antml,
        test_hybrid_parses_to_one_bash_call,
        test_hybrid_passes_schema_validation,
        test_hybrid_multi_argument_not_swallowed,
        test_container_close_variant_parses,
        test_container_close_variant_sanitizes,
        test_args_json_parameter_is_unwrapped,
        test_hybrid_failure_is_retriable_not_no_fc,
        test_hybrid_has_fc_leak,
        test_hybrid_sanitize_does_not_leak,
        test_broken_dialect_sanitize_does_not_leak,
        test_plain_text_untouched,
        test_stream_returns_tool_calls,
        test_non_stream_returns_tool_calls,
    ]
    failed = []
    for fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed.append(fn.__name__)
            print(f"❌ {fn.__name__}\n     {exc}")
        except Exception as exc:  # noqa: BLE001
            failed.append(fn.__name__)
            print(f"❌ {fn.__name__}\n     {type(exc).__name__}: {exc}")
        else:
            print(f"✅ {fn.__name__}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main_())