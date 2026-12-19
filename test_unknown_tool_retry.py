"""回归：模型发明不存在的工具（如 create_bot）时，重试必须纠正而不是复读。

2026-11-25 晚线上：qwen4-max 反复输出 `create_bot`（工具列表 57 个里没有），
旧重试把坏回答整段塞回 assistant，提示里又再贴一遍 original_response，
等于连续强化两次；三轮重试全在复读 create_bot，最后走兜底提示打断 agent。

期望：
  1. 未知工具的重试消息**不含**坏的调用标记，只含一条明确纠正；
  2. 纠正里点名坏工具、列出合法工具、明确禁止发明；
  3. 模型被纠正后输出合法调用 → 正常返回 tool_calls。

运行： .venv/bin/python test_unknown_tool_retry.py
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

TRIG = "<Function_Retry7_Start/>"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "description": {"type": "string"}},
                "required": ["command", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "ask the user",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
        },
    },
]

BAD_CALL = (
    f"{TRIG}\n<function_calls><function_call><tool>create_bot</tool>"
    '<args_json>{"name": "x"}</args_json></function_call></function_calls>'
)
GOOD_CALL = (
    f"{TRIG}\n<function_calls><function_call><tool>bash</tool>"
    '<args_json><![CDATA[{"command": "ls", "description": "list"}]]></args_json>'
    "</function_call></function_calls>"
)


# ── 单元 ──────────────────────────────────────────────────────────────────


def test_unknown_tool_name_parsed():
    err = (
        "Tool call #1: unknown tool 'create_bot'. "
        "Allowed tools: ['bash', 'ask_user']"
    )
    assert main._unknown_tool_name(err) == "create_bot"


def test_unknown_tool_name_none_for_other_errors():
    assert main._unknown_tool_name("Tool call #1 'bash': schema validation failed: x") is None
    assert main._unknown_tool_name(None) is None


def test_correction_names_bad_tool_and_legal_list():
    tools = [main.Tool(**t) for t in TOOLS]
    msg = main._unknown_tool_correction("create_bot", tools)
    assert "create_bot" in msg
    assert "bash" in msg and "ask_user" in msg
    assert "never invent" in msg.lower() or "do not invent" in msg.lower(), msg


def test_retry_messages_drop_bad_call():
    tools = [main.Tool(**t) for t in TOOLS]
    msgs = main._build_fc_retry_messages(
        [{"role": "user", "content": "make a bot"}],
        current_content=BAD_CALL,
        failure_type="syntax_error",
        error_details="Tool call #1: unknown tool 'create_bot'. Allowed tools: ['bash']",
        tools=tools,
        retry_prompt="ignored",
    )
    joined = json.dumps(msgs, ensure_ascii=False)
    assert "<tool>create_bot</tool>" not in joined, "坏调用又被喂回去了"
    assert "<function_calls>" not in joined, "坏调用标记又被喂回去了"
    assert "create_bot" in joined, "纠正里必须点名坏工具"
    assert msgs[-1]["role"] == "user"


def test_retry_messages_keep_bad_content_for_plain_syntax_error():
    tools = [main.Tool(**t) for t in TOOLS]
    bad = f"{TRIG}\n<function_calls><function_call><tool>bash</tool><args_json>{{" 
    msgs = main._build_fc_retry_messages(
        [{"role": "user", "content": "hi"}],
        current_content=bad,
        failure_type="syntax_error",
        error_details="Invalid JSON in args_json: x",
        tools=tools,
        retry_prompt="please rewrite",
    )
    assert any(m["role"] == "assistant" for m in msgs), "普通格式错误仍应保留原文"
    assert any("please rewrite" in (m.get("content") or "") for m in msgs)


# ── 端到端（mock 上游：第一次坏，第二次好）─────────────────────────────────

RETRY_BODIES: list[dict] = []


def _upstream_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("stream"):
        raise AssertionError("本用例走非流式")
    if not RETRY_BODIES:
        content = BAD_CALL
    else:
        content = GOOD_CALL
    RETRY_BODIES.append(body)
    return httpx.Response(
        200,
        json={
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        },
    )


async def _do_request():
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://toolify-test") as client:
        return await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-toolify-tabbit"},
            json={
                "model": "tabbit-default",
                "messages": [{"role": "user", "content": "建一个 bot 看看"}],
                "tools": TOOLS,
                "tool_choice": "auto",
                "stream": False,
                "max_tokens": 200,
            },
            timeout=60,
        )


def test_e2e_unknown_tool_is_corrected_and_recovers():
    RETRY_BODIES.clear()
    main.GLOBAL_TRIGGER_SIGNAL = TRIG
    main.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_upstream_handler))
    try:
        resp = asyncio.run(_do_request())
    finally:
        asyncio.run(main.http_client.aclose())

    assert resp.status_code == 200, resp.text[:300]
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls", f"没恢复成工具调用: {choice}"
    names = [t["function"]["name"] for t in choice["message"].get("tool_calls") or []]
    assert names == ["bash"], names

    assert len(RETRY_BODIES) >= 2, "应当发生一次重试"
    retry_joined = json.dumps(RETRY_BODIES[1].get("messages"), ensure_ascii=False)
    assert "<tool>create_bot</tool>" not in retry_joined, "重试请求仍带着坏调用"
    assert "create_bot" in retry_joined, "重试请求应点名坏工具做纠正"


def test_retry_model_rotation():
    assert main._retry_model_for_attempt("qwen4-max", 0, ["qwen3.8-max"]) == "qwen4-max"
    assert main._retry_model_for_attempt("qwen4-max", 1, ["qwen3.8-max"]) == "qwen3.8-max"
    assert main._retry_model_for_attempt(
        "qwen4-max", 2, ["qwen3.8-max", "qwen3.7-plus"]
    ) == "qwen3.7-plus"
    assert main._retry_model_for_attempt("qwen4-max", 1, []) == "qwen4-max"


def test_fallback_models_filtered_by_upstream():
    upstream = {"models": ["qwen4-max", "qwen3.8-max"]}
    old = main.app_config.features.fc_retry_fallback_models
    main.app_config.features.fc_retry_fallback_models = ["qwen3.8-max", "tabbit-default"]
    try:
        assert main._fc_fallback_models(upstream) == ["qwen3.8-max"]
    finally:
        main.app_config.features.fc_retry_fallback_models = old


def main_() -> int:
    tests = [
        test_unknown_tool_name_parsed,
        test_unknown_tool_name_none_for_other_errors,
        test_correction_names_bad_tool_and_legal_list,
        test_retry_messages_drop_bad_call,
        test_retry_messages_keep_bad_content_for_plain_syntax_error,
        test_e2e_unknown_tool_is_corrected_and_recovers,
        test_retry_model_rotation,
        test_fallback_models_filtered_by_upstream,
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