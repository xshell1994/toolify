"""回归：工具协议标记不得泄漏成正文（乱码）。

背景（2026-11-24 事故）：tabbit-default 在 agent 的巨型 prompt 下把两套工具
格式写混，收尾用了 DeepSeek DSML 的拼写：

    <Function_c6Xk_Start/>
    <function_calls>
    <function_call><tool>bash</tool><args_json><![CDATA[{…}]]</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

因为没有 `</function_calls>`，也没有 `<｜DSML｜ …>` 开标记，DSML 归一化空转，
解析失败后走「先透传 buffer 再 stop」的兜底 → 客户端看到的就是上面这坨标记原文。

期望行为：兜底仍然不能空（补丁二），但**不能把协议标记原样给用户**。
剥完若什么都不剩，给一句能看懂的话。

运行：  .venv/bin/python test_fc_leak_guard.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

import httpx  # noqa: E402

import main  # noqa: E402

TRIG = "<Function_Leak7_Start/>"

# 线上原始样本（去掉真实命令内容，结构一模一样）
LEAK_REPLY = (
    "\n\n"
    f"{TRIG}\n"
    "<function_calls>\n"
    "<function_call>\n"
    "<tool>bash</tool>\n"
    '<args_json><![CDATA[{"description": "demo", "command": "ls -la"}]]</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)

# 有前言、能被剥干净的样本
LEAK_WITH_PROSE = (
    "我先查一下目录结构。\n"
    f"{TRIG}\n"
    "<function_calls><function_call><tool>bash</tool>"
    '<args_json>{"command": "ls"}</args_json></function_call></function_calls>'
)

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


def _assert_no_leak(text: str, where: str) -> None:
    assert text is not None, f"{where}: content 为 None"
    assert text.strip(), f"{where}: 剥完变空了（补丁二要求不能空）"
    low = text.lower()
    for bad in ("<function_calls", "<function_call", "<args_json", "<tool>", "</｜dsml", "<｜dsml"):
        assert bad not in low, f"{where}: 仍残留协议标记 {bad!r} -> {text[:200]!r}"
    assert "start/>" not in low, f"{where}: 仍残留 trigger signal -> {text[:200]!r}"


# ── 单元测试 ────────────────────────────────────────────────────────────────


def test_sanitize_real_leak_sample():
    """线上原始样本：剥完不残留标记，且给出一句可读提示。"""
    out = main._sanitize_fc_leak(LEAK_REPLY, TRIG)
    _assert_no_leak(out, "sanitize(LEAK_REPLY)")
    assert "重试" in out or "换" in out, f"应给出可操作提示，实际: {out!r}"


def test_sanitize_keeps_prose():
    """有前言时保留前言，只剥标记。"""
    out = main._sanitize_fc_leak(LEAK_WITH_PROSE, TRIG)
    _assert_no_leak(out, "sanitize(LEAK_WITH_PROSE)")
    assert "我先查一下目录结构" in out, f"前言被误删: {out!r}"


def test_sanitize_ignores_plain_text():
    """普通正文（没标记）原样返回，不做任何改写。"""
    plain = "反向代理是位于客户端与后端服务器之间的代理服务器。"
    assert main._sanitize_fc_leak(plain, TRIG) == plain


def test_has_fc_leak_detection():
    assert main._has_fc_leak(LEAK_REPLY, TRIG) is True
    assert main._has_fc_leak(LEAK_WITH_PROSE, TRIG) is True
    assert main._has_fc_leak("普通回答，没有标记", TRIG) is False


# ── 端到端（伪造上游）───────────────────────────────────────────────────────


def _upstream_handler(request: httpx.Request) -> httpx.Response:
    try:
        body = json.loads(request.content)
    except Exception:
        body = {}

    if body.get("stream"):
        chunk = {"choices": [{"index": 0, "delta": {"content": LEAK_REPLY}}]}
        stop = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        sse = (
            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            f"data: {json.dumps(stop, ensure_ascii=False)}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": LEAK_REPLY},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        },
    )


def _collect_stream_content(sse_text: str) -> tuple[str, str | None]:
    content = ""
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
        choices = obj.get("choices") or [{}]
        delta = choices[0].get("delta") or {}
        content += delta.get("content") or ""
        finish = choices[0].get("finish_reason") or finish
    return content, finish


async def _run_case(stream: bool) -> tuple[int, str, str | None]:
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
                    "messages": [{"role": "user", "content": "看下目录"}],
                    "tools": TOOLS,
                    "tool_choice": "auto",
                    "stream": stream,
                    "max_tokens": 200,
                },
                timeout=120,
            )
        if stream:
            content, finish = _collect_stream_content(resp.text)
        else:
            payload = resp.json()
            msg = payload["choices"][0]["message"]
            content = msg.get("content") or ""
            finish = payload["choices"][0].get("finish_reason")
        return resp.status_code, content, finish
    finally:
        await main.http_client.aclose()


def test_stream_leak_is_sanitized():
    status, content, _ = asyncio.run(_run_case(stream=True))
    assert status == 200, f"预期 200，实际 {status}"
    _assert_no_leak(content, "stream")


def test_non_stream_leak_is_sanitized():
    status, content, _ = asyncio.run(_run_case(stream=False))
    assert status == 200, f"预期 200，实际 {status}"
    _assert_no_leak(content, "non-stream")


def main_() -> int:
    tests = [
        test_sanitize_real_leak_sample,
        test_sanitize_keeps_prose,
        test_sanitize_ignores_plain_text,
        test_has_fc_leak_detection,
        test_stream_leak_is_sanitized,
        test_non_stream_leak_is_sanitized,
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
