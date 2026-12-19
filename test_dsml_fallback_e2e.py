"""端到端验证：流式 early-close 解析失败时不得返回空内容。

用 httpx MockTransport 伪造上游：模型吐出一个「有 </function_calls> 收尾、
但 args_json 是非法 JSON」的工具调用。旧代码会走 early-close 分支、重试
3 次全失败、然后吐一个没有 content 的 stop chunk —— 这正是线上
"completed response with no content" 的形态。

运行：  .venv/bin/python test_dsml_fallback_e2e.py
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

TRIG = "<Function_E2E_Start/>"
BROKEN_REPLY = (
    f"{TRIG}\n"
    "<function_calls><function_call><tool>bash</tool>"
    "<args_json>这不是合法JSON</args_json>"
    "</function_call></function_calls>"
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


def _upstream_handler(request: httpx.Request) -> httpx.Response:
    """无论流式还是重试用的非流式请求，都返回同样"坏"的回复。"""
    try:
        body = json.loads(request.content)
    except Exception:
        body = {}

    if body.get("stream"):
        chunk = {"choices": [{"index": 0, "delta": {"content": BROKEN_REPLY}}]}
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
                    "message": {"role": "assistant", "content": BROKEN_REPLY},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 10,
                "total_tokens": 20,
            },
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
                    "model": "tabbit-deepseek-v4-1-flash",
                    "messages": [{"role": "user", "content": "读一下 /etc/hostname"}],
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
            if msg.get("tool_calls"):
                content = json.dumps(msg["tool_calls"], ensure_ascii=False)
            finish = payload["choices"][0].get("finish_reason")
        return resp.status_code, content, finish
    finally:
        await main.http_client.aclose()


def test_stream_failure_returns_content_not_empty():
    """核心断言：解析失败时必须给内容，不能空；但不得把协议标记透传给客户端。"""
    status, content, finish = asyncio.run(_run_case(stream=True))
    assert status == 200, f"预期 200，实际 {status}"
    assert content.strip(), (
        "流式响应为空 —— 修复前就是这样（early-close 失败后直接 stop）"
    )
    # 2026-11-24 起：兜底要剥掉 trigger / <function_calls>，只留可读内容或一句提示
    assert "<function_calls" not in content and "_Start/>" not in content, (
        f"协议标记不该出现在正文里，实际: {content[:200]!r}"
    )


def test_non_stream_failure_keeps_content():
    """非流式本来就有 fallback，回归保护。"""
    status, content, finish = asyncio.run(_run_case(stream=False))
    assert status == 200, f"预期 200，实际 {status}"
    assert content.strip(), "非流式也不该为空"


def main_() -> int:
    tests = [test_stream_failure_returns_content_not_empty,
             test_non_stream_failure_keeps_content]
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