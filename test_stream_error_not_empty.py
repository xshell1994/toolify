"""上游 5xx / 网络错误时，流式响应不得是「空完成」。

线上表现：上游 502 → 客户端收到 HTTP 200 + 一个空 finish_reason=stop，
看起来就是模型的空回答。实际 toolify 发的是 SSE `error` 事件，但部分
OpenAI 兼容客户端（DSH/magpie）会忽略它，最终呈现为空白。

Run:  .venv/bin/python test_stream_error_not_empty.py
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

AUTH = {"Authorization": "Bearer sk-toolify-tabbit"}


def _make_upstream(status: int) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers={"content-type": "application/json"},
            content=json.dumps(
                {"error": {"message": "upstream exploded", "type": "upstream"}}
            ).encode(),
        )

    return httpx.MockTransport(handler)


def _parse_sse(text: str) -> tuple[str, list[dict], str | None]:
    content = ""
    errors: list[dict] = []
    finish = None
    for line in text.splitlines():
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
            errors.append(obj["error"])
            continue
        choices = obj.get("choices") or [{}]
        delta = choices[0].get("delta") or {}
        content += delta.get("content") or ""
        finish = choices[0].get("finish_reason") or finish
    return content, errors, finish


async def _stream_once(status: int) -> tuple[int, str, list[dict], str | None]:
    main.http_client = httpx.AsyncClient(transport=_make_upstream(status))
    try:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://toolify-test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=AUTH,
                json={
                    "model": "tabbit-deepseek-v4-1-flash",
                    "messages": [{"role": "user", "content": "你好"}],
                    "stream": True,
                    "max_tokens": 100,
                },
                timeout=120,
            )
        content, errors, finish = _parse_sse(resp.text)
        return resp.status_code, content, errors, finish
    finally:
        await main.http_client.aclose()


def test_stream_502_is_not_silent():
    status, content, errors, finish = asyncio.run(_stream_once(502))
    assert status == 200, f"流式已开头，HTTP 只能是 200，实际 {status}"
    assert errors, "应当保留 SSE error 事件（规范做法）"
    assert content.strip(), (
        "上游 5xx 时必须给出可见内容，否则客户端看到的是空回答"
    )
    assert finish == "stop", f"finish_reason 应为 stop，实际 {finish}"


def test_stream_429_is_not_silent():
    status, content, errors, finish = asyncio.run(_stream_once(429))
    assert errors, "429 也应有 error 事件"
    assert content.strip(), "429 同样不能空"


def test_error_notice_mentions_reason():
    _, content, _, _ = asyncio.run(_stream_once(502))
    lowered = content.lower()
    assert ("上游" in content) or ("upstream" in lowered) or ("暂时" in content), (
        f"提示应说明来源，实际: {content!r}"
    )


def main_() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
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