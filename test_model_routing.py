"""回归：未知模型名不得静默路由到默认上游。

2026-11-24 之前的坑：请求 `totally-unknown-model-xyz` 时，toolify 只打一行
WARNING，然后把请求丢给 DEFAULT_SERVICE（genspark）。genspark 一挂，客户端
拿到的是 genskpark 的 502 —— 看起来像"这个模型挂了"，实际是模型名根本不存在。

期望：
  * 未知模型 → 404，错误信息里带上模型名，一眼能看出是名字写错
  * 已知模型 → 照旧解析到对应上游
  * `strict_model_routing: false` 时退回旧行为（给需要兜底的场景留后路）

运行：  .venv/bin/python test_model_routing.py
"""
from __future__ import annotations

import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

from fastapi import HTTPException  # noqa: E402

import main  # noqa: E402

UNKNOWN = "totally-unknown-model-xyz"


def _features():
    return main.app_config.features


def test_known_model_routes():
    service, actual = main.find_upstream("tabbit-default")
    assert service.get("name") == "tabbit", service.get("name")
    assert actual == "tabbit-default"


def test_alias_still_routes():
    """别名映射（如果有配）不能被严格模式误伤。"""
    if not main.ALIAS_MAPPING:
        return
    alias = next(iter(main.ALIAS_MAPPING))
    service, _ = main.find_upstream(alias)
    assert service, f"别名 {alias} 没解析出上游"


def test_unknown_model_rejected():
    old = _features().strict_model_routing
    _features().strict_model_routing = True
    try:
        try:
            main.find_upstream(UNKNOWN)
        except HTTPException as exc:
            assert exc.status_code == 404, f"期望 404，实际 {exc.status_code}"
            assert UNKNOWN in str(exc.detail), f"错误信息里没带模型名: {exc.detail!r}"
        else:
            raise AssertionError("未知模型被静默接受了（应当 404）")
    finally:
        _features().strict_model_routing = old


def test_unknown_model_falls_back_only_with_default():
    """关掉严格模式后，只在这台网关还配了默认上游时才回退。

    2026-11-24 起 genspark 被移出，配置里没有 is_default 上游了 ——
    此时关掉开关也必须 404，不能拿 None 去 .get() 崩掉。
    """
    old = _features().strict_model_routing
    _features().strict_model_routing = False
    try:
        try:
            service, actual = main.find_upstream(UNKNOWN)
        except HTTPException as exc:
            assert main.DEFAULT_SERVICE is None, f"有默认上游却 404 了: {exc.detail}"
            assert exc.status_code == 404
        else:
            assert main.DEFAULT_SERVICE is not None, "没有默认上游却回退了"
            assert service, "关掉严格模式后应回退到默认上游"
            assert actual == UNKNOWN, f"模型名应原样透传，实际 {actual!r}"
    finally:
        _features().strict_model_routing = old


def test_error_envelope_is_openai_shaped():
    """线上实测过：404 曾被包装成 server_error/internal_error，误导排查。"""
    import asyncio
    import httpx

    async def call():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-toolify-guest"},
                json={"model": UNKNOWN, "messages": [{"role": "user", "content": "hi"}]},
                timeout=30,
            )

    r = asyncio.run(call())
    assert r.status_code == 404, f"期望 404，实际 {r.status_code}: {r.text[:120]}"
    err = r.json().get("error") or {}
    assert err.get("code") == "model_not_found", f"错误码不对: {err}"
    assert err.get("type") == "invalid_request_error", f"错误类型不对: {err}"
    assert UNKNOWN in (err.get("message") or ""), f"错误信息里没带模型名: {err}"


def test_genspark_models_are_gone():
    """genspark 已移出 toolify：它的模型名必须 404，不能又落到别处。"""
    old = _features().strict_model_routing
    _features().strict_model_routing = True
    try:
        for name in ("claude-opus-4-7", "gpt-5.4", "gemini-2.5-flash"):
            try:
                main.find_upstream(name)
            except HTTPException as exc:
                assert exc.status_code == 404, f"{name}: 期望 404，实际 {exc.status_code}"
            else:
                raise AssertionError(f"{name} 仍能解析到上游（genspark 没删干净？）")
    finally:
        _features().strict_model_routing = old


def test_no_default_service_does_not_crash():
    """没有 is_default 上游时，非严格模式也不能崩（以前会 AttributeError）。"""
    old_flag = _features().strict_model_routing
    old_default = main.DEFAULT_SERVICE
    _features().strict_model_routing = False
    main.DEFAULT_SERVICE = None
    try:
        try:
            main.find_upstream(UNKNOWN)
        except HTTPException as exc:
            assert exc.status_code == 404, f"期望 404，实际 {exc.status_code}"
        else:
            raise AssertionError("没有默认上游时应 404")
    finally:
        main.DEFAULT_SERVICE = old_default
        _features().strict_model_routing = old_flag


def main_() -> int:
    tests = [
        test_known_model_routes,
        test_alias_still_routes,
        test_unknown_model_rejected,
        test_unknown_model_falls_back_only_with_default,
        test_error_envelope_is_openai_shaped,
        test_genspark_models_are_gone,
        test_no_default_service_does_not_crash,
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
