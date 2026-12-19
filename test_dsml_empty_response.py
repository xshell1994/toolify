"""DSML 空响应回归测试（先失败，再修复）。

对应 2026-11-23 22:53 线上事故：tabbit-deepseek-v4-1-flash 输出原生 DSML
工具调用 → 参数被吞 → schema 校验失败 → 重试被跳过 → 返回空 content。

运行：  .venv/bin/python test_dsml_empty_response.py
"""
from __future__ import annotations

import os
import sys

# main.py 导入时会建全局 httpx.AsyncClient；NO_PROXY 里的 "[::1]" 会把它炸掉。
for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import logging
from types import SimpleNamespace as NS

logging.disable(logging.CRITICAL)

from main import (  # noqa: E402
    _convert_dsml_to_function_calls,
    _has_dsml_end,
    _has_spark_tool_call,
    find_last_trigger_signal_outside_think,
    parse_function_calls_xml,
    validate_parsed_tools,
)

B = "\uff5c"  # 全角竖线，DSML 用的是它
TRIG = "<Function_TEST_Start/>"


def dsml(calls: list[tuple[str, list[tuple[str, str]]]], close_params: bool) -> str:
    """构造 DeepSeek 原生 DSML。close_params=False 复刻模型真实输出（参数不闭合）。"""
    out = [f"<{B}{B}DSML{B}{B}tool_calls>"]
    for name, params in calls:
        out.append(f'<{B}{B}DSML{B}{B}invoke name="{name}">')
        for k, v in params:
            tail = f"</{B}{B}DSML{B}{B}parameter>" if close_params else ""
            out.append(
                f'<{B}{B}DSML{B}{B}parameter name="{k}" string="true">{v}{tail}'
            )
        out.append(f"</{B}{B}DSML{B}{B}invoke>")
    out.append(f"</{B}{B}DSML{B}{B}tool_calls>")
    return "\n".join(out)


BASH_TOOL = NS(
    function=NS(
        name="bash",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["command", "description"],
        },
    )
)
TOOLS = [BASH_TOOL]


# ── Bug 3：结束标签匹配 ────────────────────────────────────────────────────
def test_has_dsml_end_recognises_tool_calls():
    """真实结束标签是 </｜DSML｜ calls>，旧正则只认 calls>，匹配不到。"""
    assert _has_dsml_end(f"</{B}{B}DSML{B}{B}tool_calls>") is True, "漏了 tool_calls>"
    assert _has_dsml_end(f"</{B}{B}DSML{B}{B}calls>") is True, "漏了 calls>"
    assert _has_dsml_end("</||DSML||tool_calls>") is True, "漏了 ASCII 竖线"
    assert _has_dsml_end("普通文本没有 DSML") is False


# ── Bug 2：参数不闭合时吞掉后续参数 ───────────────────────────────────────
def test_dsml_params_without_closing_tags():
    """模型不写 </parameter> 时，command 的值不能把 description 一起吃掉。"""
    text = dsml([("bash", [("command", "ls -la"), ("description", "列出目录")])],
                close_params=False)
    parsed = parse_function_calls_xml(text, TRIG)
    assert parsed is not None, "DSML 解析整体返回 None"
    assert len(parsed) == 1, f"应解析出 1 个调用，实际 {len(parsed)}"
    args = parsed[0]["args"]
    assert args.get("command", "").strip() == "ls -la", f"command 被污染: {args.get('command')!r}"
    assert "description" in args, f"description 丢失，只有 keys={list(args)}"


def test_dsml_params_with_closing_tags():
    """闭合标签写法也不能把 </parameter> 残留进参数值。"""
    text = dsml([("bash", [("command", "ls -la"), ("description", "列出目录")])],
                close_params=True)
    parsed = parse_function_calls_xml(text, TRIG)
    assert parsed is not None
    args = parsed[0]["args"]
    assert args.get("command", "").strip() == "ls -la", f"残留标签: {args.get('command')!r}"
    assert args.get("description", "").strip() == "列出目录", f"残留标签: {args.get('description')!r}"


def test_dsml_multi_call_params():
    """多个 invoke 各自的参数都要完整。"""
    text = dsml(
        [("bash", [("command", "ls"), ("description", "列目录")]),
         ("read_file", [("path", "/etc/hostname")])],
        close_params=False,
    )
    parsed = parse_function_calls_xml(text, TRIG)
    assert parsed is not None and len(parsed) == 2, f"应 2 个调用，实际 {parsed}"
    assert parsed[0]["args"].get("command", "").strip() == "ls"
    assert "description" in parsed[0]["args"]
    assert parsed[1]["args"].get("path", "").strip() == "/etc/hostname"


def test_dsml_passes_schema_validation():
    """解析对了，schema 校验也要过（这是空响应的直接触发点）。"""
    text = dsml([("bash", [("command", "ls -la"), ("description", "列出目录")])],
                close_params=False)
    parsed = parse_function_calls_xml(text, TRIG)
    assert parsed is not None
    err = validate_parsed_tools(parsed, TOOLS)
    assert err is None, f"schema 校验失败: {err}"


# ── Bug 4：重试守卫把 DSML 直接挡掉 ──────────────────────────────────────
def test_retry_gate_allows_dsml_without_trigger():
    """DSML 不带随机 trigger，但它是合法的工具调用，必须允许重试。"""
    from main import _should_attempt_fc_retry

    text = dsml([("bash", [("command", "ls")])], close_params=True)
    assert find_last_trigger_signal_outside_think(text, TRIG) == -1
    assert _has_spark_tool_call(text) is False
    assert _should_attempt_fc_retry(text, TRIG) is True, "DSML 被重试守卫挡掉了"

    plain = "这就是普通回答，没有任何工具调用。"
    assert _should_attempt_fc_retry(plain, TRIG) is False, "普通文本不该重试"


# ── 跑起来 ───────────────────────────────────────────────────────────────
def main() -> int:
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
    sys.exit(main())