"""回归：模型把 CDATA 收尾写成 `]>`（少一个 `]`）时不该判成解析失败。

2026-11-24 实测样本（DEBUG 日志里抓到，tabbit-default 真实输出）：

    <args_json><![CDATA[{"description": "...", "command": "ls -lS ... 2>/dev/null ..."}]></args_json>

CDATA 正确结尾是 `]]>`，模型只写了一个 `]`。后果链：
XML 解析报 `unclosed CDATA section` → 退到正则解析器 → args_json 里带着
`<![CDATA[…]>` → JSON 解析失败 → 判 syntax_error → 触发 rewrite 重试
（实测约 26% 的请求要多花一轮，每轮 3–6 秒）。

期望：解析器能容忍这种收尾，直接解析成功，不触发重试。

运行：  .venv/bin/python test_cdata_tolerance.py
"""
from __future__ import annotations

import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

import main  # noqa: E402

TRIG = "<Function_1C38_Start/>"

# 线上原始输出，一字未改（含 2>/dev/null 这种正文里带 `>` 的情况）
BROKEN_CDATA = (
    "\n\n" + TRIG + "\n"
    "<function_calls>\n"
    "    <function_call>\n"
    "        <tool>bash</tool>\n"
    '        <args_json><![CDATA[{"description": "List files in the current directory sorted by size to find the big file", "command": "ls -lS --block-size=K 2>/dev/null | head -n 20; echo \'---PWD---\'; pwd"}]></args_json>\n'
    "    </function_call>\n"
    "</function_calls>"
)

# 更狠一点：连 `>` 都没了
BROKEN_CDATA_NO_GT = BROKEN_CDATA.replace("]></args_json>", "]]</args_json>")

# 正常写法（回归保护）
GOOD_CDATA = BROKEN_CDATA.replace("]></args_json>", "]]></args_json>")

# 不带 CDATA 的普通写法
PLAIN_JSON = BROKEN_CDATA.replace("<![CDATA[", "").replace("]></args_json>", "</args_json>")


def _assert_parsed(text: str, label: str) -> None:
    calls = main.parse_function_calls_xml(text, TRIG)
    assert calls, f"{label}: 解析失败（返回 {calls!r}）"
    assert len(calls) == 1, f"{label}: 应解析出 1 个调用，实际 {len(calls)}"
    call = calls[0]
    assert call["name"] == "bash", f"{label}: 工具名错 {call['name']!r}"
    args = call["args"]
    assert args.get("description"), f"{label}: 丢 description -> {args}"
    assert args.get("command"), f"{label}: 丢 command -> {args}"
    assert "2>/dev/null" in args["command"], f"{label}: command 被截断 -> {args['command']!r}"


def test_broken_cdata_single_bracket():
    """模型少写一个 `]`：`]>` 收尾。"""
    _assert_parsed(BROKEN_CDATA, "broken CDATA ]>")


def test_broken_cdata_missing_gt():
    """连 `>` 都没有：`]]` 收尾。"""
    _assert_parsed(BROKEN_CDATA_NO_GT, "broken CDATA ]]")


def test_good_cdata_still_works():
    _assert_parsed(GOOD_CDATA, "good CDATA ]]>")


def test_plain_json_still_works():
    _assert_parsed(PLAIN_JSON, "plain JSON")


def test_gt_inside_json_not_mangled():
    """正文里的 `>` 不能被当成 CDATA 收尾（2>/dev/null 必须原样保留）。"""
    calls = main.parse_function_calls_xml(BROKEN_CDATA, TRIG)
    cmd = calls[0]["args"]["command"]
    assert cmd.count("2>/dev/null") == 1, f"命令被改写: {cmd!r}"


def main_() -> int:
    tests = [
        test_broken_cdata_single_bracket,
        test_broken_cdata_missing_gt,
        test_good_cdata_still_works,
        test_plain_json_still_works,
        test_gt_inside_json_not_mangled,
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
