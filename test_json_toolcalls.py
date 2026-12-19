"""回归：支持「纯 JSON」工具调用协议（星火 spark 用这种）。

2026-11-25 实测：spark-x-fast 在强势 XML 标记模板下，输出到 `<tool>get_weather</tool>`
就停住（finish=stop，24 tokens），永远写不完 `</function_calls>` → 解析失败 → 重试也失败。
换成 JSON 协议后一次就完整：

    {"tool_calls":[{"name":"get_weather","arguments":{"city":"武汉"}}]}

因此给 toolify 补上 JSON 协议的识别（非流式 + 流式都要），并让 spark 用 JSON 模板。

运行：  .venv/bin/python test_json_toolcalls.py
"""
from __future__ import annotations

import json
import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

import main  # noqa: E402

TRIG = "<Function_JSON_Start/>"
JSON_CALL = '{"tool_calls":[{"name":"get_weather","arguments":{"city":"武汉"}}]}'


def test_parse_json_tool_calls():
    calls = main.parse_function_calls_xml(JSON_CALL, TRIG)
    assert calls, "纯 JSON 回复应当能解析出工具调用"
    assert calls[0]["name"] == "get_weather", calls
    assert calls[0]["args"] == {"city": "武汉"}, calls


def test_parse_json_with_surrounding_text():
    text = "我来查一下。\n" + JSON_CALL + "\n"
    calls = main.parse_function_calls_xml(text, TRIG)
    assert calls and calls[0]["name"] == "get_weather", calls


def test_parse_json_arguments_as_string():
    payload = '{"tool_calls":[{"name":"get_weather","arguments":"{\\"city\\": \\"北京\\"}"}]}'
    calls = main.parse_function_calls_xml(payload, TRIG)
    assert calls and calls[0]["args"] == {"city": "北京"}, calls


def test_plain_json_without_tool_calls_ignored():
    assert main.parse_function_calls_xml('{"answer": "晴天"}', TRIG) is None


def test_detector_buffers_json_instead_of_streaming_it():
    detector = main.StreamingFunctionCallDetector(TRIG)
    yielded = ""
    pieces = [JSON_CALL[i:i + 7] for i in range(0, len(JSON_CALL), 7)]
    for piece in pieces:
        _, out = detector.process_chunk(piece)
        yielded += out
    assert detector.state == "tool_parsing", f"没有进入工具解析态（state={detector.state}）"
    assert yielded.strip() == "", f"JSON 不该被当成正文流出去: {yielded!r}"
    calls = detector.finalize()
    assert calls and calls[0]["name"] == "get_weather", calls


def test_plain_text_still_streams():
    """普通文本必须照常流出（检测器会先压住一小段用于判定信号，所以喂长一点）。"""
    detector = main.StreamingFunctionCallDetector(TRIG)
    text = "今天武汉是晴天，气温 9 度。" * 4
    yielded = ""
    for i in range(0, len(text), 10):
        _, out = detector.process_chunk(text[i:i + 10])
        yielded += out
    assert yielded.strip(), "普通文本必须照常输出"
    assert detector.state == "detecting", detector.state
    assert detector.finalize() in (None, [])


def main_() -> int:
    tests = [
        test_parse_json_tool_calls,
        test_parse_json_with_surrounding_text,
        test_parse_json_arguments_as_string,
        test_plain_json_without_tool_calls_ignored,
        test_detector_buffers_json_instead_of_streaming_it,
        test_plain_text_still_streams,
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
