"""回归：无 trigger signal 的裸 <function_calls> 必须被当成工具调用，不能泄漏成正文。

背景（2026-11-25 事故）：dsh 会话 session-e29c8627 连续 4 轮（turn 213-216）用
bailian-mobile-toolify/qwen3.8-max，模型在 44 万 token 上下文下漏掉了随机 trigger
信号，直接输出：

    <function_calls><function_call><tool>bash</tool><args_json>{…}</args_json>
    </function_call></function_calls><|mask_end|>

流式检测器只认 trigger / DSML / Spark / JSON，不认裸 <function_calls>，于是把这段
协议原文逐字符透传给客户端 —— 用户看到的就是"乱码"，而且工具实际没执行。

修复：检测器新增裸 <function_calls> 起点识别（仅当请求带 tools 时启用）；重试判定
也认它，解析失败时能触发纠错重写。

运行：  .venv/bin/python test_bare_fc_detection.py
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

TRIG = "<Function_TEST_Start/>"

# 线上原始样本（结构一致，命令内容取简）
BARE_FC = (
    "<function_calls>\n"
    "    <function_call>\n"
    "        <tool>bash</tool>\n"
    '        <args_json>{"command": "echo hi", "description": "demo"}</args_json>\n'
    "    </function_call>\n"
    "</function_calls>\n"
    "<|mask_end|>"
)

WITH_PROSE = "我先跑一下。\n" + BARE_FC


def _feed(text: str, allow_bare_fc: bool, step: int):
    det = main.StreamingFunctionCallDetector(TRIG, allow_bare_fc=allow_bare_fc)
    emitted = []
    for i in range(0, len(text), step):
        _, out = det.process_chunk(text[i:i + step])
        if out:
            emitted.append(out)
    return det, "".join(emitted), det.finalize()


def test_bare_fc_is_parsed():
    det, emitted, parsed = _feed(BARE_FC, True, 7)
    assert det.state == "tool_parsing", det.state
    assert parsed and parsed[0]["name"] == "bash", parsed
    assert "<function_call" not in emitted, emitted


def test_bare_fc_with_prose_keeps_prose():
    det, emitted, parsed = _feed(WITH_PROSE, True, 7)
    assert parsed and parsed[0]["name"] == "bash", parsed
    assert "我先跑一下" in emitted, emitted
    assert "<function_call" not in emitted, emitted


def test_split_across_single_char_chunks():
    det, emitted, parsed = _feed(BARE_FC, True, 1)
    assert parsed and parsed[0]["name"] == "bash", parsed
    assert "<function_call" not in emitted, emitted


def test_disabled_keeps_legacy_behaviour():
    det, emitted, parsed = _feed(BARE_FC, False, 7)
    assert det.state == "detecting", det.state
    assert parsed is None
    assert "<function_call" in emitted, "无 tool 请求时应保持旧行为，普通文本透传"


def test_retry_should_trigger_on_bare_fc():
    assert main._should_attempt_fc_retry(BARE_FC, TRIG) is True
    assert main._should_attempt_fc_retry("普通聊天，没有工具调用", TRIG) is False


def test_mask_marker_counts_as_leak_and_is_stripped():
    assert main._has_fc_leak("<|mask_end|>") is True
    out = main._finalize_fallback_text(
        "跑完了。\n<|mask_end|>", TRIG)
    assert "<|mask" not in out, out
    assert "跑完了" in out, out


def test_finalize_never_leaks_unknown_variant():
    # 故意用一个正则未必完全覆盖的畸形变体，最终也必须被兜底拦住
    weird = "<function_calls><function_call><tool>bash</tool><args_json>{bad json</args_json></function_call></function_calls>"
    out = main._finalize_fallback_text(weird, TRIG)
    assert "function_call" not in out, out
    assert out == main._FC_LEAK_NOTICE, out


def test_finalize_keeps_clean_prose():
    assert main._finalize_fallback_text("就是普通回答，没有工具。", TRIG) == "就是普通回答，没有工具。"


CASES = [
    test_bare_fc_is_parsed,
    test_bare_fc_with_prose_keeps_prose,
    test_split_across_single_char_chunks,
    test_disabled_keeps_legacy_behaviour,
    test_retry_should_trigger_on_bare_fc,
    test_mask_marker_counts_as_leak_and_is_stripped,
    test_finalize_never_leaks_unknown_variant,
    test_finalize_keeps_clean_prose,
]

if __name__ == "__main__":
    passed = 0
    for c in CASES:
        try:
            c()
            print(f"✅ {c.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"❌ {c.__name__}: {e}")
    print(f"\n{passed}/{len(CASES)} 通过")
    sys.exit(0 if passed == len(CASES) else 1)