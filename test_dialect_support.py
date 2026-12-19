"""回归：新增方言（Qwen 原生 JSON / Hermes 裸 JSON / Kimi 原生）的检测 + 解析 + 防泄漏。

2026-11-25：dsh 用 bailian-mobile/qwen3.8-max 时，模型漏 trigger 信号直接吐
<function_calls>…，标记漏成正文。随后补齐了裸 <function_calls>。本轮继续补齐
三种常见「不听话」方言：
  1. Qwen/DashScope 原生   <tool_call>{"name":..,"arguments":{..}}</tool_call>
  2. Hermes 裸单调用 JSON   {"name":..,"arguments":{..}}
  3. Kimi 原生             <|tool_call_begin|>functions.bash:0<|tool_call_argument_begin|>{..}

要求：流式阶段必须被识别（不能漏成正文）；解析必须还原成工具调用；普通 JSON/正文
不能被误吞。

运行：  .venv/bin/python test_dialect_support.py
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

QWEN_JSON = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
HERMES_JSON = '{"name": "bash", "arguments": {"command": "ls"}}'
KIMI = ('<|tool_calls_section_begin|><|tool_call_begin|>functions.bash:0'
        '<|tool_call_argument_begin|>{"command":"ls"}<|tool_call_end|>'
        '<|tool_calls_section_end|>')


def _feed(text, step=5, allow_bare_fc=True):
    det = main.StreamingFunctionCallDetector(TRIG, allow_bare_fc=allow_bare_fc)
    emitted = []
    for i in range(0, len(text), step):
        _, out = det.process_chunk(text[i:i + step])
        if out:
            emitted.append(out)
    parsed = det.finalize()
    if parsed is None:
        # Mirror the real stream path: tail held back in `detecting` state is
        # flushed through the leak guard at stream end.
        if det.state == "detecting" and det.content_buffer:
            emitted.append(main._finalize_fallback_text(det.content_buffer, TRIG))
        parsed = main.parse_function_calls_xml(text, TRIG)
    return det, "".join(emitted), parsed


def _assert_dialect(name, text, step=5):
    det, emitted, parsed = _feed(text, step=step)
    assert det.state == "tool_parsing", f"{name}: 流式未进入解析 state={det.state}"
    assert parsed and parsed[0]["name"] == "bash", f"{name}: 解析失败 {parsed}"
    assert "<tool_call" not in emitted.lower(), f"{name}: 标记漏成正文 {emitted!r}"
    assert "<|tool_call" not in emitted.lower(), f"{name}: Kimi 标记漏成正文 {emitted!r}"
    assert not main._EXTRA_LEAK_RE.search(emitted), f"{name}: 方言标记漏成正文 {emitted!r}"


def test_qwen_native_json(step=5):
    _assert_dialect("qwen", QWEN_JSON, step)


def test_qwen_native_json_char_by_char(step=1):
    _assert_dialect("qwen", QWEN_JSON, step)


def test_hermes_bare_json():
    _assert_dialect("hermes", HERMES_JSON, 3)


def test_kimi_native():
    _assert_dialect("kimi", KIMI, 4)


def test_plain_json_not_swallowed():
    plain = '{"name": "张三", "age": 1}'
    det, emitted, parsed = _feed(plain, step=3)
    assert parsed is None, parsed
    assert "张三" in emitted, emitted


def test_plain_json_with_args_key_not_parsed_without_tools():
    det = main.StreamingFunctionCallDetector(TRIG, allow_bare_fc=False)
    emitted = []
    for i in range(0, len(HERMES_JSON), 3):
        _, out = det.process_chunk(HERMES_JSON[i:i + 3])
        if out:
            emitted.append(out)
    assert det.state == "detecting"
    assert HERMES_JSON[:10] in "".join(emitted) or HERMES_JSON in "".join(emitted)


def test_leak_flags():
    assert main._has_fc_leak(KIMI) is True
    assert main._has_fc_leak(QWEN_JSON) is True
    assert main._has_fc_leak('{"name":"张三","age":1}') is False


def test_sanitize_kimi_marker():
    out = main._finalize_fallback_text("跑完了。\n" + KIMI, TRIG)
    assert "<|tool_call" not in out.lower(), out
    assert "跑完了" in out, out


def test_retry_triggers():
    assert main._should_attempt_fc_retry(KIMI, TRIG) is True
    assert main._should_attempt_fc_retry(HERMES_JSON, TRIG) is True


# ── P2/P3 dialects ────────────────────────────────────────────────────────
CLAUDE = ('<function_calls><invoke name="bash">'
          '<parameter name="command">ls</parameter></invoke></function_calls>')
MISTRAL = '[TOOL_CALLS] [{"name": "bash", "arguments": {"command": "ls"}}]'
LLAMA = '<|python_tag|>{"name": "bash", "parameters": {"command": "ls"}}'
PHI = '<|tool|>{"name": "bash", "arguments": {"command": "ls"}}<|/tool|>'
GEMMA = '<start_function_call>call:bash{command:<escape>"ls"<escape>}<end_function_call>'
HARMONY = ('<|channel|>commentary to=functions.bash <|constrain|>json'
           '<|message|>{"command":"ls"}<|call|>')
DOUBAO = ('<|FunctionCallBegin|>[{"name": "bash", "arguments": {"command": "ls"}}]'
          '<|FunctionCallEnd|>')
HARMONY_FINAL = '<|channel|>final<|message|>你好，我是助手。<|end|>'


def test_claude_invoke():
    _assert_dialect("claude", CLAUDE, 6)


def test_mistral_tool_calls():
    _assert_dialect("mistral", MISTRAL, 5)


def test_llama_python_tag():
    _assert_dialect("llama", LLAMA, 5)


def test_phi_tool():
    _assert_dialect("phi", PHI, 5)


def test_gemma_function_call():
    _assert_dialect("gemma", GEMMA, 6)


def test_harmony_tool_call():
    _assert_dialect("harmony", HARMONY, 6)


def test_doubao_function_call():
    _assert_dialect("doubao", DOUBAO, 6)


def test_harmony_final_not_swallowed():
    # final 是正常回答：不能当成工具调用去 retry
    assert main._should_attempt_fc_retry(HARMONY_FINAL, TRIG) is False
    # 但 harmony 控制标记必须被清洗，正文要保留
    cleaned = main._finalize_fallback_text(HARMONY_FINAL, TRIG)
    assert "你好" in cleaned, cleaned
    assert "<|channel|>" not in cleaned and "final" not in cleaned, cleaned


def test_p23_leak_and_sanitize():
    assert main._has_fc_leak(MISTRAL) is True
    assert main._has_fc_leak(CLAUDE) is True
    # 纯正文 + 无内容标记：剥掉标记、正文保留
    keep = main._finalize_fallback_text("跑完了\n<|python_tag|>", TRIG)
    assert "跑完了" in keep and "python_tag" not in keep, keep
    # 正文 + 工具 JSON：绝不泄漏 JSON/标记（退化成提示也接受）
    out = main._finalize_fallback_text("跑完了\n" + MISTRAL, TRIG)
    assert "[TOOL_CALLS]" not in out and "arguments" not in out, out


CASES = [
    test_qwen_native_json,
    test_qwen_native_json_char_by_char,
    test_hermes_bare_json,
    test_kimi_native,
    test_plain_json_not_swallowed,
    test_plain_json_with_args_key_not_parsed_without_tools,
    test_leak_flags,
    test_sanitize_kimi_marker,
    test_retry_triggers,
    test_claude_invoke,
    test_mistral_tool_calls,
    test_llama_python_tag,
    test_phi_tool,
    test_gemma_function_call,
    test_harmony_tool_call,
    test_doubao_function_call,
    test_harmony_final_not_swallowed,
    test_p23_leak_and_sanitize,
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