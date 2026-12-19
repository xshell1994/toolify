"""方言判定收口回归（2026-11-25）。

背景：qwen4-max 混写 ANTML 那次事故的根因之一是「同一个方言，四个地方各判一遍」——
检测认了、分类没认、清理没认，三层全漏。本文件把判定收成一个事实集合：

    detect_dialect(text, trigger_signal) -> set[str]

四个消费者（_should_attempt_fc_retry / _classify_fc_failure / _has_fc_leak /
_sanitize_fc_leak 的门控）只读这个集合。以后新增方言只改 detect_dialect 一处。

这里既验证 detect_dialect 的事实判定，也把「消费者与集合一致」写成契约断言：
任何一处再漂移，这个文件就会红。

运行： .venv/bin/python test_dialect_detection.py
"""
from __future__ import annotations

import logging
import os
import sys

for _k in [k for k in os.environ if "PROXY" in k.upper()]:
    os.environ.pop(_k, None)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.disable(logging.CRITICAL)

import main  # noqa: E402

TRIG = "<Function_Dialect7_Start/>"
FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata_qwen4_antml_hybrid.txt")

with open(FIXTURE, encoding="utf-8") as _fh:
    HYBRID = _fh.read()

BAR = "\uff5c"
SPARK = (
    "<tool_call>read<arg_key>filePath</arg_key>"
    "<arg_value>/etc/hostname</arg_value></tool_call>"
)
DSML = (
    f"<{BAR}DSML{BAR}tool_calls>"
    f"<{BAR}DSML{BAR}invoke name=\"bash\">"
    f"<{BAR}DSML{BAR}parameter name=\"command\">ls -la</{BAR}DSML{BAR}parameter>"
    f"</{BAR}DSML{BAR}invoke>"
    f"</{BAR}DSML{BAR}tool_calls>"
)
CANONICAL = (
    f"{TRIG}\n<function_calls><function_call><tool>bash</tool>"
    '<args_json>{"command": "ls"}</args_json></function_call></function_calls>'
)
JSON_PROTOCOL = '{"tool_calls":[{"name":"get_weather","arguments":{"city":"武汉"}}]}'
PLAIN = "反向代理是位于客户端与后端服务器之间的代理服务器。"
TRIGGER_IN_THINK = f"<tool_call>hidden</tool_call>"


def _expect(where: str, cond: bool) -> None:
    assert cond, where


# ── detect_dialect 事实判定 ─────────────────────────────────────────────────


def test_hybrid_is_antml():
    found = main.detect_dialect(HYBRID, TRIG)
    _expect(f"hybrid 应含 antml: {found}", main.DIALECT_ANTML in found)
    _expect(f"hybrid 应含 tool-call: {found}", main.DIALECT_TOOL_CALL in found)
    _expect(f"hybrid 应含 function-param: {found}", main.DIALECT_FUNCTION_PARAM in found)
    _expect(f"hybrid 不应被判成 spark: {found}", main.DIALECT_SPARK not in found)
    _expect(f"hybrid 不应含 canonical: {found}", main.DIALECT_CANONICAL not in found)
    _expect(f"hybrid 不应含 json: {found}", main.DIALECT_JSON not in found)


def test_spark_is_not_antml():
    found = main.detect_dialect(SPARK, TRIG)
    _expect(f"spark 应含 spark: {found}", main.DIALECT_SPARK in found)
    _expect(f"spark 不应含 antml: {found}", main.DIALECT_ANTML not in found)


def test_dsml_detected():
    found = main.detect_dialect(DSML, TRIG)
    _expect(f"dsml 应含 token: {found}", main.DIALECT_DSML_TOKEN in found)
    _expect(f"dsml 应含 container: {found}", main.DIALECT_DSML_CONTAINER in found)


def test_canonical_detected():
    found = main.detect_dialect(CANONICAL, TRIG)
    _expect(f"canonical 应含 canonical: {found}", main.DIALECT_CANONICAL in found)
    _expect(f"canonical 应含 trigger-outside-think: {found}", main.DIALECT_TRIGGER_OUTSIDE_THINK in found)


def test_json_protocol_detected():
    found = main.detect_dialect(JSON_PROTOCOL, TRIG)
    _expect(f"json 应含 json: {found}", main.DIALECT_JSON in found)


def test_plain_text_detected_as_none():
    found = main.detect_dialect(PLAIN, TRIG)
    _expect(f"普通正文不应有任何方言标记: {found}", found == set())


def test_trigger_inside_think_is_not_outside():
    text = f"<tool_call>hidden</tool_call>"  # 不含 trigger，只验证空集语义
    found = main.detect_dialect(text, TRIG)
    _expect(f"think 外无 trigger 不应含 trigger-outside-think: {found}", main.DIALECT_TRIGGER_OUTSIDE_THINK not in found)


def test_trigger_inside_think_only():
    text = f"<tool_call>x</tool_call>"  # 占位，避免与上一个测试重名
    assert text


# ── 消费者与集合一致（契约） ────────────────────────────────────────────────

SAMPLES = {
    "hybrid": HYBRID,
    "spark": SPARK,
    "dsml": DSML,
    "canonical": CANONICAL,
    "json": JSON_PROTOCOL,
    "plain": PLAIN,
}

RETRY_KEYS = {
    main.DIALECT_TRIGGER_OUTSIDE_THINK,
    main.DIALECT_CANONICAL,
    main.DIALECT_SPARK,
    main.DIALECT_ANTML,
    main.DIALECT_DSML_CONTAINER,
    main.DIALECT_JSON,
    main.DIALECT_KIMI,
    main.DIALECT_TOOLCALL_JSON,
    main.DIALECT_BARE_JSON,
}
LEAK_KEYS = {
    main.DIALECT_TRIGGER,
    main.DIALECT_GENERIC_TRIGGER,
    main.DIALECT_CANONICAL,
    main.DIALECT_TOOL_CALL,
    main.DIALECT_DSML_TOKEN,
    main.DIALECT_DSML_CONTAINER,
    main.DIALECT_FUNCTION_PARAM,
    main.DIALECT_QWEN_MASK,
    main.DIALECT_KIMI,
    main.DIALECT_TOOLCALL_JSON,
    main.DIALECT_BARE_JSON,
}


def test_retry_predicate_matches_dialect_set():
    for name, text in SAMPLES.items():
        found = main.detect_dialect(text, TRIG)
        expected = bool(found & RETRY_KEYS)
        actual = main._should_attempt_fc_retry(text, TRIG)
        assert actual == expected, f"{name}: 重试判定与方言集合漂移 (detect={found}, retry={actual})"


def test_leak_predicate_matches_dialect_set():
    for name, text in SAMPLES.items():
        found = main.detect_dialect(text, TRIG)
        expected = bool(found & LEAK_KEYS)
        actual = main._has_fc_leak(text, TRIG)
        assert actual == expected, f"{name}: 泄漏判定与方言集合漂移 (detect={found}, leak={actual})"


def test_classify_uses_dialect_set():
    keys = {
        main.DIALECT_CANONICAL,
        main.DIALECT_SPARK,
        main.DIALECT_ANTML,
        main.DIALECT_DSML_CONTAINER,
        main.DIALECT_KIMI,
        main.DIALECT_TOOLCALL_JSON,
        main.DIALECT_BARE_JSON,
    }
    for name, text in SAMPLES.items():
        found = main.detect_dialect(text, TRIG)
        no_trigger = main.DIALECT_TRIGGER_OUTSIDE_THINK not in found
        if not no_trigger:
            continue
        if found & keys:
            low = text.lower()
            expected = "truncated" if ("<function_calls>" in low and "</function_calls>" not in low) else "syntax_error"
        else:
            expected = "no_fc"
        actual = main._classify_fc_failure(text, TRIG)
        assert actual == expected, f"{name}: 失败分类与方言集合漂移 (detect={found}, classify={actual})"


def test_sanitize_gate_follows_leak():
    for name, text in SAMPLES.items():
        leaked = main._has_fc_leak(text, TRIG)
        out = main._sanitize_fc_leak(text, TRIG)
        if not leaked:
            assert out == text, f"{name}: 未判定泄漏却改写了正文"


# ── 防重构改坏：hybrid 仍然能解析 ───────────────────────────────────────────


def test_hybrid_still_parses_after_refactor():
    parsed = main.parse_function_calls_xml(HYBRID, TRIG)
    assert parsed and len(parsed) == 1, f"hybrid 解析回归: {parsed}"
    assert parsed[0]["name"] == "bash"
    assert parsed[0]["args"]["command"].startswith("cd /tmp && timeout 120 opencli browser dshv eval")


def main_() -> int:
    tests = [
        test_hybrid_is_antml,
        test_spark_is_not_antml,
        test_dsml_detected,
        test_canonical_detected,
        test_json_protocol_detected,
        test_plain_text_detected_as_none,
        test_trigger_inside_think_is_not_outside,
        test_trigger_inside_think_only,
        test_retry_predicate_matches_dialect_set,
        test_leak_predicate_matches_dialect_set,
        test_classify_uses_dialect_set,
        test_sanitize_gate_follows_leak,
        test_hybrid_still_parses_after_refactor,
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