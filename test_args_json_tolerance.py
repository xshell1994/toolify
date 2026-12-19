"""回归：args_json 尾部多出括号/逗号时不该判成解析失败。

2026-11-24 实测（DEBUG 日志抓到的 tabbit-default 真实输出）：

    <args_json><![CDATA[{"description": "...", "command": "find . ..."}}}]]></args_json>
                                                                        ^^^ 多两个 }

`json.loads` 报 `Extra data: line 1 column 165` → 判 syntax_error → rewrite 重试。

期望：只要多出来的是纯括号/逗号这类噪声，就认作同一个对象；如果后面是真正
不同的内容（例如第二个 JSON 对象），仍然算失败，不瞎认。

运行：  .venv/bin/python test_args_json_tolerance.py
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

TRIG = "<Function_Json9_Start/>"

CALL = (
    TRIG + "\n<function_calls>\n    <function_call>\n"
    "        <tool>bash</tool>\n"
    "        <args_json><![CDATA["
    '{"description": "List the top 20 files", "command": "find . -maxdepth 1 -type f -printf \'%s\\\\t%p\\\\n\' | sort -rn | head -20"'
)


def _calls(payload_suffix: str):
    xml = CALL + payload_suffix + "]]></args_json>\n    </function_call>\n</function_calls>"
    return main.parse_function_calls_xml(xml, TRIG)


def test_extra_closing_braces():
    """线上样本：`}}}` 收尾（多两个右括号）。"""
    calls = _calls("}}}")
    assert calls, "多写两个 } 不应判失败"
    args = calls[0]["args"]
    assert args["description"] == "List the top 20 files", args
    assert "find ." in args["command"], args


def test_extra_trailing_comma():
    calls = _calls("},")
    assert calls, "尾部多逗号不应判失败"
    assert "find ." in calls[0]["args"]["command"]


def test_extra_closing_bracket():
    calls = _calls("}]")
    assert calls, "尾部多一个 ] 不应判失败"
    assert calls[0]["args"]["command"].startswith("find .")


def test_valid_payload_unchanged():
    calls = _calls("}")
    assert calls, "正常写法必须照旧可解析"
    assert calls[0]["args"]["description"] == "List the top 20 files"


def test_second_object_still_rejected():
    """后面跟了真正的内容（第二个 JSON 对象）→ 仍然失败，不能瞎认。"""
    calls = _calls('}}{{ "other": 1 }')
    assert not calls, f"第二个对象不该被吞掉: {calls!r}"


def test_garbage_tail_rejected():
    calls = _calls('}} NOT_JSON_TAIL')
    assert not calls, f"尾部有真内容就该失败: {calls!r}"


def main_() -> int:
    tests = [
        test_extra_closing_braces,
        test_extra_trailing_comma,
        test_extra_closing_bracket,
        test_valid_payload_unchanged,
        test_second_object_still_rejected,
        test_garbage_tail_rejected,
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
