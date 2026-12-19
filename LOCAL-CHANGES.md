# 本机改动（相对上游 Toolify）

本仓库是**本机在跑的 Toolify 快照**，不是干净的上游检出（上游 tarball/仓库已无 `.git`，
所以没有基线 commit 可比对）。这里记录相对上游加的补丁，免得日后重建时抓瞎。

## 唯一的改动主题：支持讯飞星火的 `<tool_call>` 方言

上游 Toolify 只会：
- 注入 `{trigger_signal}` + `<function_calls><function_call><tool>…</tool><args_json>…</args_json></function_call></function_calls>`；
- 检测 `trigger_signal` 后按这套 XML 解析。

而星火（`xinghuo.xfyun.cn`）**大多数时候根本不发 trigger signal**，直接吐它自己的方言：

```xml
<tool_call>read<arg_key>path</arg_key><arg_value>/etc/hostname</arg_value></tool_call>
```

并且会把工具名**首字母大写**（客户端注册的是小写），于是上游流程两条路都断：
解析器不认方言 → 判 `no_fc`；就算认出来，`validate_parsed_tools()` 严格匹配也会报
`Tool call #1: unknown tool 'Read'. Allowed tools: ['bash','edit','glob',…]`，
重试 3 次后把原始 content 原样透传给客户端。

## 改动清单（都在 `main.py`）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `validate_parsed_tools()`（约 :425） | `allowed_names = sorted(list(allowed.keys()))` 之后加大小写归一：`canonical = {name.lower(): name for name in allowed}`；遍历 `parsed_tools`，若 `name not in allowed` 且 `canonical.get(name.strip().lower())` 命中，则 `call["name"] = fixed`（回填**注册名**，客户端才认） |
| 2 | 流式检测器 | 新增 `_SPARK_TOOL_CALL_MARK = "<tool_call>"` 与 `_detect_spark_start(text, pos) -> "match"｜"partial"｜"none"`（简化版同 `_detect_dsml_start`）；在 `StreamingFunctionCallDetector.process_chunk()` 的 `dsml_state` 分支之后加 `spark_state` 分支（match → `self.state = "tool_parsing"`；partial → `break`） |
| 3 | `parse_function_calls_xml()` | 新增 `_SPARK_CALL_RE`（`<tool_call>\s*([A-Za-z_][\w.\-]*)\s*((?:<arg_key>…</arg_key>\s*<arg_value>…</arg_value>\s*)*)</tool_call>`，`re.IGNORECASE`）、`_SPARK_ARG_RE`、`_convert_spark_to_function_calls(text) -> str`（照抄既有 `_convert_dsml_to_function_calls` 的写法：把每个 `<tool_call>` 转成标准 `<function_call>`，原块从正文剥离后拼 `<function_calls>…</function_calls>`）；在 DSML 归一化块之后加 `if _SPARK_TOOL_CALL_MARK in xml_string.lower(): normalized = _convert_spark_to_function_calls(xml_string)` |
| 4 | `_attempt_streaming_fc_retry()` | 新增 `_has_spark_tool_call(text)` / `_has_spark_tool_end(text)`；把开头的 `if find_last_trigger_signal_outside_think(...) == -1: return None` 移到 `attempt == 0` 的解析之后，改成 `... == -1 and not _has_spark_tool_call(current_content)` |
| 5 | `_early_close`（约 :2772） | 条件追加 `or _has_spark_tool_end(detector.content_buffer)` |

## 补丁二：DeepSeek DSML 解析失败导致流式空响应（2026-11-23）

线上事故：DSH 调用 `tabbit-toolify/tabbit-deepseek-v4-1-flash`，返回
`completed response with no content`。日志实锤：

```
🔧 Normalized 2 DSML tool call(s) into function_calls XML
🔧 Applied DSML normalization before parsing
🔧 Tool/schema validation failed in stream finalize:
    Tool call #1 'bash': schema validation failed:
    bash: missing required property 'description'
⚠️ Streaming FC retry failed after 3 attempts
⚠️ Early finalize FC retry also failed, ending stream
   Output Tokens: 0          # 模型明明产出了 245 tokens
```

四个叠加缺陷：

| # | 位置 | 改动 |
|---|---|---|
| 1 | 流式 early-close 失败分支（约 :2989） | **致命**。失败后只发 `delta:{}` + `finish_reason:stop`，把 `detector.content_buffer` 整段丢弃。改为先透传 buffer 再 stop，与非流式路径（`:3049` `falling back to text output`）对齐 |
| 2 | `_convert_dsml_to_function_calls()` 的 `param_re_dsml` / `param_re_bare` | 参数值兜底边界原是 `$`（整个字符串末尾）。DeepSeek 原生 DSML **不写 `</parameter>` 闭合标签**，于是第一个参数把后面所有参数吞进自己的值里 → `description` 等 required 字段丢失 → schema 校验失败。改为 lookahead：下一个 `<DSML parameter` 开头、或 parameter/invoke/tool_calls/calls 的闭合标签、或串尾 |
| 3 | `_DSML_END_RE` | 正则只认 `…DSML… calls>`，而真实结束标签是 `…DSML… tool_calls>`。`_has_dsml_end()` 因此恒为 False，DSML 的 early-close 从不触发。改为 `(?:tool_calls\|calls)` |
| 4 | `_attempt_streaming_fc_retry()` + 非流式 `attempt_fc_parse_with_retry()` | 重试守卫要求串里出现随机 trigger signal；DSML 压根不产生 trigger，于是**一次都不重试**就放弃。抽出 `_should_attempt_fc_retry()`：trigger 在 think 外、或 Spark `<tool_call>`、或 DSML 标记，任一成立即允许重试 |

`_DSML_START_RE` / `_has_dsml_start()` 为配合第 4 条新增。

回归测试（都在本仓库）：

```bash
.venv/bin/python test_dsml_empty_response.py    # 6/6：解析 + 校验 + 守卫
.venv/bin/python test_dsml_fallback_e2e.py      # 2/2：MockTransport 伪造坏上游，断言流式不为空
```

`test_dsml_fallback_e2e.py` 在修复前的 `main.py` 上确实失败（`流式响应为空`），
修复后通过 —— 这是本次修复的 RED→GREEN 证据。

顺带修了两处测试工具自身的脆弱点：`test_parse_fc_fix.py` / `test_stream_dsml.py`
用 `^NAME = .*$` 抓常量，遇到多行 `re.compile(...)` 会 SyntaxError，改成多行抓取并补齐
`_SPARK_*` / `_detect_spark_start` / `_convert_spark_to_function_calls` 等依赖注入。

## 补丁三：流式上游错误不再伪装成「空回答」（2026-11-23）

第二个空响应来源，与 DSML 无关：上游（如 genspark）返回 **502** 时，
`if not has_fc or not trigger_signal:` 这条**纯透传分支不检查 status_code**，
直接把上游的错误 JSON 当 SSE 转发。客户端侧那行既不是 `data:` 也不是 SSE，
解析器整段忽略 → 表现为 `HTTP 200 + 空完成`。

FC 分支虽然会发 `{"error": ...}`，但部分 OpenAI 兼容客户端（DSH/magpie）
同样忽略 SSE error 事件，结果一样是空。

改动（都在 `main.py`）：

| 位置 | 改动 |
|---|---|
| 新增 `_stream_error_chunks()` | 统一产出四段：`error` 事件（规范）+ 一行 `content` 提示 + `finish_reason=stop` + `[DONE]`。内容提示保证任何客户端都不会看到空白 |
| 无 FC 透传分支 | `response.status_code != 200` 时读 body、记 error 日志、走 `_stream_error_chunks`，不再原样转发 |
| FC 分支的错误处理 | 同样换成 `_stream_error_chunks`，去掉重复的状态码→文案映射 |
| 新增 `_classify_upstream_error()` | 状态码→文案，两处共用 |

回归测试 `test_stream_error_not_empty.py`（3/3）：

```bash
.venv/bin/python test_stream_error_not_empty.py
```

修复前该测试 **0/3**（连 `error` 事件都没发出来），修复后 3/3。

## 补丁四：tabbit-default 工具标记泄漏成正文 + tiktoken 请求级 500（2026-11-24）

事故一：DSH 走 `tabbit-toolify/tabbit-default` 的那一轮，界面上出现「乱码」。

真相不是编码问题，是**工具协议标记被当正文返回了**（会话记录实锤：
`stopReason: "stop"`、无 `tool_calls`，content 就是标记原文）：

```
<Function_c6Xk_Start/>
<function_calls>
<function_call><tool>bash</tool><args_json><![CDATA[{…}]]</｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>
```

`<Function_xxxx_Start/>` 是 Toolify 自己生成的随机 trigger（`main.py:155`），
`</｜DSML｜ …>` 是 DeepSeek 原生 DSML 的闭合拼写 —— 模型把两套格式写混了。

两个原因叠加：

1. tabbit 上游当时**没有 `prompt_template`**，吃的是全局中性模板（`features.prompt_template`，
   “You can call tools…”）。agent 客户端（DSH）自带工具格式说明，中性模板压不住，
   模型就按自己熟悉的 DSML 收尾。
2. 泄漏本身是**补丁二 #1 的设计代价**：early-close 失败后「先透传 buffer 再 stop」，
   宁可给原文也不给空响应。所以没有 `<｜DSML｜ …>` 开标记时（这里只有闭合拼写），
   DSML 归一化空转 → 原文直接进正文。

改动（只动 `config.yaml`，代码零改动）：

| 位置 | 改动 |
|---|---|
| `upstream_services[name=tabbit].prompt_template` | 补上与 `chatgpt` 相同的强势四件套模板（“整条回复只能是 marker block” + 反例 + 硬规则），并加一节 **Output format lock**：闭合标签只准用 `</args_json></function_call></function_calls>`，明令禁止 `</｜DSML｜ parameter>` 这类 DSML 收尾；实在写不出就退化成纯文本 |

事故二（同时段硬故障）：`tiktoken` 从 `openaipublic.blob.core.windows.net` 拉
`cl100k_base` / `o200k_base` 编码文件被墙，`count_tokens()`（`main.py:93`）抛
`SSLError: UNEXPECTED_EOF_WHILE_READING`，**整个请求 500**。11-24 当天 15 次
`POST /v1/chat/completions 500`，全在 20:51–20:54 这一窗口。

改动（systemd drop-in，不动代码）：

| 位置 | 改动 |
|---|---|
| `~/.config/systemd/user/toolify.service.d/60-tiktoken-cache.conf` | `Environment=TIKTOKEN_CACHE_DIR=/home/xin/.cache/tiktoken`；编码文件已预置（`9b5ad71b…` = cl100k_base，`fb374d41…` = o200k_base），离线可加载 |

验证（2026-11-24 21:00 之后，重启后实测）：

```bash
# 离线加载（代理指向死端口也能解出 token）
env TIKTOKEN_CACHE_DIR=/home/xin/.cache/tiktoken HTTPS_PROXY=http://127.0.0.1:1 \
  .venv/bin/python -c 'import tiktoken;print(len(tiktoken.get_encoding("o200k_base").encode("离线")))'
# → 2

# 四组端到端：单工具 / tool_choice 强制 / 6 工具 / 16 工具 + 对抗性 agent system prompt
# 全部 finish_reason=tool_calls，content=None，无标记泄漏
```

日志确认：`🔧 Using per-upstream prompt template override`；重启后 tiktoken 段零 SSLError。
既有回归测试仍全绿：`test_dsml_empty_response.py 6/6`、
`test_dsml_fallback_e2e.py 2/2`、`test_stream_error_not_empty.py 3/3`。

**泄漏兜底（方案 B，2026-11-24 21:2x 落地）**：模型再写坏、重试 3 次仍失败时，
兜底不再把标记原文交给用户。新增（都在 `main.py`）：

| 位置 | 改动 |
|---|---|
| 新增 `_has_fc_leak(text, trigger_signal)` | 判定正文是否夹带内部协议：随机 trigger 或任意 `<Function_xxx_Start/>`、`<function_call(s)`、`<args_json`、DSML 标记（`</｜DSML｜ …>`） |
| 新增 `_sanitize_fc_leak(text, trigger_signal)` | 依次剥：整个 `<function_calls>…</function_calls>` 块（含 DSML 收尾的变体、含未闭合到串尾的变体）→ trigger → `<tool>x</tool>` 对 → 残留单标签 → DSML 标记；再收空白。**剥完为空时返回一句中文提示**（`_FC_LEAK_NOTICE`），保证不空 |
| 三处兜底透传点 | early-close 失败分支、流末 FC 失败分支、`detecting` 残留分支：`content_buffer` 先过 sanitize 再发，日志打 `🧹 Stripped leaked…` |
| 非流式 `No tool calls detected` 分支 | 同样 sanitize 后再写回 `message.content` |

设计取舍：只在**已经判定为解析失败的兜底路径**上清理，正文里合法提到 `<function_calls>` 的普通回答不会被误伤
（`_has_fc_leak` 要求出现 trigger / `<function_call` / `<args_json` / DSML 才动手）。

回归测试 `test_fc_leak_guard.py`（6/6：4 单元 + 2 端到端，用线上原始样本做夹具）：

```bash
.venv/bin/python test_fc_leak_guard.py
```

修复前 **0/6**（`AttributeError` + 端到端直接断言失败，泄漏原文完整重现），修复后 6/6。
`test_dsml_fallback_e2e.py` 的流式断言同步更新（原断言要求「透传原文」，与 B 冲突，
改成「不能空 + 不得残留标记」）。

## 补丁五：解析器容错 —— 别为了格式噪声白跑一轮重试（2026-11-24）

多轮压测发现：tabbit-default 首轮就有约 26% 的请求解析失败 → `requesting rewrite`
重试一次（每次多 3–6 秒、多一轮 token）。DEBUG 日志抓到两类真实写法：

1. **CDATA 收尾少一个 `]`**

   ```
   <args_json><![CDATA[{"description": "…", "command": "ls -lS 2>/dev/null …"}]></args_json>
   ```

   XML 报 `unclosed CDATA section` → 退到正则解析器 → args_json 里带着 `<![CDATA[` → JSON 失败。

2. **对象后面多写括号**

   ```
   <args_json><![CDATA[{"description": "…", "command": "find . …"}}}]]></args_json>
   ```

   `json.loads` 报 `Extra data: line 1 column 165`。

改动（都在 `main.py` 的 `parse_function_calls_xml()` 内）：

| 位置 | 改动 |
|---|---|
| `calls_xml` 拼好后 | CDATA 收尾修复：`(?<!\])(\]\]\|])(\s*</args_json\s*>)` → `]]>`。只修**紧贴 `</args_json>`** 的那种，正文里的 `>`（`2>/dev/null`、`head -20`）不受影响 |
| `_parse_args_json_payload()` | 先剥掉残留的 `<![CDATA[` 外壳（含 `]]>` / `]>` / `]]` 三种收尾）；`json.loads` 失败时再用 `JSONDecoder().raw_decode()` 取第一个对象，**尾部只允许 `}` `]` `,` 和空白**，出现别的字符仍判失败（第二个 JSON 对象、垃圾尾巴都会被拒） |

回归测试 `test_cdata_tolerance.py`（5/5）+ `test_args_json_tolerance.py`（6/6），夹具都是
DEBUG 日志里抓到的**线上原始输出**：

```bash
.venv/bin/python test_cdata_tolerance.py      # 修复前 2/5
.venv/bin/python test_args_json_tolerance.py  # 修复前 3/6
```

实测效果：修前同一说法 8 条请求触发 2 次 rewrite，修后同一说法 8 条 **0 次**。

## 补丁六：未知模型名不再静默兜底（2026-11-24）

原来的 `find_upstream()`：模型名匹配不到任何上游时只打一行 WARNING，然后把请求丢给
`DEFAULT_SERVICE`（genspark）。后果很误导：

- 客户端请求 `totally-unknown-model-xyz` → 被转发给 genspark → genspark 挂着 → 502
- 现场看起来像"这个模型坏了"，实际是**名字根本不存在**

改动：

| 位置 | 改动 |
|---|---|
| `config_loader.py` `FeaturesConfig` | 新增 `strict_model_routing`（默认 `true`） |
| `main.py` `find_upstream()` | 未匹配到上游且开关打开 → `HTTPException(404, "Model '<name>' is not configured on this gateway")`；开关关掉退回旧行为 |
| 新增 `_http_error_type_code()` | 状态码 →（type, code）唯一来源，`HTTPException` 处理器与端点内的 `except HTTPException` 共用 |
| 两处错误包装 | 原来 404 会被包成 `server_error`/`internal_error`，现在 404 → `invalid_request_error`/`model_not_found` |

`config.yaml` 的 `features` 里显式写了 `strict_model_routing: true`（带注释）。

回归测试 `test_model_routing.py`（5/5：已知模型、别名、未知模型 404、开关关闭时回退、
错误体形状）：

```bash
.venv/bin/python test_model_routing.py     # 修复前 3/5（开关不存在 + 静默接受）
```

线上实测：

```bash
# 未知模型
curl ... -d '{"model":"totally-unknown-model-xyz",...}'
# → 404 {"error":{"message":"Model 'totally-unknown-model-xyz' is not configured on this gateway",
#                 "type":"invalid_request_error","code":"model_not_found"}}
# 已知模型照旧 200
```

要退回旧行为：`config.yaml` 把 `strict_model_routing` 改成 `false` 后重启。

## 补丁七：把 genspark 移出本网关（2026-11-24）

起因：genspark2api（`:7056`）自己的 genspark 账号挂了 —— 直连 chat 返回
`502 {"message":"genspark http 401"}`，`/v1/models` 却还是 200（静态列表），
所以它一直被当成"活着"。toolify 里它还是 `is_default: true`，于是：

- 29 个 genspark 模型全废
- 未知模型名还往回兜，把别人的 404 伪装成 502

改动：

| 位置 | 改动 |
|---|---|
| `config.yaml` | 删掉整个 `- name: "genspark"` 块（含它的 `prompt_template` 覆盖）；文件头注释改写 |
| `config_loader.py` | `upstream_services` 允许**没有** `is_default`（以前强制至少一个）；`get_default_service()` 无默认时返回 `None` 而不是抛错 |
| `main.py` | 启动日志在无默认时打印 `(none — unmatched model names are rejected)`；`find_upstream()` 非严格分支遇到 `DEFAULT_SERVICE is None` 直接 404，不再 `None.get()` 崩 |
| `toolify.service` | 去掉 `After/Wants genspark2api.service`（不再依赖它启动），Description 改成通用描述 |

结果是 10 → 9 个上游、102 → 73 个模型映射、默认服务为空。

回归测试 `test_model_routing.py` 扩到 7/7，新增：

- `test_genspark_models_are_gone`：`claude-opus-4-7` / `gpt-5.4` / `gemini-2.5-flash` 必须 404
- `test_no_default_service_does_not_crash`：无默认上游 + 关掉严格模式时仍要 404 而不是崩

线上实测：

```
tabbit-default  → 200
spark-x-fast    → 200
gpt-5.4         → 404 model_not_found
claude-opus-4-7 → 404 model_not_found
启动日志：Configured 9 upstream services / 73 model mappings / Default service: (none …)
```

⚠️ 连带影响：`~/AIWork/litellm-hub/config.yaml` 有 **80 条**模型指向 `127.0.0.1:8010`
（key `sk-toolify-genspark`），全部是 genspark 模型名（含 `-search` 变体）。这些本来就是
502，现在是 404 —— 失败更快更清楚，但仍然不可用。要恢复得给 litellm 换上游或删条目。

## 补丁八：aelius 上游排队满不再伪装成空回答（2026-11-24）

`universal-web-api`（:8320）的 aelius 渠道，上游排队满时 SSE 里回
`{"pool_full": {"max_input_tokens": 0, "reason": "waitlist"}}`。旧行为：
解析后没有正文 → 当成成功 → 缓存进 `_PROTOCOL_CACHE`（TTL 300s）→
同一句话五分钟内反复拿到「200 + 空回答」。

改动在 `~/AIWork/universal-web-api/app/core/page_capture/aelius_protocol_direct.py`：

| 位置 | 改动 |
|---|---|
| `client.stream()` 之后 | 检测到 `pool_full` → 返回 `{"ok": False, "error": "aelius_pool_full"}`，**不写缓存** |
| `AeliusProtocolCapture.monitor()` | 该错误下给一句可读提示（`⚠️ aelius 上游排队已满（waitlist）…`），不再吐空流 |

单测（临时脚本，两例）：`pool_full` 判失败且不写缓存 / 正常结果仍写缓存 —— 2/2 通过。

## 补丁九：支持纯 JSON 工具调用协议（星火 spark）（2026-11-25）

现象：spark-x-fast / spark-x-auto 在「强势 XML 标记」模板下，输出写到

```
<Function_xxx_Start/>
<function_calls>
    <function_call>
        <tool>get_weather</tool>
```

就停住（`finish=stop`、24 tokens），永远写不完 `</args_json></function_call></function_calls>`。
直接打上游（9002）也一模一样 → 不是 toolify 的问题，是星火那边在「工具名元素结束」处收尾。
换 `<fn>` 标签同样截断，说明与具体标签名无关。

对照实验：让星火改用 JSON 协议，一次就完整：

```
{"tool_calls":[{"name":"get_weather","arguments":{"city":"武汉"}}]}
```

改动：

| 位置 | 改动 |
|---|---|
| `main.py` 新增 `_find_json_tool_calls()` | 解析 `{"tool_calls":[{"name":…,"arguments":…}]}`；支持 `arguments` 是字符串、对象套 `function`、文本里夹着解释 |
| `parse_function_calls_xml()` | 在触发信号判定之前先认 JSON 协议（星火不产生 trigger，否则直接被判"没有工具调用") |
| 新增 `_detect_json_toolcall_start()` + 流式检测器分支 | 流式时遇到 `{"tool_calls"` 开头就进 `tool_parsing` 缓冲，不再把这行 JSON 当正文流出去 |
| `_should_attempt_fc_retry()` | JSON 协议也纳入"值得重试"的判据 |
| `config.yaml` spark 段 | 换成 JSON 协议模板（整条回复一行 JSON + 触发标记前缀；含 json.loads 可解析、必填字段、多调用等硬规则） |

实测（经 toolify，每个模型 5 次带工具请求）：

```
spark-x-fast  工具 5/5   10.1–11.9s
spark-x-auto  工具 5/5    8.3–13.6s
```

修复前：`spark-x-fast` 0–1/5（几乎每次都是"上游没生成可解析的工具调用"）。

回归测试 `test_json_toolcalls.py`（6/6：解析 3 例 + 非工具 JSON 忽略 + 流式缓冲 + 普通文本照常流）。

顺带：chatgpt 的强势模板也补了「必须写完整块，不许在 `</tool>` 停」的措辞；它现在的失败是上游 SSL（代理出口问题），与模板无关。

## 补丁十：qwen4-max 混写 ANTML 方言导致「乱码」进正文（2026-11-25）

事故：DSH 会话 `session-84fea88c-e1ee-48b8-b90c-c225e34e7dd8` turn 6 step 63，
走 `bailian-mobile-toolify/qwen4-max`，界面出现一大坨「乱码」。会话记录实锤
（`stopReason: "stop"`、无 `tool_calls`，content 就是标记原文）：

```
<tool_call>
<function=bash>
<parameter=description>
Verify expanded state restores native layout after final fix
</parameter>
<parameter=command>
cd /tmp && ...
</parameter>
</function_call>
```

开标记是 Anthropic ANTML（`<function=NAME>`），收尾却写成 `</function_call>` ——
既没有 `</function>` 也没有 `</tool_call>`。toolify 日志对应三行：

```
🔧 Detector: Spark <tool_call> start detected in non-think block
🔄 Streaming FC parsing failed, attempting retry with error correction...
⚠️ Streaming FC retry also failed, falling back to text output
```

三个缺陷叠加：

| # | 位置 | 缺陷 |
|---|---|---|
| 1 | `_ANT_CALL_RE` | 只认 `</function>` + `</tool_call>` 完整收尾，混写形状整块不匹配 → 当正文 |
| 2 | `_classify_fc_failure()` | 无 trigger signal 直接返回 `no_fc`；调用方见到 `no_fc` 立刻 `return None`，即便 `_should_attempt_fc_retry()` 已放行，重试一次都不跑 |
| 3 | `_has_fc_leak()` / `_sanitize_fc_leak()` | 只认 trigger / `<function_call` / `<args_json` / DSML，不认 `<tool_call>` / `<function=` / `<parameter=` → 兜底 sanitize 空转，原文直接透传给客户端 |

改动（都在 `main.py`）：

| 位置 | 改动 |
|---|---|
| `_ANT_CALL_RE` | 闭合改成 `</function(?:_call)?>`，`</tool_call>` 变可选；`<function=` 后容忍空格 |
| `_classify_fc_failure()` | 无 trigger 但含 `<tool_call>` 或 DSML 开标记 → 返回 `syntax_error`（可重试），不再判 `no_fc` |
| `_diagnose_fc_parse_error()` | 无 trigger 的方言给出准确诊断（「用了非标准方言，请改写成标准 marker block」），不再误报「trigger 没找到」 |
| `_has_fc_leak()` | 增加 `<tool_call` / `<function=` / `<parameter=` 判定 |
| 新增 `_DIALECT_BLOCK_RE` + `_sanitize_fc_leak()` | 先把整个 `<tool_call>…</tool_call>` / `…</function_call>` / 未闭合到串尾的块剥掉，再走原有清理；`_FC_RESIDUAL_TAG_RE` 补 `function` 分支 |
| 流式 `_early_close` | ANTML 分支提前收尾同时接受 `</function>` 和 `</function_call>` |

设计取舍：`_classify_fc_failure` 放行方言后，星火类模型解析失败时确实会多跑 1–2 次
上游重试（每次 8–13s）。这是「宁可重试也别把标记原文给用户」的延续，与补丁二/四同一方向。

回归测试 `test_antml_hybrid_toolcall.py`（11/11，夹具 `testdata_qwen4_antml_hybrid.txt`
是会话记录里的线上原文）：

```bash
.venv/bin/python test_antml_hybrid_toolcall.py    # 修复前 3/11，content 就是标记原文
```

覆盖：方言识别 / 解析成 1 个 bash 调用 / schema 校验通过 / 两个参数不互相吞 /
`_classify` 不再判 `no_fc` / `_has_fc_leak` / 兜底 sanitize 不漏标记（含参数未闭合样本）/
普通正文不被改写 / 流式与非流式端到端都拿到 `tool_calls`。

线上实测（重启服务后，`127.0.0.1:8010` → `qwen4-max`，1 个 bash 工具）：

```
非流式：HTTP 200，finish_reason=tool_calls，content=''，args={"command":"ls -1",...}
流式  ：HTTP 200，finish_reason=tool_calls，content=''，同上
```

全量回归 52/52 通过（9 个测试文件）。

## 补丁十一：方言判定收口为单一事实来源（2026-11-25）

社区调研结论（vLLM `vllm/tool_parsers/` 现有 60+ 个 parser，一个方言一个文件 + registry；
xLAM parser 单文件内分发 5 种 JSON/标记格式）指向同一个教训：**方言判定只能有一个来源**。

补丁十那次事故的病根正在这里——同一个方言，四处分头判定：

| 消费者 | 各自判断 |
|---|---|
| `_should_attempt_fc_retry()` | trigger / `_has_spark_tool_call` / JSON / `<function_call` / DSML start·end |
| `_classify_fc_failure()` | `<function_call` / `_has_spark_tool_call` / `_has_dsml_start` |
| `_has_fc_leak()` | trigger / generic / DSML token / `<tool_call` / `<function=` / `<parameter=` / qwen mask |
| `_sanitize_fc_leak()` | 又一套正则（门控依赖 `_has_fc_leak`） |

新增一种方言时漏改任一处，就会出现「检测认了、清理没认」→ 标记原文漏给用户。

改动（都在 `main.py`）：

| 位置 | 改动 |
|---|---|
| 新增 12 个 `DIALECT_*` 常量 | `trigger` / `trigger-outside-think` / `generic-trigger` / `canonical` / `tool-call` / `spark` / `antml` / `dsml-token` / `dsml-container` / `json` / `function-param` / `qwen-mask` |
| 新增 `detect_dialect(text, trigger_signal) -> set[str]` | 只回答事实：文本里出现了哪些方言标记。新增方言 = 在这里加一个探针 |
| 新增 `_dialect_is_tool_call()` / `_dialect_is_leak()` | 把「哪些标记算工具调用」「哪些算泄漏」写成一处策略 |
| `_should_attempt_fc_retry()` | 改为 `TRIGGER_OUTSIDE_THINK or CANONICAL or _dialect_is_tool_call()` |
| `_classify_fc_failure()` | 无 trigger 分支改为读集合；`truncated` 判定（`<function_calls>` 开无闭）保留 |
| `_has_fc_leak()` | 一行：`_dialect_is_leak(detect_dialect(...))` |

行为等价性：65 项既有回归全绿。两处边角顺带放宽（都是更安全的方向）：
DSML 只有闭合标签（块完整）时由 `no_fc` 改为可重试；`<args_json>` 单独出现时由「不算泄漏」改为算泄漏。

回归测试 `test_dialect_detection.py`（13/13）：6 种方言的事实判定 + 3 条「消费者与集合一致」
契约断言（任何一处再漂移就红）+ hybrid 解析防改坏。

```bash
.venv/bin/python test_dialect_detection.py   # 13/13
```

全量回归 65/65 通过（10 个测试文件）。

线上实测（重启后，`127.0.0.1:8010` → `qwen4-max`）：

```
非流式：HTTP 200，1.88s，finish_reason=tool_calls，content=None
流式  ：HTTP 200，2.02s，finish_reason=tool_calls，content=''
```

以后加方言的固定动作：在 `detect_dialect()` 加探针 → 在 `_dialect_is_tool_call/_dialect_is_leak`
决定它算哪类 → 在 `parse_function_calls_xml()` 加转换器 → 在 `_sanitize_fc_leak()` 加剥离正则 →
把线上原文存成 `testdata_*.txt` 并补一条回归。

### 2026-11-25 晚：DSH 今晚会话全量复测

扫了 `~/.dsh/sessions` 今晚的 102 个会话（排除当前会话），只统计 assistant 正文、
并排除「在讨论这些标记」的中文回答，得到 **8 条真泄漏**：

| 时间 | 模型 | 形状 |
|---|---|---|
| 20:27 | qwen4-max | `<tool_call><function=mcp_call><parameter=...>` |
| 20:38 | qwen4-max | `<tool_call><function=bash>` … `</function_call>`（补丁十原样本） |
| 20:46 | qwen4-max | `<tool_call><function=skill>` … `</function_call>` |
| 20:48–21:14 | qwen3.8-max | 无 trigger 的 `<function_calls>` 块 + 中文正文（4 条） |
| 20:55 | qwen4-max | `<tool_call><function=skill>` … **`</function_calls>`** ← 新变体 |

离线重放原文（当前 `main.py`）：

```
修复前：7 条可解析，1 条解析失败（085ba3d9，容器闭合变体）
修复后：8 条全部可解析，0 残留
```

补丁十一之后发现的这条变体：ANTML 开标记 + **容器闭合** `</function_calls>`。改动：

| 位置 | 改动 |
|---|---|
| `_ANT_CALL_RE` | 闭合从 `</function(?:_call)?>` 扩到 `</function(?:_calls?)?>`，同时接受 `</function>` / `</function_call>` / `</function_calls>` |
| `_DIALECT_BLOCK_RE` | 兜底剥除用的闭合同步扩展 |

回归测试 `test_antml_hybrid_toolcall.py` 增至 13/13（新增容器闭合样本的解析 + 兜底两条）。
全量回归 68/68 通过（10 个测试文件）。

同日另一会话把 `detect_dialect` 扩到了 Kimi / `toolcall-json` / `bare-json` 三种方言；
`test_dialect_detection.py` 的契约集合已同步，防止两边判定漂移。

## 补丁十二：args_json 整包包装导致 schema 必败（2026-11-25）

事故：会话 `session-481d4857`（22:05）与 `session-085ba3d9`，qwen4-max 输出

```
<tool_call>
<function=validate_dsh_ui>
<parameter=args_json>
{"spec": {...}}
</parameter>
</function_call>
```

ANTML 转换器把它当成参数 `args_json`，而工具 schema 要的是 `spec`：

```
Tool call #1 'validate_dsh_ui': schema validation failed:
  missing required property 'spec'; unexpected property 'args_json'
```

重试 3 次（21:59:02 → 22:01:03）都撞同一形状；期间上游还夹了两次 500/502，
最终走兜底提示。用户看到的那句不是异常，是 `_FC_LEAK_NOTICE`。

改动（`main.py`）：

| 位置 | 改动 |
|---|---|
| 新增 `_unwrap_args_json_wrapper()` | 参数只有一个键且名为 `args_json`/`args`/`arguments` 时，值是对象（或可 `json.loads` 的字符串、含 CDATA 外壳）就展开成顶层参数 |
| `_convert_antml_to_function_calls()` | 参数收集后调用上述函数 |

只在「单键包装」时展开，多参数正常调用不受影响。

回归：`test_antml_hybrid_toolcall.py` 新增 1 条（线上原文夹具），14/14；全量 68/68。

同日另一半问题（qwen4-max 把答案/工具调用放进 DeepThink 段）在百炼网关侧修：
见 `~/AIWork/阿里云百炼分析/REPORT-20261125-cffi-pure-http.md` §7。

## 补丁十三：模型发明不存在的工具时，重试不能复读（2026-11-25）

事故：23:32–23:38 连续多轮，qwen4-max 输出 `<tool>create_bot</tool>`，而该轮
tools 列表 57 个里根本没有 create_bot。日志每轮：

```
Tool call #1: unknown tool 'create_bot'. Allowed tools: ['ask_user', 'bash', ...]
🔄 Early finalize FC parsing failed, attempting retry...
⚠️ Early finalize FC retry also failed, ending stream
Early finalize FC failed; falling back to text output
```

用户看到的就是那句兜底提示。

根因（重试在**强化**错误）：

| 位置 | 旧行为 |
|---|---|
| `retry_messages` | 把坏回答整段作为 `assistant` 消息塞回历史 |
| `get_fc_error_retry_prompt` | 又把 `original_response` 完整贴进提示 |

于是模型一轮里看到 `create_bot` 两次，几轮重试都在复读。

改动（`main.py`）：

| 位置 | 改动 |
|---|---|
| 新增 `_unknown_tool_name()` | 从 `validate_parsed_tools` 的 `unknown tool 'X'` 里取出坏工具名 |
| 新增 `_unknown_tool_correction()` | 点名坏工具 + 列出全部合法工具 + 明确禁止发明；有 `ask_user` 时建议询问 |
| 新增 `_build_fc_retry_messages()` | 未知工具场景**不把坏调用塞回历史**，只发一条纠正；其他格式错误仍保留原文 |
| 两处重试调用 | 统一走 `_build_fc_retry_messages()` |
| 新增 `_fc_fallback_models()` / `_retry_model_for_attempt()` | 第 2 次起在同上游内轮换模型（配置 `fc_retry_fallback_models`，只取该上游真实存在的模型） |
| `config.yaml` | `fc_error_retry_max_attempts: 3 → 4`；`fc_retry_fallback_models: ["qwen3.8-max", "qwen3.7-plus"]` |

回归 `test_unknown_tool_retry.py`（8/8）：坏工具解析、纠正文案、重试消息不复读、
普通格式错误仍保留原文、端到端 mock（第一次 create_bot → 第二次 bash 恢复）、
模型轮换、fallback 按上游过滤。

全量 76/76 通过（11 个测试文件）。

线上：重启后正常工具调用 2.7s 返回 `tool_calls`；构造「创建机器人」真实场景，
qwen4-max 直接用 `bash`，未再发明工具。

⚠️ 剩余：四轮 + 换模型都失败时，仍会走 `_FC_LEAK_NOTICE` 兜底。
要不要把兜底改成「动态生成 ask_user 调用」或「HTTP 502」，需要确认失败时的交互行为。

## 没入库的东西

- `config.yaml` —— 含本机凭据（上游 `api_key`、`client_authentication.allowed_keys`）。
  按 `config.example.yaml` 重建即可；本机那份额外加了一个上游：
  ```yaml
  - name: "spark"
    base_url: "http://127.0.0.1:9002/v1"
    api_key: "123"
    description: "iFlytek Spark X via local 9002 gateway (auto/fast/reason)"
    is_default: false
    models: ["spark-x-auto", "spark-x-fast", "spark-x-reason"]
  ```
  以及另一个上游（Hi-Dolphin 航运大模型，见 `~/AIWork/hidolphin-gateway/`，17 个模型，
  别名一律写 `别名:真实id` 形式，冒号后才是真正发给上游的 model）：
  ```yaml
  - name: "hidolphin"
    base_url: "http://127.0.0.1:8870/v1"
    api_key: "dummy"
    models: ["hidolphin-HI_DOLPHIN:HI_DOLPHIN", "… 共 17 条"]
  ```
  注意：该上游对**输入规模**有硬上限（≈ **19k 字符** —— 按 8870 把 messages 拼成的那一条 query 计，
  实测 19009 字符通过 / 20009 字符被拒），超限时它
  不报 HTTP 错误，而是正常 200 + 正文「🚫您的问题可能太长了，请您换个问法再试试吧！」，
  因此 agent 客户端的常规 system prompt + 工具 schema 很容易直接撞限
  （本机 OMP 实测每轮 ~50k 字符，必撞，详见 `~/AIWork/hidolphin-gateway/README.md` §4.4）。
- `*.bak-*`（main.py 的历史备份）、`toolify.log*`、`__pycache__/`。

## 补丁十四：FC 重试提示里的 f-string 未转义花括号，整组 502（2026-11-28）

线上事故：DSH 走 magpie 的 `group/bailian-toolify`，界面显示
「502 · 失败 - 已转给下一个」并逐个成员轮换，整组 10 个成员全 502。

日志实锤（`toolify.log` 12:41:08）：

```
🔧 Tool/schema validation failed in stream finalize: Tool call #1 'bash': schema validation failed:
   bash: missing required property 'description'; bash: missing required property 'command'
🔄 Early finalize FC parsing failed, attempting retry...
❌ Failed to connect to upstream service: Invalid format specifier '"TOOL_NAME","arguments":Ellipsis' for object of type 'str'
❌ Error type: ValueError
```

根因：`get_fc_error_retry_prompt()` 返回的**默认** f-string 里，第 3 条示例直接写了
`{"tool_calls":[{"name":"TOOL_NAME","arguments":{...}}]}`，花括号没双写。f-string 把
`{"name":"TOOL_NAME","arguments":{...}}` 当成带格式说明符的表达式，运行时必抛 `ValueError`。
它被外面 `except Exception` 吞成 `Failed to connect to upstream service` → 返回空流 →
magpie 判 502 空回复 → 切组内下一个成员 → 那成员走同一条重试路径同样崩 → 整组雪崩。

触发条件：模型吐出的工具调用**没通过 schema 校验**（少必填字段/工具名不存在）才会进这个函数。

改动位置：`main.py:263`，`get_fc_error_retry_prompt()` 默认模板第 3 条，JSON 示例全部双写花括号：

```python
line of {{"tool_calls":[{{"name":"TOOL_NAME","arguments":{{...}}}}]}} and nothing else
```

同时排查过其余三处含 JSON 的 f-string（约 `:1063` / `:3587` / `:5009`）：都已正确双写，
或是普通字符串拼接，无同类隐患。

验证（本机 2026-11-28 12:58 重启后）：

- 备份 `main.py.bak-before-fstring-escape-20261128-125629`。
- 隔离执行修复前后对照：修复前同一调用稳定复现
  `ValueError: Invalid format specifier '"TOOL_NAME","arguments":Ellipsis'`；修复后返回 1127 字符，
  含原始响应 + 错误详情，示例渲染成 `{"tool_calls":[{"name":"TOOL_NAME","arguments":{...}}]}`，无残留 `{{`。
- `systemctl --user restart toolify`（12:58:48，晚于 main.py mtime 12:56:31）。
- 端到端：`8010` 直连非流式/流式均 200；经 magpie `group/bailian-toolify` 非流式 200、带 tools 也正常
  返回 `tool_calls`（此前必 502）。重启后 toolify 日志无 `format specifier`/`Traceback`/`ERROR`。

## 补丁四：上游连接池调优（2026-11-25）

问题：`http_client = httpx.AsyncClient()` 走 httpx 默认池（max_connections=100 /
max_keepalive_connections=20 / keepalive_expiry=5s）。长流式请求（本机日志有跑到 600s 的）
会长时间占住连接，同时在跑的会话一多就排队；复用连接只有 20 条，超出部分反复新建握手。

改动位置：`main.py` 约 `:2988`，`http_client` 构造

- max_connections 100 → **1000**
- max_keepalive_connections 20 → **200**
- keepalive_expiry 5s → **30s**
- 默认 timeout 显式化：connect 10s / read 跟随 `server.timeout`（当前 600s）/ write 120s / pool 60s
  （调用处显式传 timeout 的仍以调用处为准）

验证（本机 2026-11-25）：

- `systemctl --user restart toolify` 后 `/v1/models`、流式与非流式 `/v1/chat/completions` 均正常。
- 实测网关到上游的并发连接峰值 **262 条**（`ss -tn | grep 18787`），超过旧上限 100，说明新池生效。
- 150 并发打本地上游（bilitrans `:18787`）时上游自己出现 58 个 500（上游扛不住，非网关问题）；
  30 并发 5s：499 个请求全 200、平均 296ms、无 PoolTimeout。

已知未改：`/v1/audio/transcriptions`（约 `:4285`）仍每次请求新建 `httpx.AsyncClient`，不复用连接。

## 配套

上限 9002 那层的实现、鉴权结论与端到端验证在另一个库：
`https://github.com/xshell1994/spark-9002-gateway`（README 的「工具调用 / Toolify 侧需要的补丁」两节是同源描述）。
