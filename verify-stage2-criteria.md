# 阶段 2（spark 多轮工具 100%）独立复核口径 — 验收

状态：已写好，未开跑（等小码新 sha + 重启完成）
版本：v1 2026-11-27 10:45 CST

## 0. 不采信汇总数字
探活的汇总表只当索引。所有数字由我从原始响应转储逐组重算，重算结果与汇总不一致时以原始转储为准并报冲突。

## 1. 版本绑定（每轮探测都必须做）
- 探测前记录：main.py sha256(64 位)、mtime、MainPID、ActiveEnterTimestamp、NRestarts
- 探测后再记一次 sha256 + mtime
- 判据 A：探测前后 sha 不一致 → 整轮作废，不写入结论
- 判据 B：MainPID 的启动时间必须晚于 main.py 的 mtime，否则说明进程还在跑旧代码 → 整轮作废
- 记录形式：每条结果带 `sha=...` 前缀，缺 sha 的结果一律不计

## 2. 单轮成功定义（同时满足）
1. HTTP 200
2. 含合法 tool_calls：每个 call 的 name 非空；arguments 能 json.loads 成对象（允许先过 `_unwrap_args_json_wrapper`）
3. 工具结果回填后，agent 循环继续并产出最终文本回答，非空
4. 该轮无未恢复的 502 / ReadError / EOF

## 3. 单轮失败定义（任一即该组失败）
- 最终状态码非 200（含 429 未退避成功、502 收口）
- tool_calls 缺失、name 为空、arguments 不是合法 JSON
- 流式读中断且未恢复
- 5 轮内 agent 未收敛出最终回答（死循环也算失败）

## 4. 误触发判据（正常文本）
- 一组无工具意图的正常文本请求，返回必须是纯文本
- 出现任何 tool_calls 即算误触发（该组失败）
- 日志出现 `fc_stall_retry` 相关行，即使最后恢复成功，也记为「误触发一次」

## 5. 通过门槛
- 20/20 组通过，每组 ≥5 轮全通，断一轮即整组失败
- 正常文本组 0 误触发
- 跨组不允许出现「重试后成功」来掩盖失败：恢复成功的轮次要单独计数并列出

## 6. 数据采集要求
- 每次请求的完整响应 body 落盘（一行一个 JSON），保留 status_code、耗时、轮次号
- 目录建议：`~/AIWork/toolify/verify/stage2-<sha12>-<ts>/`
- 探活只提交路径；我按路径复核，不接受只有汇总数字的结论

## 7. 出结论的格式（我的产出）
- 一句话：通过 / 不通过
- 四个数字：组通过数 / 总轮次通过数 / 误触发次数 / 重试后成功次数
- 证据：sha、pid 启动时间、日志片段、转储目录
- 遗留风险：哪些行为没被这 20 组覆盖

## 附则 A：bailian 阶段资源面（2026-11-27 12:20 追加，额度要求）

原「50/50 + 并行 tool_calls 合法 + 无空响应」之外，增加三条，三条全过才判通过：

1. **fd 增量 < 10**：同一套 50 次（3 万 token 级上下文、4 路并发），跑前跑后 fd 差值必须 < 10；差值 ≥10 即不通过。
2. **CLOSE-WAIT 不堆积**：跑后 CLOSE-WAIT 数量 ≤ 跑前 + 5；跑后 30 秒空闲再量一次，不得继续增长。
3. **identity_pool 不回退**：文件数不低于跑前，online 数 ≥ 跑前；重启后 `Too many open files` 为 0。

数据要求：
- 每条请求带 ts / ts_end、状态码、finish_reason、tool_calls 条数与工具名、args 合法性、prompt_tokens
- 明细里必须写清 `main.py` sha 与 `gateway_v4.py` sha；任一在跑前跑后变化 → 整轮作废
- 跑前跑后各采一次：目标进程 MainPID、启动时间、fd 总数、socket 各状态计数、池文件数

判失败的情形（任一）：
- 非 200、error body、空响应（finish=tool_calls 但无 tool_calls）、正文为空且无 tool_calls
- 单请求 tool_calls < 2
- fd 增量 ≥10 或 CLOSE-WAIT 堆积
- 版本 sha 中途变化
