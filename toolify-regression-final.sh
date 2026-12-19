#!/usr/bin/env bash
# toolify 回归：代码侧 + 配置侧，全程隔离（复制代码、假上游、独立端口），不碰 :8010。
#   bash toolify-regression-final.sh all|code|config|smoke|fc
set -u
SRC="$(cd "$(dirname "$0")" && pwd)"
PY="${TOOLIFY_PYTHON:-$SRC/.venv/bin/python}"
[ -x "$PY" ] || PY=python3
report=()
fail() { report+=("FAIL: $*"); }

mk() {  # mk <dir> : 复制代码
  mkdir -p "$1"
  for f in "$SRC"/*.py; do cp "$f" "$1"/; done
}

wait_up() {  # wait_up <port> <key>
  for i in $(seq 1 1200); do
    curl -sf -m 1 -o /dev/null "http://127.0.0.1:$1/v1/models" -H "Authorization: Bearer $2" && return 0
    sleep 0.05
  done
  return 1
}

code_side() {
  local ROOT=/tmp/toolify-code-$$-$RANDOM
  local PORT=$((18400 + RANDOM % 300)) UP=$((18800 + RANDOM % 300))
  mk "$ROOT"
  python3 /tmp/fake_bad_upstream.py "$UP" drop > "$ROOT/fake.log" 2>&1 & local FS=$!
  sleep 0.4
  cat > "$ROOT/config.yaml" <<YAML
server: {host: 127.0.0.1, port: $PORT, timeout: 5, upstream_retry_attempts: 3, upstream_retry_base_delay: 0.2, empty_response_retry: 0}
upstream_services:
- {name: fake, base_url: "http://127.0.0.1:$UP/v1", api_key: test, description: fake, is_default: false, models: [bad-model]}
client_authentication: {allowed_keys: [sk-test]}
features: {log_level: INFO, strict_model_routing: true, key_passthrough: false, model_passthrough: false, enable_function_calling: false, enable_fc_error_retry: false}
YAML
  ( cd "$ROOT" && "$PY" main.py > "$ROOT/app.log" 2>&1 & echo $! > "$ROOT/pid" )
  local PID=$(cat "$ROOT/pid")
  wait_up "$PORT" sk-test || { fail "代码侧实例未起来"; kill "$PID" "$FS" 2>/dev/null; return; }
  local code=$(curl -s -m 60 -o "$ROOT/resp.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Authorization: Bearer sk-test' -H 'Content-Type: application/json' \
    -d '{"model":"bad-model","messages":[{"role":"user","content":"hi"}]}')
  local retries=$(grep -c "Upstream POST failed with" "$ROOT/app.log" || true)
  local shaped=$(grep -c 'upstream_unavailable' "$ROOT/resp.json" || true)
  echo "CODE_HTTP=$code RETRY_LOG=$retries SHAPED_502=$shaped"
  [ "$code" = 502 ] || fail "代码侧期望 502，实际 $code"
  [ "$retries" -ge 1 ] || fail "ReadError 未触发重试"
  [ "$shaped" -ge 1 ] || fail "502 不是 OpenAI 形状 upstream_unavailable"
  kill "$PID" "$FS" 2>/dev/null
}

config_side() {
  local ROOT=/tmp/toolify-cfg-$$-$RANDOM
  local PORT=$((18700 + RANDOM % 300))
  mk "$ROOT"
  cp "$SRC/config.yaml" "$ROOT/config.yaml"
  sed -i "s/^  port: *8010/  port: $PORT/" "$ROOT/config.yaml"
  ( cd "$ROOT" && "$PY" main.py > "$ROOT/app.log" 2>&1 & echo $! > "$ROOT/pid" )
  local PID=$(cat "$ROOT/pid")
  wait_up "$PORT" sk-toolify-guest || { fail "配置侧实例未起来"; kill "$PID" 2>/dev/null; return; }
  curl -s -m 20 -H 'Authorization: Bearer sk-toolify-guest' "http://127.0.0.1:$PORT/v1/models" -o "$ROOT/models.json"
  python3 - "$ROOT/models.json" <<'PY'
import json, re, sys
ids = [m.get("id") for m in (json.load(open(sys.argv[1])).get("data") or [])]
bad = sorted(i for i in ids if re.search(r"yuanbao|aelius|notrack|ecogpt", str(i)))
print("MODELS_TOTAL", len(ids), "| TO_DISAPPEAR_PRESENT", len(bad), bad if bad else "")
print("HIDOLPHIN", len([i for i in ids if "hidolphin" in str(i)]))
PY
  kill "$PID" 2>/dev/null
}

smoke_side() {  # 6 上游各抽一次
  local ROOT=/tmp/toolify-smoke-$$-$RANDOM
  local PORT=$((19300 + RANDOM % 300))
  mk "$ROOT"; cp "$SRC/config.yaml" "$ROOT/config.yaml"
  sed -i "s/^  port: *8010/  port: $PORT/" "$ROOT/config.yaml"
  ( cd "$ROOT" && "$PY" main.py > "$ROOT/app.log" 2>&1 & echo $! > "$ROOT/pid" )
  local PID=$(cat "$ROOT/pid")
  wait_up "$PORT" sk-toolify-guest || { fail "抽检实例未起来"; kill "$PID" 2>/dev/null; return; }
  python3 /tmp/toolify_smoke.py "$PORT"
  kill "$PID" 2>/dev/null
}

fc_side() {  # 已输出保护 + 对照组
  local ROOT=/tmp/toolify-fc-$$-$RANDOM
  local PORT=$((19600 + RANDOM % 200)) UP=$((20800 + RANDOM % 80))
  mk "$ROOT"
  python3 /tmp/fake_fc2.py "$UP" > "$ROOT/fake.log" 2>&1 & local FS=$!
  sleep 0.4
  cat > "$ROOT/config.yaml" <<YAML
server: {host: 127.0.0.1, port: $PORT, timeout: 10, upstream_retry_attempts: 3, upstream_retry_base_delay: 0.1, empty_response_retry: 0}
upstream_services:
- {name: fake, base_url: "http://127.0.0.1:$UP/v1", api_key: test, description: fake, is_default: false, models: [fake-model]}
client_authentication: {allowed_keys: [sk-test]}
features: {log_level: INFO, strict_model_routing: true, key_passthrough: false, model_passthrough: false, enable_function_calling: true, enable_fc_error_retry: false}
YAML
  ( cd "$ROOT" && "$PY" main.py > "$ROOT/app.log" 2>&1 & echo $! > "$ROOT/pid" )
  local PID=$(cat "$ROOT/pid")
  wait_up "$PORT" sk-test || { fail "FC 实例未起来"; kill "$PID" "$FS" 2>/dev/null; return; }
  curl -s -m 60 -N -o "$ROOT/stream.txt" -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Authorization: Bearer sk-test' -H 'Content-Type: application/json' \
    -d '{"model":"fake-model","stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"ping","description":"p","parameters":{"type":"object","properties":{}}}}]}' > /dev/null
  local hits=$(grep -c HIT "$ROOT/fake.log" || true)
  local thinking=$(grep -o 'thinking' "$ROOT/stream.txt" | wc -l)
  echo "FC_HITS=$hits THINKING_REPEATS=$thinking（期望 1 / 1）"
  [ "$hits" = 1 ] || fail "已输出后仍重试（期望 1 次，实际 $hits）"
  [ "$thinking" = 1 ] || fail "已输出内容被重放（thinking 次数 $thinking）"
  kill "$PID" "$FS" 2>/dev/null
}

case "${1:-all}" in
  code) code_side ;;
  config) config_side ;;
  smoke) smoke_side ;;
  fc) fc_side ;;
  all) code_side; config_side; smoke_side; fc_side ;;
esac

for l in "${report[@]:-}"; do [ -n "$l" ] && echo "$l"; done
if [ ${#report[@]} -eq 0 ]; then echo "PASS"; else echo "FAILED ${#report[@]}"; fi
