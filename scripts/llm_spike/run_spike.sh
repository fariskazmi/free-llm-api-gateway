#!/usr/bin/env bash
# LLM Gateway admission spike orchestrator — Gates G1 + G2 and the fail-closed
# drill (report §8.1, P1.12 exit gate).
#
# Three modes, one harness (topology in docker-compose.llm-spike.yml):
#
#   (default) G1 — fake rate-limited provider. Brings up 3 replicas against the
#     distributed admission controller, SIGKILLs replica-2 mid-soak, asserts:
#       G1a provider 429s == 0            G1e gen_allowed == admit_allowed
#       G1b max sliding RPM <= 8          G1f fail-closed never engaged
#       G1c leaked lease permits == 0     G1g admit_denied_other == 0
#       G1d kill does not disturb survivors
#
#   REAL_GROQ=1  G2 — the SAME flow against the LIVE Groq endpoint
#     (https://api.groq.com/openai/v1), real GROQ_API_KEY, groq=25/900 @ safety
#     1.0, model llama-3.1-8b-instant, 0.5 rps/replica, max_output_tokens=16,
#     SIGKILL replica-2 mid-soak. Skips the fake /stats checks (G1a/G1b) and
#     instead asserts ZERO provider 429s from replica logs; keeps G1c/d/e/f/g.
#     The key is read from the repo .env and injected via compose substitution;
#     it is NEVER echoed, logged, or written to any file.
#
#   DRILL=failclosed  — fake-provider topology; `docker stop` redis-spike
#     mid-soak to force every replica onto LocalFallbackController, then
#     `docker start` it. Asserts: fail-closed markers PRESENT, zero crashes /
#     tracebacks, zero provider 429s, and recovery (markers stop, distributed
#     grants resume) WITHOUT any replica restart.
#
# G1e-g were added in harness-hardening round 1 (gate-integrity findings against
# the original G1a-d run); they guard the same class of false-pass on an
# unattended rerun (G2). Harness-integrity aborts — immediate GATE FAIL, exit 1,
# distinct from and checked before the gate assertions: any redis-cli failure
# while collecting lease telemetry, the redis-spike container not running just
# before the drain check, a failed `docker kill` on replica-2, or replica-2
# still running >10s after the kill signal.
#
# Testability hook: SPIKE_KILL_TARGET_OVERRIDE=<container-id-or-name> forces the
# mid-soak kill step to target <id> instead of the real replica-2 container.
#
# Usage:
#   bash scripts/llm_spike/run_spike.sh                 # G1, full 300s
#   QUICK=1 bash scripts/llm_spike/run_spike.sh         # G1, fast 90s shakeout
#   REAL_GROQ=1 bash scripts/llm_spike/run_spike.sh     # G2, live Groq, 300s
#   DRILL=failclosed bash scripts/llm_spike/run_spike.sh # fail-closed drill
#
# Must run from the repo root (where docker-compose.llm-spike.yml lives).

set -uo pipefail

# Anchor to the repo root (compose overlay lives there) regardless of CWD.
# GW's flat layout has no backend/ nesting: scripts/llm_spike/run_spike.sh is
# two levels below the repo root (mgp's was three, under backend/).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PROJECT="llm-spike"
COMPOSE_FILE="docker-compose.llm-spike.yml"
LEASE_KEY_PATTERN='ai:adm:lease:groq*'
RPM_KEY="ai:adm:rpm:groq"

# ---------------------------------------------------------------------------- #
# Mode selection + per-mode soak/rate/env
# ---------------------------------------------------------------------------- #
MODE="g1"
[ "${REAL_GROQ:-0}" = "1" ] && MODE="g2"
[ "${DRILL:-}" = "failclosed" ] && MODE="drill"

if [ "$MODE" = "g2" ]; then
  SOAK_SECONDS="${SOAK_SECONDS:-300}"
  export RATE_RPS="${RATE_RPS:-0.5}"
elif [ "$MODE" = "drill" ]; then
  # Long enough that, after the mid-soak stop, the 60s fail-closed reprobe fires
  # and distributed grants resume well before the replicas finish their soak.
  SOAK_SECONDS="${SOAK_SECONDS:-160}"
  export RATE_RPS="${RATE_RPS:-1}"
  # Realistic free-tier ceiling. The per-replica fallback clamp is 6/min, so a
  # 3-replica fleet peaks near 18/min while Redis is down; a real free tier
  # (e.g. Groq's 14400/day burst bucket) absorbs that easily. 30/min models it,
  # so a 429 in this drill is a genuine fail-closed regression, not a topology
  # artifact of the deliberately-strict 10/min G1 provider.
  export FAKE_RPM="${FAKE_RPM:-30}"
  export FAKE_RPD="${FAKE_RPD:-1000}"
elif [ "${QUICK:-0}" = "1" ]; then
  SOAK_SECONDS="${SOAK_SECONDS:-90}"
  export RATE_RPS="${RATE_RPS:-1}"
else
  SOAK_SECONDS="${SOAK_SECONDS:-300}"
  export RATE_RPS="${RATE_RPS:-1}"
fi
export SOAK_SECONDS
export FAKE_LATENCY_MS="${FAKE_LATENCY_MS:-2000}"

KILL_AT=$(( SOAK_SECONDS * 40 / 100 ))
# Fail-closed drill timing: stop redis at ~25% of soak, hold it down long enough
# that every replica's next admit trips the fail-closed flip.
DRILL_STOP_AT=$(( SOAK_SECONDS * 25 / 100 ))
DRILL_DOWN_WINDOW="${DRILL_DOWN_WINDOW:-25}"

LOG_DIR="scripts/llm_spike"
LOG_FILE="${LOG_DIR}/last_run.log"

# --- G2: inject the real key WITHOUT ever echoing it -------------------------
if [ "$MODE" = "g2" ]; then
  if [ ! -f .env ]; then
    echo "FATAL: repo .env not found; REAL_GROQ mode needs GROQ_API_KEY"; exit 2
  fi
  # GROQ_API_KEY in .env is a comma-separated multi-credential list; use the
  # FIRST credential so the spike keeps a single admission lane (ai:adm:*:groq),
  # matching the gate's lane semantics. Read straight into the export; no echo.
  _raw_line="$(grep -E '^GROQ_API_KEY=' .env | head -1)"
  # First credential only; strip any wrapping quotes and all whitespace (incl. a
  # Windows CR). A gsk_ key has no internal whitespace, so this is lossless.
  SPIKE_GROQ_API_KEY="$(printf '%s' "${_raw_line#GROQ_API_KEY=}" | cut -d, -f1 | tr -d "\"' \t\r\n")"
  unset _raw_line
  if [ -z "$SPIKE_GROQ_API_KEY" ] || [ "${SPIKE_GROQ_API_KEY#gsk_}" = "$SPIKE_GROQ_API_KEY" ]; then
    echo "FATAL: no valid gsk_ GROQ_API_KEY found in .env for REAL_GROQ mode"; exit 2
  fi
  export SPIKE_GROQ_API_KEY
  export SPIKE_GROQ_BASE_URL="https://api.groq.com/openai/v1"
  export SPIKE_MODEL_ID="${SPIKE_MODEL_ID:-llama-3.1-8b-instant}"
  export SPIKE_MAX_OUTPUT_TOKENS="${SPIKE_MAX_OUTPUT_TOKENS:-16}"
  export SPIKE_RATE_LIMITS="${SPIKE_RATE_LIMITS:-groq=25/900}"
  export SPIKE_SAFETY="${SPIKE_SAFETY:-1.0}"
fi

compose() { docker compose -p "$PROJECT" -f "$COMPOSE_FILE" "$@"; }

say() { echo -e "$@"; }
hr() { echo "------------------------------------------------------------"; }

cleanup() {
  say "\n[cleanup] docker compose down -v"
  compose down -v --remove-orphans >/dev/null 2>&1 || true
  [ -n "${REDIS_CLI_ERR_FILE:-}" ] && rm -f "$REDIS_CLI_ERR_FILE"
  [ -n "${KILL_ERR_FILE:-}" ] && rm -f "$KILL_ERR_FILE"
  [ -n "${REDIS_UNAVAILABLE_FILE:-}" ] && rm -f "$REDIS_UNAVAILABLE_FILE"
}
trap cleanup EXIT

case "$MODE" in
  g1)    say "=== LLM admission spike (Gate G1) — SOAK=${SOAK_SECONDS}s kill@${KILL_AT}s rate=${RATE_RPS}rps latency=${FAKE_LATENCY_MS}ms ===" ;;
  g2)    say "=== LLM admission spike (Gate G2, LIVE Groq) — model=${SPIKE_MODEL_ID} limits=${SPIKE_RATE_LIMITS}@safety${SPIKE_SAFETY} SOAK=${SOAK_SECONDS}s kill@${KILL_AT}s rate=${RATE_RPS}rps max_out=${SPIKE_MAX_OUTPUT_TOKENS} (key: hidden) ===" ;;
  drill) say "=== LLM admission fail-closed drill — SOAK=${SOAK_SECONDS}s redis stop@${DRILL_STOP_AT}s for ${DRILL_DOWN_WINDOW}s rate=${RATE_RPS}rps ===" ;;
esac

say "[1/6] Fresh build + up (isolated project '${PROJECT}')"
compose down -v --remove-orphans >/dev/null 2>&1 || true
if ! compose up --build -d; then
  say "FATAL: compose up failed"; exit 2
fi

REDIS_CID="$(compose ps -q redis-spike)"
FAKE_CID="$(compose ps -q fake-provider)"
REPLICA2_CID="$(compose ps -q replica-2)"
if [ -z "$REDIS_CID" ] || [ -z "$FAKE_CID" ] || [ -z "$REPLICA2_CID" ]; then
  say "FATAL: could not resolve container ids (redis=$REDIS_CID fake=$FAKE_CID r2=$REPLICA2_CID)"
  compose ps; exit 2
fi

REDIS_CLI_ERR_FILE="$(mktemp)"
KILL_ERR_FILE="$(mktemp)"
# Sticky cross-subshell failure latch (see G1 rationale): redis_cli() runs inside
# command/process substitutions whose subshells discard plain variables, so a
# file is the only reliable sticky flag.
REDIS_UNAVAILABLE_FILE="$(mktemp)"

redis_cli() {
  local out rc
  out="$(docker exec "$REDIS_CID" redis-cli "$@" 2>"$REDIS_CLI_ERR_FILE")"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    printf 'redis-cli %s: exit=%s %s\n' "$*" "$rc" "$(tr '\n' ' ' < "$REDIS_CLI_ERR_FILE" | cut -c1-200)" >> "$REDIS_UNAVAILABLE_FILE"
    return "$rc"
  fi
  printf '%s' "$out"
  return 0
}

die_redis_unavailable() {
  [ -s "$REDIS_UNAVAILABLE_FILE" ] || return 0
  say "  REDIS ERROR: $(tail -1 "$REDIS_UNAVAILABLE_FILE")"
  say "GATE ${GATE_LABEL:-G1}: \033[31mFAIL\033[0m  (redis telemetry unavailable)"
  exit 1
}

fake_stats() {
  docker exec "$FAKE_CID" python -c \
"import urllib.request,json;d=json.load(urllib.request.urlopen('http://127.0.0.1:9900/stats'));print(d['total'],d['429s'],d['max_rpm_observed'])" \
    2>/dev/null
}

lease_zcard_raw() {
  local total=0 k c
  while IFS= read -r k; do
    [ -z "$k" ] && continue
    c="$(redis_cli ZCARD "$k" | tr -d '[:space:]')"
    total=$(( total + ${c:-0} ))
  done < <(redis_cli --scan --pattern "$LEASE_KEY_PATTERN")
  echo "$total"
}

lease_reap_and_count() {
  local now_ms total=0 k c
  now_ms="$(date +%s%3N)"
  while IFS= read -r k; do
    [ -z "$k" ] && continue
    redis_cli ZREMRANGEBYSCORE "$k" -inf "$now_ms" >/dev/null
    c="$(redis_cli ZCARD "$k" | tr -d '[:space:]')"
    total=$(( total + ${c:-0} ))
  done < <(redis_cli --scan --pattern "$LEASE_KEY_PATTERN")
  echo "$total"
}

get_field() { echo "$1" | grep -oE "$2=[0-9.]+" | head -1 | cut -d= -f2; }

say "[2/6] Wait for fake-provider readiness"
ready=0
for _ in $(seq 1 40); do
  if fake_stats >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [ "$ready" != "1" ]; then
  say "FATAL: fake-provider never became ready"; compose ps; exit 2
fi
say "  fake-provider ready; replicas soaking"

# =========================================================================== #
# Fail-closed drill (its own chaos + assertions), then exit.
# =========================================================================== #
if [ "$MODE" = "drill" ]; then
  GATE_LABEL="DRILL(failclosed)"
  say "[3/5] Soak to ~T+${DRILL_STOP_AT}s (distributed admission live), then docker stop redis-spike"
  sleep "$DRILL_STOP_AT"
  PRE_STOP_STATS="$(fake_stats)"; PRE_STOP_TOTAL="$(echo "$PRE_STOP_STATS" | awk '{print $1}')"
  say "  pre-stop provider total=${PRE_STOP_TOTAL:-NA}; stopping redis-spike (fail-closed inducement)"
  if ! docker stop "$REDIS_CID" >/dev/null 2>&1; then
    say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (docker stop redis-spike failed)"; exit 1
  fi
  say "  redis-spike stopped; holding down ${DRILL_DOWN_WINDOW}s so every replica trips fail-closed"
  sleep "$DRILL_DOWN_WINDOW"

  say "[4/5] docker start redis-spike (recovery) at ~T+$(( DRILL_STOP_AT + DRILL_DOWN_WINDOW ))s"
  if ! docker start "$REDIS_CID" >/dev/null 2>&1; then
    say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (docker start redis-spike failed)"; exit 1
  fi
  # Re-resolve CID (a restarted container keeps its id) and confirm reachable.
  for _ in $(seq 1 20); do
    if docker exec "$REDIS_CID" redis-cli ping >/dev/null 2>&1; then break; fi
    sleep 1
  done
  DOWN_STATS="$(fake_stats)"; DOWN_TOTAL="$(echo "$DOWN_STATS" | awk '{print $1}')"
  say "  redis-spike back; provider total so far=${DOWN_TOTAL:-NA}; observing recovery for remainder of soak (60s reprobe)"
  REMAIN=$(( SOAK_SECONDS - DRILL_STOP_AT - DRILL_DOWN_WINDOW ))
  [ "$REMAIN" -lt 0 ] && REMAIN=0
  sleep "$REMAIN"
  say "  soak window elapsed; grace for SUMMARY flush"
  sleep 12

  say "[5/5] Collect logs + replica summaries"
  compose logs --no-color --timestamps > "$LOG_FILE" 2>&1 || compose logs --no-color > "$LOG_FILE" 2>&1
  FC_MARKERS="$(grep -c 'admission_redis_down_fail_closed' "$LOG_FILE" 2>/dev/null || true)"; FC_MARKERS="${FC_MARKERS:-0}"
  RECOVER_MARKERS="$(grep -c 'admission_redis_recovered' "$LOG_FILE" 2>/dev/null || true)"; RECOVER_MARKERS="${RECOVER_MARKERS:-0}"
  TRACEBACKS="$(grep -c 'Traceback (most recent call last)' "$LOG_FILE" 2>/dev/null || true)"; TRACEBACKS="${TRACEBACKS:-0}"
  S1="$(grep -E '\[replica-1\] SUMMARY' "$LOG_FILE" | tail -1)"
  S2="$(grep -E '\[replica-2\] SUMMARY' "$LOG_FILE" | tail -1)"
  S3="$(grep -E '\[replica-3\] SUMMARY' "$LOG_FILE" | tail -1)"
  N_SUMMARIES=0
  for s in "$S1" "$S2" "$S3"; do [ -n "$s" ] && N_SUMMARIES=$(( N_SUMMARIES + 1 )); done
  STATS="$(fake_stats)"; TOTAL="$(echo "$STATS" | awk '{print $1}')"; R429="$(echo "$STATS" | awk '{print $2}')"
  TOTAL="${TOTAL:-NA}"; R429="${R429:-NA}"
  # No replica restarts: restart:"no" keeps RestartCount 0; a completed SUMMARY
  # for all three proves they survived the whole soak (never died/relaunched).
  RESTARTS=0
  for name in replica-1 replica-2 replica-3; do
    cid="$(compose ps -q "$name" 2>/dev/null)"
    [ -z "$cid" ] && continue
    rc="$(docker inspect -f '{{.RestartCount}}' "$cid" 2>/dev/null || echo 0)"
    RESTARTS=$(( RESTARTS + ${rc:-0} ))
  done

  # Post-recovery distributed-grant evidence: an allowed GEN logged AFTER a
  # recovery marker on the same replica proves distributed admission resumed.
  POST_RECOVERY_GENS="$(awk '/admission_redis_recovered/{seen=1} seen && /GEN #[0-9]+ outcome=allowed/{n++} END{print n+0}' "$LOG_FILE" 2>/dev/null || echo 0)"

  hr
  say "DRILL RESULTS"
  say "  fail-closed markers=${FC_MARKERS}  recovery markers=${RECOVER_MARKERS}  tracebacks=${TRACEBACKS}"
  say "  provider: total=${TOTAL}  429s=${R429}   replica restarts=${RESTARTS}  summaries=${N_SUMMARIES}/3"
  say "  post-recovery allowed GENs (distributed grants resumed)=${POST_RECOVERY_GENS}"
  say "  replica-1 ${S1:-<no summary>}"
  say "  replica-2 ${S2:-<no summary>}"
  say "  replica-3 ${S3:-<no summary>}"
  hr

  PASS=1
  fail() { PASS=0; say "  FAIL  $*"; }
  ok()   { say "  PASS  $*"; }

  if [ "${FC_MARKERS:-0}" -gt 0 ]; then ok "D1 fail-closed engaged (${FC_MARKERS} admission_redis_down_fail_closed marker(s))"; else fail "D1 no fail-closed markers — Redis stop did not trip the clamp"; fi

  r_err_total=0
  for s in "$S1" "$S2" "$S3"; do e="$(get_field "$s" gen_error)"; r_err_total=$(( r_err_total + ${e:-0} )); done
  if [ "$N_SUMMARIES" -eq 3 ] && [ "${TRACEBACKS:-0}" -eq 0 ] && [ "$r_err_total" -eq 0 ]; then
    ok "D2 zero crashes/unhandled (3/3 replicas finished soak, gen_error=0, tracebacks=0)"
  else
    fail "D2 crash/unhandled: summaries=${N_SUMMARIES}/3 tracebacks=${TRACEBACKS} gen_error_total=${r_err_total}"
  fi

  if [ "$R429" = "0" ]; then ok "D3 provider 429s == 0 through the outage"; else fail "D3 provider 429s == ${R429} (expected 0)"; fi

  if [ "${RECOVER_MARKERS:-0}" -gt 0 ] && [ "${RESTARTS:-0}" -eq 0 ] && [ "${POST_RECOVERY_GENS:-0}" -gt 0 ]; then
    ok "D4 recovered WITHOUT restart (${RECOVER_MARKERS} recovery marker(s), 0 restarts, ${POST_RECOVERY_GENS} distributed grants post-recovery)"
  else
    fail "D4 recovery: recovery_markers=${RECOVER_MARKERS} restarts=${RESTARTS} post_recovery_grants=${POST_RECOVERY_GENS}"
  fi

  hr
  if [ "$PASS" = "1" ]; then
    say "GATE ${GATE_LABEL}: \033[32mPASS\033[0m  (fail_closed=${FC_MARKERS}, recovered=${RECOVER_MARKERS}, 429s=${R429}, restarts=${RESTARTS})"
    EXIT=0
  else
    say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (fail_closed=${FC_MARKERS}, recovered=${RECOVER_MARKERS}, 429s=${R429}, restarts=${RESTARTS})"
    EXIT=1
  fi
  say "Full container logs saved to ${LOG_FILE}"
  exit "$EXIT"
fi

# =========================================================================== #
# G1 / G2 — SIGKILL replica-2 mid-soak, then gate.
# =========================================================================== #
GATE_LABEL="$( [ "$MODE" = "g2" ] && echo G2 || echo G1 )"

say "[3/6] Soak to ~T+${KILL_AT}s, then SIGKILL replica-2 mid-flight"
sleep "$KILL_AT"
PRE_KILL_LEASE=0
kill_window_end=$(( $(date +%s) + 15 ))
while [ "$(date +%s)" -lt "$kill_window_end" ]; do
  PRE_KILL_LEASE="$(lease_zcard_raw)"
  die_redis_unavailable
  [ "${PRE_KILL_LEASE:-0}" -ge 1 ] && break
  sleep 1
done
say "  raw lease ZCARD at kill = ${PRE_KILL_LEASE} (>=1 means a permit is held mid-flight)"
KILL_TARGET_CID="${SPIKE_KILL_TARGET_OVERRIDE:-$REPLICA2_CID}"
if ! docker kill --signal=KILL "$KILL_TARGET_CID" >"$KILL_ERR_FILE" 2>&1; then
  say "  KILL ERROR: $(tr '\n' ' ' < "$KILL_ERR_FILE" | cut -c1-200)"
  say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (docker kill replica-2 failed; target=${KILL_TARGET_CID})"
  exit 1
fi
say "  SIGKILL sent to replica-2 (${KILL_TARGET_CID:0:12})"

kill_confirm_deadline=$(( $(date +%s) + 10 ))
REPLICA2_DEAD=0
while [ "$(date +%s)" -lt "$kill_confirm_deadline" ]; do
  running="$(docker inspect -f '{{.State.Running}}' "$KILL_TARGET_CID" 2>/dev/null || echo unknown)"
  if [ "$running" != "true" ]; then
    REPLICA2_DEAD=1
    break
  fi
  sleep 0.5
done
if [ "$REPLICA2_DEAD" != "1" ]; then
  say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (replica-2 still running >10s after SIGKILL; target=${KILL_TARGET_CID})"
  exit 1
fi

say "[4/6] Post-kill lease timeline (raw ZCARD every 2s until soak end)"
POST_KILL_PEAK=0
remaining=$(( SOAK_SECONDS - KILL_AT ))
elapsed=0
while [ "$elapsed" -lt "$remaining" ]; do
  z="$(lease_zcard_raw)"
  die_redis_unavailable
  [ "${z:-0}" -gt "$POST_KILL_PEAK" ] && POST_KILL_PEAK="$z"
  printf '  T+%ss raw_lease_zcard=%s\n' "$(( KILL_AT + elapsed ))" "$z"
  sleep 2
  elapsed=$(( elapsed + 2 ))
done

say "[5/6] Soak ended — drain check (reap+count -> 0 within 60s)"
REDIS_RUNNING="$(docker inspect -f '{{.State.Running}}' "$REDIS_CID" 2>/dev/null || echo unknown)"
if [ "$REDIS_RUNNING" != "true" ]; then
  say "  REDIS ERROR: redis-spike container not running (state=${REDIS_RUNNING}) immediately before drain check"
  say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (redis telemetry unavailable)"
  exit 1
fi
LEASE_FINAL=-1
drain_deadline=$(( $(date +%s) + 60 ))
drain_start=$(date +%s)
drain_peak=0
while :; do
  zc="$(lease_reap_and_count)"
  die_redis_unavailable
  [ "${zc:-0}" -gt "$drain_peak" ] && drain_peak="$zc"
  if [ "${zc:-0}" -eq 0 ]; then
    LEASE_FINAL=0
    say "  lease ZCARD == 0 after $(( $(date +%s) - drain_start ))s (drain peak=${drain_peak})"
    break
  fi
  if [ "$(date +%s)" -ge "$drain_deadline" ]; then
    LEASE_FINAL="$zc"
    say "  LEAK: lease ZCARD still ${zc} after 60s (drain peak=${drain_peak})"
    break
  fi
  sleep 1
done

RPM_ZCARD="$(redis_cli ZCARD "$RPM_KEY" | tr -d '[:space:]')"
die_redis_unavailable

say "[6/6] Collect stats + replica summaries"
compose logs --no-color --timestamps > "$LOG_FILE" 2>&1 || compose logs --no-color > "$LOG_FILE" 2>&1
S1="$(grep -E '\[replica-1\] SUMMARY' "$LOG_FILE" | tail -1)"
S2="$(grep -E '\[replica-2\] SUMMARY' "$LOG_FILE" | tail -1)"
S3="$(grep -E '\[replica-3\] SUMMARY' "$LOG_FILE" | tail -1)"
R2_LAST_GEN="$(grep -E '\[replica-2\] GEN ' "$LOG_FILE" | tail -1)"

# Provider-side telemetry differs by mode: G1 reads the fake /stats; G2 has no
# fake to query, so provider 429s come from the engine's own rate_limited
# failure-kind in the replica logs (distinct from admission's rate_rpm/rate_rpd
# denials). A live 429 is honest data — reported, not hidden.
if [ "$MODE" = "g2" ]; then
  TOTAL="live-groq"; MAXRPM="NA"
  PROVIDER_429="$(grep -acE 'rate_limited|rate_limit_exceeded|Too Many Requests' "$LOG_FILE" 2>/dev/null || true)"
  PROVIDER_429="${PROVIDER_429:-0}"
  R429="$PROVIDER_429"
  # G2b: Credential-leak gate — scraper logs must not contain credential material
  # (gsk_ keys or Bearer tokens). Enforced via ERE grep against collected logs.
  G2_CRED_LEAK_HITS="$(grep -aEc "gsk_[A-Za-z0-9]{8}|Authorization: Bearer" "$LOG_FILE" 2>/dev/null || true)"
  G2_CRED_LEAK_HITS="${G2_CRED_LEAK_HITS:-0}"
  g_r1="$(get_field "$S1" gen_allowed)"; g_r3="$(get_field "$S3" gen_allowed)"
  G2_GRANTS=$(( ${g_r1:-0} + ${g_r3:-0} ))
else
  STATS="$(fake_stats)"
  TOTAL="$(echo "$STATS" | awk '{print $1}')"
  R429="$(echo "$STATS" | awk '{print $2}')"
  MAXRPM="$(echo "$STATS" | awk '{print $3}')"
  TOTAL="${TOTAL:-NA}"; R429="${R429:-NA}"; MAXRPM="${MAXRPM:-NA}"
fi

hr
say "RESULTS (${GATE_LABEL})"
if [ "$MODE" = "g2" ]; then
  say "  provider: LIVE Groq (${SPIKE_MODEL_ID})  provider_429_markers=${R429}  survivor_grants(r1+r3)=${G2_GRANTS}"
else
  say "  fake-provider: total=${TOTAL}  429s=${R429}  max_rpm_observed=${MAXRPM}"
fi
say "  redis: lease ZCARD (final)=${LEASE_FINAL}  rpm zset ZCARD=${RPM_ZCARD:-NA}  post-kill raw peak=${POST_KILL_PEAK}"
say "  replica-2 last GEN before death: ${R2_LAST_GEN:-<none>}"
say "  replica-1 ${S1:-<no summary>}"
say "  replica-2 ${S2:-<no summary (killed)>}"
say "  replica-3 ${S3:-<no summary>}"
hr

# ---- Gate assertions -------------------------------------------------------
PASS=1
fail() { PASS=0; say "  FAIL  $*"; }
ok()   { say "  PASS  $*"; }

# Meaningfulness guard: the run must actually have exercised the provider.
if [ "$MODE" = "g2" ]; then
  if [ "${G2_GRANTS:-0}" -le 0 ]; then
    say "  BLOCKED: zero survivor generations against live Groq — routing/key/model wrong; G2 is not a valid test"
    PASS=0
  fi
else
  if [ "$TOTAL" = "NA" ] || [ "${TOTAL:-0}" -le 0 ]; then
    say "  BLOCKED: fake provider received 0 requests — routing/admission never fired; spike is not a valid test"
    PASS=0
  fi
fi

# G1a/G1b use the fake /stats and only apply in G1; G2 asserts zero live 429s.
if [ "$MODE" = "g2" ]; then
  if [ "${R429:-1}" = "0" ]; then ok "G2a live provider 429s == 0 (no rate_limited markers in logs)"; else fail "G2a live provider 429s == ${R429} (expected 0)"; fi
  if [ "${G2_CRED_LEAK_HITS:-0}" = "0" ]; then ok "G2b credential leak scan == 0 (gsk_/Bearer patterns not in logs)"; else fail "G2b found ${G2_CRED_LEAK_HITS} credential leak hit(s) in logs"; fi
else
  if [ "$R429" = "0" ]; then ok "G1a provider 429s == 0"; else fail "G1a provider 429s == ${R429} (expected 0)"; fi
  if [ "$MAXRPM" != "NA" ] && [ "${MAXRPM:-99}" -le 8 ]; then
    ok "G1b max_rpm_observed (${MAXRPM}) <= 8"
  else
    fail "G1b max_rpm_observed == ${MAXRPM} (expected <= 8)"
  fi
fi

if [ "$LEASE_FINAL" = "0" ]; then ok "${GATE_LABEL}c leaked lease permits == 0 within 60s"; else fail "${GATE_LABEL}c lease ZCARD == ${LEASE_FINAL} (expected 0)"; fi

r1_err="$(get_field "$S1" gen_error)"; r3_err="$(get_field "$S3" gen_error)"
if [ -n "$S1" ] && [ -n "$S3" ] && [ "${r1_err:-1}" = "0" ] && [ "${r3_err:-1}" = "0" ]; then
  ok "${GATE_LABEL}d replica-1 & replica-3 completed soak with gen_error=0 (unaffected by kill)"
else
  fail "${GATE_LABEL}d survivors: r1_summary='${S1:-none}' (err=${r1_err:-NA}) r3_summary='${S3:-none}' (err=${r3_err:-NA})"
fi

r1_gen_allowed="$(get_field "$S1" gen_allowed)"; r1_admit_allowed="$(get_field "$S1" admit_allowed)"
r3_gen_allowed="$(get_field "$S3" gen_allowed)"; r3_admit_allowed="$(get_field "$S3" admit_allowed)"
if [ -n "$S1" ] && [ -n "$S3" ] \
  && [ "${r1_gen_allowed:-g}" = "${r1_admit_allowed:-a}" ] \
  && [ "${r3_gen_allowed:-g}" = "${r3_admit_allowed:-a}" ]; then
  ok "${GATE_LABEL}e gen_allowed == admit_allowed for r1 (${r1_gen_allowed}) & r3 (${r3_gen_allowed})"
else
  fail "${GATE_LABEL}e generation/admission mismatch: r1 gen_allowed=${r1_gen_allowed:-NA} admit_allowed=${r1_admit_allowed:-NA}; r3 gen_allowed=${r3_gen_allowed:-NA} admit_allowed=${r3_admit_allowed:-NA}"
fi

FAILCLOSED_HITS="$(grep -E 'admission_redis_down_fail_closed|local_fallback|local_rate|local_concurrency' "$LOG_FILE" 2>/dev/null || true)"
if [ -z "$FAILCLOSED_HITS" ]; then
  ok "${GATE_LABEL}f fail-closed never engaged (distributed admission was under test throughout)"
else
  fail "${GATE_LABEL}f fail-closed engaged; distributed admission was not under test -- $(echo "$FAILCLOSED_HITS" | wc -l | tr -d ' ') matching line(s), first: $(echo "$FAILCLOSED_HITS" | head -1)"
fi

r1_denied_other="$(get_field "$S1" admit_denied_other)"
r3_denied_other="$(get_field "$S3" admit_denied_other)"
if [ -n "$S1" ] && [ -n "$S3" ] && [ "${r1_denied_other:-0}" = "0" ] && [ "${r3_denied_other:-0}" = "0" ]; then
  ok "${GATE_LABEL}g admit_denied_other == 0 for r1 & r3"
else
  fail "${GATE_LABEL}g admit_denied_other nonzero: r1=${r1_denied_other:-NA} r3=${r3_denied_other:-NA}"
fi

hr
if [ "$PASS" = "1" ]; then
  say "GATE ${GATE_LABEL}: \033[32mPASS\033[0m  (429s=${R429}, leaked_permits=${LEASE_FINAL})"
  EXIT=0
else
  say "GATE ${GATE_LABEL}: \033[31mFAIL\033[0m  (429s=${R429}, leaked_permits=${LEASE_FINAL})"
  EXIT=1
fi
say "Full container logs saved to ${LOG_FILE}"
exit "$EXIT"
