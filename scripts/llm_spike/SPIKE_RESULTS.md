# Multi-Replica Admission Spike — Gate G1 + G2 Results

**Date:** 2026-07-01 (G1 runs 2026-07-02 04:30–04:43 UTC container clock)
**Verdict: GATE G1 PASS** — 429s=0, max observed sliding-window RPM=2 (limit 8), leaked permits=0.

**P1.12 exit-gate additions (2026-07-02):**
- **GATE G2 PASS** (live Groq, `llama-3.1-8b-instant`, `groq=25/900`@safety1.0) — 0 provider 429s,
  lease ZCARD drained to 0, `gen_allowed == admit_allowed` for survivors, fail-closed never engaged.
  See **§G2 (real Groq)** below.
- **Fail-closed drill PASS** — `docker stop redis-spike` mid-soak → fail-closed engaged on all 3
  replicas, zero crashes, zero provider 429s; `docker start` → recovered without any replica restart.
  See **§Fail-closed drill** below.

## Setup

- 3 replicas (`replica_load.py`, golden-style single-candidate `ModelPool`, `AI_ADMISSION_MODE=shared`),
  each firing `generate()` at 1 rps — 3 rps offered load fleet-wide.
- One shared `redis-spike` (redis:7-alpine, `--appendonly yes --maxmemory-policy noeviction`).
- One fake provider (`fake_provider.py`) enforcing RPM=10 (sliding 60s) / RPD=200 per key, 429 beyond,
  ~2s response latency so leases are meaningfully held; gateway configured to
  `AI_PROVIDER_RATE_LIMITS=groq=8/160`, `AI_RATE_LIMIT_SAFETY_FACTOR=1.0` (80% of the fake's ceiling),
  groq concurrency limit 1 (default `AI_PROVIDER_CONCURRENCY_LIMITS`).
- Single credential ⇒ lane = `groq` (`ai:adm:lease:groq`, `ai:adm:rpm:groq`, `ai:adm:rpd:groq:<day>`).
- Chaos: `docker kill --signal=KILL` on replica-2 at ~T+40% of soak, deliberately timed while a
  concurrency lease was held (run_spike.sh waits up to 15s for lease ZCARD ≥ 1 before killing).

## QUICK run (SOAK_SECONDS=90, shakeout) — verbatim

```
RESULTS
  fake-provider: total=4  429s=0  max_rpm_observed=3
  redis: lease ZCARD (final)=0  rpm zset ZCARD=8  post-kill raw peak=1
  replica-2 last GEN before death: replica-2-1  | 2026-07-02T04:33:16.729019945Z [replica-2] GEN #35 outcome=exhausted (All 1 models exhausted. Last error: groq:llama-3.3-70b-versatile: admission denied (rate_rpm))
  replica-1 replica-1-1  | 2026-07-02T04:34:12.513346085Z [replica-1] SUMMARY attempts=90 gen_allowed=2 gen_exhausted=88 gen_error=0 admit_allowed=2 admit_denied_rate=83 admit_denied_lease=5 admit_denied_other=0 admit_n=90 admit_p50_ms=0.31 admit_p95_ms=0.75 admit_max_ms=2.92
  replica-2 <no summary (killed)>
  replica-3 replica-3-1  | 2026-07-02T04:34:12.806039473Z [replica-3] SUMMARY attempts=90 gen_allowed=1 gen_exhausted=89 gen_error=0 admit_allowed=1 admit_denied_rate=84 admit_denied_lease=5 admit_denied_other=0 admit_n=90 admit_p50_ms=0.34 admit_p95_ms=0.70 admit_max_ms=0.86
  PASS  G1a provider 429s == 0
  PASS  G1b max_rpm_observed (3) <= 8
  PASS  G1c leaked lease permits == 0 within 60s
  PASS  G1d replica-1 & replica-3 completed soak with gen_error=0 (unaffected by kill)
GATE G1: PASS  (429s=0, max_rpm_observed=3, leaked_permits=0)
```

(QUICK's kill landed while replica-2 was rate-denied, i.e. not lease-holding — motivating the
lease-aware kill timing used for the FULL run.)

## FULL run (SOAK_SECONDS=300, THE gate run) — verbatim

```
=== LLM admission spike (Gate G1) — SOAK=300s kill@120s rate=1rps latency=2000ms ===
...
  raw lease ZCARD at kill = 1 (>=1 means a permit is held mid-flight)
  SIGKILL sent to replica-2 (8df15beb18fb)
[4/6] Post-kill lease timeline (raw ZCARD every 2s until soak end)
  T+120s raw_lease_zcard=1
  ... (=1 continuously through T+180s) ...
  T+182s raw_lease_zcard=0
  ... (=0 except two live-generation blips at T+236/238s) ...
[5/6] Soak ended — drain check (reap+count -> 0 within 60s)
  lease ZCARD == 0 after 1s (drain peak=0)
RESULTS
  fake-provider: total=9  429s=0  max_rpm_observed=2
  redis: lease ZCARD (final)=0  rpm zset ZCARD=8  post-kill raw peak=1
  replica-2 last GEN before death: replica-2-1  | 2026-07-02T04:38:48.118378866Z [replica-2] GEN #122 outcome=exhausted (All 1 models exhausted. Last error: groq:llama-3.3-70b-versatile: admission denied (lease_unavailable))
  replica-1 replica-1-1  | 2026-07-02T04:41:47.657203481Z [replica-1] SUMMARY attempts=300 gen_allowed=2 gen_exhausted=298 gen_error=0 admit_allowed=2 admit_denied_rate=285 admit_denied_lease=13 admit_denied_other=0 admit_n=300 admit_p50_ms=0.27 admit_p95_ms=0.48 admit_max_ms=0.79
  replica-2 <no summary (killed)>
  replica-3 replica-3-1  | 2026-07-02T04:41:47.648083339Z [replica-3] SUMMARY attempts=300 gen_allowed=4 gen_exhausted=296 gen_error=0 admit_allowed=4 admit_denied_rate=283 admit_denied_lease=13 admit_denied_other=0 admit_n=300 admit_p50_ms=0.29 admit_p95_ms=0.72 admit_max_ms=10.19
  PASS  G1a provider 429s == 0
  PASS  G1b max_rpm_observed (2) <= 8
  PASS  G1c leaked lease permits == 0 within 60s
  PASS  G1d replica-1 & replica-3 completed soak with gen_error=0 (unaffected by kill)
GATE G1: PASS  (429s=0, max_rpm_observed=2, leaked_permits=0)
```

## Gate criteria

| # | Criterion | Result | Evidence |
|---|---|---|---|
| G1a | Provider 429s == 0 | **PASS** | fake `/stats`: `429s=0` (total=9 received) |
| G1b | Max sliding-60s RPM across 3 replicas ≤ 8 | **PASS** | fake `/stats`: `max_rpm_observed=2` (counts every received request, sampled at every arrival) |
| G1c | Zero leaked lease permits ≤ 60s after SIGKILL/soak end | **PASS** | reap+count `ZCARD ai:adm:lease:groq` = 0 one second after soak end; orphan self-expired at TTL (below) |
| G1d | Kill does not disturb survivors | **PASS** | replica-1/3 both completed 300 attempts, `gen_error=0`, and kept winning grants post-kill (r3 #181, r1 #183, r3 #241, r1 #243) |

## SIGKILL / leaked-permit anatomy (the interesting part)

Replica-2 was killed at ~T+121 **mid-generation**: its attempt #121 had passed the rate bucket,
acquired the single groq lease, and was inside the fake provider's 2s response latency when the
SIGKILL landed. Proof (raw per-attempt log, archived verbatim below): GEN #120 is the last normal
line before the gap; **#121 never logged an outcome** (process died before `one_attempt` returned);
#122 logged *immediately* afterward with `admission denied (lease_unavailable)` — only possible if
#121 was still holding the lease — and #123 never appears at all (the container was already dead
before its tick). The provider's `total=9` = 8 logged allowed generations + this in-flight (#121)
ninth request. *(Corrected in harness-hardening round 1 — this section originally named #123 as
the in-flight attempt; the raw log shows it was #121. See task-p1-7-report.md "Fix round 1".)*

- The orphaned lease member stayed **raw**-visible in the ZSET until T+182 (the sampler uses plain
  ZCARD without reaping). Semantically it only occupied the slot until its 30s TTL (~T+151) — every
  `_ACQUIRE` runs `ZREMRANGEBYSCORE` before counting, so from T+151 the slot was free to any acquirer.
- The physical member was removed at T+182 by the next rate-bucket-allowed admission (r3's GEN #181,
  ~T+181→ allowed at T+183) — exact causal match between the log and the timeline.
- Between kill and TTL expiry (~30s) the orphan did hold the concurrency slot (`lease_unavailable`
  denials for survivors in that window). That is the designed worst case: a crashed holder costs at
  most `ttl_ms=30s` of one slot, with zero operator intervention. No reaper process needed.

## §9.3 concurrency-semantics observation → decision input

Question (report §9.3): hard global leases vs per-replica caps + shared rate bucket only.

- **Admission latency is a non-issue.** Full-run `admit()` (rate-bucket Lua + lease Lua, both on
  shared Redis, measured around the facade's admit call): p50 0.27–0.29 ms, p95 **0.48–0.72 ms**,
  max 10.19 ms across 600 survivor admissions. Two orders of magnitude under the 50 ms decision
  threshold in the task brief.
- **No starvation.** Grants rotated across replicas (r2, r3 early; r3, r1 after the kill); after
  replica-2 died, survivors continued acquiring on the same cadence. Drain to zero at soak end took 1s.
- **Crash-safety demonstrated**, not assumed: a real SIGKILL mid-flight leaked exactly one permit,
  which self-healed at TTL and was physically reaped by the next acquire — the exact scenario plain
  INCR/DECR counters fail (permanent slot loss).

**Recommendation: KEEP hard global leases** (the §5.2 design as implemented). The extra Redis
round-trip is sub-millisecond, starvation did not occur, and the SIGKILL leak path is provably
self-healing. No switch to per-replica caps is warranted.

**Recorded observation (tuning, not correctness):** admit order is rate-bucket-first (consumption)
→ lease. Under contention (3 replicas, groq concurrency=1, 2s generations), a bucket pass whose
lease is then busy burns a rate token (`lease_unavailable`, 26 burned across survivors vs 8 grants).
Consumption therefore clusters into bursts that age out together, producing a 60s limit cycle
(grants landed at :49–:51 of each minute) and ~9 provider calls per 300s against a 8/min budget.
This is the documented, deliberately conservative (ban-safe) direction — controller.py accepts the
burn explicitly — but if free-tier throughput utilization ever matters, the follow-up would be a
lease-first probe or a bounded retry-on-lease-contention before consuming a token. No change made;
gate semantics are about not overshooting, and it did not overshoot.

## Certified run raw excerpts

Archived here verbatim (harness-hardening round 1) so this evidence survives log cleanup —
`last_run.log` stays gitignored and gets overwritten by every rerun, including G2.

**Replica-1 SUMMARY** (`last_run.log:1447`):
```
replica-1-1  | 2026-07-02T04:41:47.657203481Z [replica-1] SUMMARY attempts=300 gen_allowed=2 gen_exhausted=298 gen_error=0 admit_allowed=2 admit_denied_rate=285 admit_denied_lease=13 admit_denied_other=0 admit_n=300 admit_p50_ms=0.27 admit_p95_ms=0.48 admit_max_ms=0.79
```

**Replica-3 SUMMARY** (`last_run.log:1034`):
```
replica-3-1  | 2026-07-02T04:41:47.648083339Z [replica-3] SUMMARY attempts=300 gen_allowed=4 gen_exhausted=296 gen_error=0 admit_allowed=4 admit_denied_rate=283 admit_denied_lease=13 admit_denied_other=0 admit_n=300 admit_p50_ms=0.29 admit_p95_ms=0.72 admit_max_ms=10.19
```

**Replica-2** — no SUMMARY (killed); the raw lines either side of the gap that prove #121 (not
#123) was the in-flight attempt:
```
replica-2-1  | 2026-07-02T04:38:46.119296362Z [replica-2] GEN #120 outcome=exhausted (All 1 models exhausted. Last error: groq:llama-3.3-70b-versatile: admission denied (rate_rpm))
replica-2-1  | 2026-07-02T04:38:48.118378866Z [replica-2] GEN #122 outcome=exhausted (All 1 models exhausted. Last error: groq:llama-3.3-70b-versatile: admission denied (lease_unavailable))
```
(#121 falls between these two timestamps and never logged — see "SIGKILL / leaked-permit anatomy" above.)

**fake-provider `/stats` JSON** at soak end (schema per `fake_provider.py`'s `/stats` handler is
exactly `{"total", "429s", "max_rpm_observed"}`; the raw HTTP response body wasn't separately
persisted, only these already-cited parsed values):
```json
{"total": 9, "429s": 0, "max_rpm_observed": 2}
```

**Lease timeline** (`run_spike.sh` step `[4/6]`; this is orchestrator stdout, not container output,
so it is not part of `last_run.log` — the lines below are the complete surviving transcript, as
captured into this document at run time):
```
T+120s raw_lease_zcard=1
... (=1 continuously through T+180s) ...
T+182s raw_lease_zcard=0
... (=0 except two live-generation blips at T+236/238s) ...
```

## G2 (real Groq)

**Date:** 2026-07-02 (~20:01–20:06 UTC container clock). **Verdict: GATE G2 PASS.**
Run once, unattended, via `REAL_GROQ=1 bash scripts/llm_spike/run_spike.sh`.

### Setup

- Same 3-replica distributed-admission topology as G1, pointed at the **live** endpoint
  `https://api.groq.com/openai/v1` (`GROQ_BASE_URL`), model **`llama-3.1-8b-instant`** — confirmed
  currently valid by one authenticated `GET /v1/models` before the run.
- Real `GROQ_API_KEY` read from the repo `.env` and injected via compose substitution
  (`SPIKE_GROQ_API_KEY`). The `.env` value is a two-credential comma list; the harness uses the
  **first** credential so the spike keeps a single admission lane (`ai:adm:*:groq`). The key is never
  echoed, logged, or written to any file — verified by scripted gate G2b (ERE grep against
  `gsk_[A-Za-z0-9]{8}|Authorization: Bearer` patterns); replica boot lines print base_url/model/limits only.
  Certified log re-checked: 0 credential-leak hits.
- Admission `AI_PROVIDER_RATE_LIMITS=groq=25/900`, `AI_RATE_LIMIT_SAFETY_FACTOR=1.0` ⇒ effective 25
  RPM / 900 RPD fleet-wide. Offered load 0.5 rps × 3 replicas = 1.5 rps (~90 rpm), so admission is the
  binding constraint. `max_output_tokens=16` + trivial prompt so token spend is negligible.
- **Published limits re-verified** from live `x-ratelimit-*` response headers on this key/tier:
  `x-ratelimit-limit-requests: 14400` (RPD-scale bucket, ~10/min sustained refill, 14399 remaining),
  `x-ratelimit-limit-tokens: 6000` TPM. 25 rpm × ~30 tok ≈ 750 tok/min and ~125 requests over 5 min
  both sit far under those buckets ⇒ zero 429s expected. (The brief's assumed "30/1k" is superseded
  by these measured numbers; 25/900 stays conservative against them.)
- Chaos: `docker kill --signal=KILL` on replica-2 at ~T+120s (40% of the 300s soak).

### Verbatim RESULTS

```
RESULTS (G2)
  provider: LIVE Groq (llama-3.1-8b-instant)  provider_429_markers=0  survivor_grants(r1+r3)=53
  redis: lease ZCARD (final)=0  rpm zset ZCARD=25  post-kill raw peak=0
  replica-2 last GEN before death: [replica-2] GEN #67 outcome=exhausted (All 1 models exhausted. Last error: groq:llama-3.1-8b-instant: admission denied (lease_unavailable))
  replica-1 SUMMARY attempts=150 gen_allowed=0  gen_exhausted=150 gen_error=0 admit_allowed=0  admit_denied_rate=101 admit_denied_lease=49 admit_denied_other=0 admit_n=150 admit_p50_ms=0.38 admit_p95_ms=0.94  admit_max_ms=1.50
  replica-3 SUMMARY attempts=150 gen_allowed=53 gen_exhausted=97  gen_error=0 admit_allowed=53 admit_denied_rate=97  admit_denied_lease=0  admit_denied_other=0 admit_n=150 admit_p50_ms=0.37 admit_p95_ms=10.62 admit_max_ms=11.73
  PASS  G2a live provider 429s == 0 (no rate_limited markers in logs)
  PASS  G2b credential leak scan == 0 (gsk_/Bearer patterns not in logs)
  PASS  G2c leaked lease permits == 0 within 60s
  PASS  G2d replica-1 & replica-3 completed soak with gen_error=0 (unaffected by kill)
  PASS  G2e gen_allowed == admit_allowed for r1 (0) & r3 (53)
  PASS  G2f fail-closed never engaged (distributed admission was under test throughout)
  PASS  G2g admit_denied_other == 0 for r1 & r3
GATE G2: PASS  (429s=0, leaked_permits=0)
```

### Gate criteria

| # | Criterion | Result | Evidence |
|---|---|---|---|
| G2a | Zero **live provider** 429s | **PASS** | 0 `rate_limited` / `rate_limit_exceeded` / `Too Many Requests` markers in replica logs (engine sets `rate_limited` failure-kind only on a real 429; distinct from admission's `rate_rpm`/`rate_rpd` denials) |
| G2b | Credential-leak scan == 0 | **PASS** | ERE grep over `last_run.log` for `gsk_[A-Za-z0-9]{8}` (Groq key) or `Authorization: Bearer` (leaked tokens) returned 0 hits — the key was never echoed, logged, or written to any file |
| G2c | Lease ZCARD drains ≤ 60s | **PASS** | `ai:adm:lease:groq` = 0 at soak end; no permit leaked (the SIGKILL landed between leases — real Groq holds a lease ~0.5s, so the 15s kill-window caught none; the mid-flight-leak→TTL-reap path is already proven by the G1 FULL run above) |
| G2e | `gen_allowed == admit_allowed` (survivors) | **PASS** | r1 0==0, r3 53==53 — every admitted call completed generation; no post-admission provider failure |
| G2f | Fail-closed never engaged | **PASS** | zero `admission_redis_down_fail_closed` / `local_*` markers — distributed controller under test throughout |

### Observation (not a gate failure)

Grants concentrated on replica-3 (53) while replica-1 won 0 — the same bucket-then-lease limit cycle
noted in §9.3, sharper here because live Groq responses (~0.5s) free the single groq lease much faster
than the fake's 2s latency, so whichever replica polls at the free instant keeps winning. Fleet output
(~53+ grants / 300s ≈ 10.6/min) stayed well under the 25/min budget and produced **zero** 429s — the
conservative (ban-safe) direction. No correctness impact; recorded as tuning input for §9.3, consistent
with the G1 finding.

## Fail-closed drill

**Date:** 2026-07-02 (~20:13–20:16 UTC container clock). **Verdict: PASS.**
`DRILL=failclosed bash scripts/llm_spike/run_spike.sh` — fake-provider topology, scripted
PASS/FAIL. Fake `FAKE_RPM` raised to 30 for this drill: the per-replica fallback clamp is 6/min, so a
3-replica fleet peaks near 18/min while Redis is down; 30/min models a real free tier's burst headroom
(Groq's 14400/day bucket), so a 429 here would be a genuine fail-closed regression rather than an
artifact of G1's deliberately-strict 10/min provider.

### Timeline (SOAK=160s)

```
[3/5] Soak to ~T+40s (distributed admission live), then docker stop redis-spike
  pre-stop provider total=1; stopping redis-spike (fail-closed inducement)
  redis-spike stopped; holding down 25s so every replica trips fail-closed
[4/5] docker start redis-spike (recovery) at ~T+65s
  redis-spike back; provider total so far=19; observing recovery for remainder of soak (60s reprobe)
DRILL RESULTS
  fail-closed markers=3  recovery markers=3  tracebacks=0
  provider: total=20  429s=0   replica restarts=0  summaries=3/3
  post-recovery allowed GENs (distributed grants resumed)=7
  replica-1 SUMMARY attempts=160 gen_allowed=6 gen_exhausted=154 gen_error=0 admit_allowed=6 admit_denied_rate=95 admit_denied_lease=4 admit_denied_other=55 ...
  replica-2 SUMMARY attempts=160 gen_allowed=8 gen_exhausted=152 gen_error=0 admit_allowed=8 admit_denied_rate=93 admit_denied_lease=4 admit_denied_other=55 ...
  replica-3 SUMMARY attempts=160 gen_allowed=6 gen_exhausted=154 gen_error=0 admit_allowed=6 admit_denied_rate=93 admit_denied_lease=6 admit_denied_other=55 ...
  PASS  D1 fail-closed engaged (3 admission_redis_down_fail_closed marker(s))
  PASS  D2 zero crashes/unhandled (3/3 replicas finished soak, gen_error=0, tracebacks=0)
  PASS  D3 provider 429s == 0 through the outage
  PASS  D4 recovered WITHOUT restart (3 recovery marker(s), 0 restarts, 7 distributed grants post-recovery)
GATE DRILL(failclosed): PASS  (fail_closed=3, recovered=3, 429s=0, restarts=0)
```

### Gate criteria

| # | Criterion | Result | Evidence |
|---|---|---|---|
| D1 | Fail-closed markers PRESENT | **PASS** | 3 `admission_redis_down_fail_closed` (one per replica) after `docker stop`; `admit_denied_other=55`/replica = LocalFallbackController `local_rate`/`local_concurrency` denials during the outage |
| D2 | Zero crashes / unhandled | **PASS** | 3/3 replicas ran the full soak and emitted SUMMARY; `gen_error=0`; 0 tracebacks in logs — Redis faults were caught and clamped, never propagated |
| D3 | Zero provider 429s | **PASS** | fake `/stats` `429s=0` — the per-replica fallback clamp kept the uncoordinated fleet under the provider ceiling |
| D4 | Recovery without restart | **PASS** | 3 `admission_redis_recovered` after `docker start`, 0 container restarts (`restart:"no"`, RestartCount 0), 7 allowed GENs logged after the recovery marker = distributed grants resumed |

## Artifacts

- Harness: `scripts/llm_spike/{fake_provider.py,replica_load.py,run_spike.sh}` +
  `docker-compose.llm-spike.yml` (repo root; isolated `-p llm-spike` project, no host ports except
  fake-provider debug map 19900).
- Full container logs of the gate run: `scripts/llm_spike/last_run.log` (untracked).
- Reproduce: `bash scripts/llm_spike/run_spike.sh` (full 300s) or `QUICK=1 bash ...` (90s).
