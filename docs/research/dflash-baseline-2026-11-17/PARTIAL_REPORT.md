# Provisional DFlash baseline: completed matched first pass

Job 8454544 was still running when SSH access dropped during the final greedy repetitions. The completed first greedy pass and all three DFlash passes were copied locally and checked. This document uses the fully matched first pass for speedups; it does not claim the full planned run completed.

One RTX A5000, native Qwen3-8B + DFlash-b16, BF16, invariant vLLM 0.34.0, eager, natural EOS, max64 new tokens. Fixed 32 training prompts per source; frozen models and no editor.

| Source | Requests/call | Greedy tok/s | DFlash tok/s | Speedup |
|---|---:|---:|---:|---:|
| UltraChat | 1 | 16.07 | 38.78 | 2.41x |
| GSM8K | 1 | 16.19 | 66.74 | 4.12x |
| UltraChat | 4 | 58.99 | 127.62 | 2.16x |
| GSM8K | 4 | 64.61 | 218.12 | 3.38x |

All 480 completed DFlash request outputs, including all repeats and both token caps/batch sizes, match the corresponding first-pass greedy outputs exactly. The first-pass measurements cover 160 requests per backend. Raw private output tokens and timestamps remain in the remote run and the local downloaded artifact directory.

Three-repeat DFlash single-request rates for the main workload are 38.67 tok/s (UltraChat) and 66.68 tok/s (GSM8K). First-pass mean acceptance lengths including the target token are 2.852 and 5.062; zero-accepted-draft fractions are 29.4% and 11.4%. Warmed session peak allocated GPU memory is 19.34 GiB for DFlash and 17.29 GiB for greedy.

The primary workload is capped: 28/32 UltraChat and 32/32 GSM8K prompts reached 64 tokens. This is a sampled current-runtime baseline, with separate longer-window measurements in the JSON; it is not evidence about editor generalization. Final job completion and the full three-repeat paired audit remain unverified until SSH access returns.

See [protocol](PROTOCOL.md), [first-pass metrics](first-pass-result.json), and the executed [source manifest](source-manifest.json).

## Latency and acceptance in the matched first pass

| Source | Greedy median request, s | DFlash median request, s | DFlash median TTFT, ms | Accepted drafts / step | Draft acceptance |
|---|---:|---:|---:|---:|---:|
| UltraChat | 3.950 | 1.680 | 57.3 | 1.852 | 12.34% |
| GSM8K | 3.952 | 0.946 | 50.3 | 4.062 | 27.08% |

Mean acceptance length adds one target correction/bonus token to accepted drafts per step. Native counters are before EOS/length clipping. Throughput always counts actual returned tokens. Native timing is enabled for both engines; DFlash also retains summary acceptance counters. No custom forward/logit instrumentation is timed.

## Longer-window probe: eight prompts per source

Natural EOS, maximum 256 new tokens; a smaller sample, distinct from the main table.

| Source | Requests/call | Greedy tok/s | DFlash tok/s | Speedup |
|---|---:|---:|---:|---:|
| UltraChat | 1 | 16.12 | 36.81 | 2.28x |
| GSM8K | 1 | 16.17 | 99.24 | 6.14x |
| UltraChat | 4 | 47.15 | 94.45 | 2.00x |
| GSM8K | 4 | 54.92 | 344.79 | 6.28x |

## Reproducibility and remaining work

The independent completed-session audit checked 640 request observations in 400 timed calls, comprising 57,768 returned token observations: zero output discrepancies across methods, repeats, batching and common cap prefixes. These are repeated observations of 64 prompts, not 640 independent prompts. See [audit](completed-results-audit.json) and [run status](RUN_STATUS.json).

Private downloaded artifacts are preserved at `/Users/franciszekpajak/.cache/specdec-baselines/8454544/`. Complete raw artifacts should remain under `/fs/classhomes/fpajak/speculative-decoding-project/research/dflash-baseline-8454544/` on Nexus; completion is not asserted until retrieved. The source bundle is `research/dflash-baseline-20261117-v2/`. Code is committed on `work/dflash-baseline`, with the executed harness in commit `77d1ed2`.

Once cluster access is restored, retrieve `greedy-1/`, `result.json`, package/device/runtime-source records, telemetry and accounting; verify job outcome, then run `PYTHONPATH=editor-experiment python3 -m dflash_baseline.audit /path/to/complete/artifacts`. Do not resubmit or overwrite the existing run merely because the SSH session ended. The existing job had a 50-minute wall limit.

These training-prompt fixtures support reproducible timing. Editor generalization claims require separate held-out prompts with their own matched baselines. This measures the current invariant eager runtime on an A5000, including prefill and detokenization, with pretokenized inputs and model load/warmup excluded. It does not measure a tuned serving configuration or full responses for every prompt.
