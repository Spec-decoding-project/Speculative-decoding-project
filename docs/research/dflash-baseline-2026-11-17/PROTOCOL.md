# Native DFlash baseline protocol

Authorized by the user's request for baseline performance on the current prompt
datasets. No training, source-journal edits, or downloads.

Use the authenticated 50,000-training-prompt index: 44,000 UltraChat and 6,000
GSM8K. Select 32 prompts per source by fixed hash of identity, before inference,
without inspecting outputs or selecting repairable cases. No development/final-
test prompts enter this probe. Preserve IDs, record hashes, original tokenized
prompts and exact model/tokenizer hashes.

Primary: natural EOS, max64 new tokens on all64 prompts, matching current
collection. Secondary: max256 on the first eight selected prompts per source.
Report lengths and cap/EOS counts; compare length budgets on the common subset.
No input truncation. The balanced sample is not the corpus's 88/12 source mix.

Target-only greedy versus native DFlash block16 (15 speculative tokens), BF16,
pinned vLLM0.34.0, batch invariance, FlashAttention, eager, synchronous scheduling,
chunked prefill, no prefix cache, context4096, token budget256, max sequences4,
KV reservation2GiB. Same assigned RTX A5000/four CPUs. This is the current
canonical configuration, not the fastest possible vLLM setup or other hardware.

Actual generate batches1/4 separately, three repetitions. Warm every cap/batch
setting with three completed calls per fresh engine. Process order G,D,D,G:
first pair repetition0, second pair repetitions1/2. Reverse workload/source
order and reshuffle requests deterministically. Retain all repeat rates.

Time perf_counter around blocking llm.generate, including request setup, target
prefill, drafting, verification, decoding and output detokenization. Inputs are
pretokenized. Exclude load, warmup, boundary synchronization/memory RPC, file
serialization and queue. No forward/logit hooks or CPU vocabulary hashes in
timing. Native request timing is enabled in both backends, with summary spec
counters additionally enabled for DFlash; their CPU overhead remains included. Four-request closed batches are
not saturated online serving throughput.

Require exact emitted tokens/finish reasons across modes, repeats and batching,
and matching prefixes across output budgets. Preserve mismatches and withhold
correctness-qualified speedup if agreement fails. No universal logit guarantee.

Report returned output tokens / summed call seconds, matched speedup, repeats,
per-prompt median latency/TTFT then sample p50/p95, average decode TPOT, output
lengths, cap fractions, accepted drafts/round, bonus-inclusive acceptance length,
draft acceptance fraction, histogram and zero/full acceptance fractions. Native
counters precede EOS/length clipping and cannot replace emitted-token counts.
Record allocated/reserved GPU peaks, telemetry and preemptions. Preserve raw
private outputs and publish aggregate audited results with reproduction steps.
