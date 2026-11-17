"""CPU-only audit and reductions; output speed always counts emitted tokens."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
from .common import sha


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values)-1)*q
    lower = int(position)
    upper = min(lower+1,len(values)-1)
    return values[lower]+(values[upper]-values[lower])*(position-lower)


def acceptance(rows):
    specs = [r['speculative'] for r in rows if r['speculative'] is not None]
    if not specs:
        return None
    histogram = [sum(s['acceptance_histogram'][j] for s in specs) for j in range(16)]
    steps = sum(s['num_spec_steps'] for s in specs)
    accepted = sum(s['num_accepted_draft_tokens'] for s in specs)
    proposed = sum(s['num_draft_tokens'] for s in specs)
    if sum(histogram)!=steps or sum(j*n for j,n in enumerate(histogram))!=accepted:
        raise ValueError('Native speculative counters are internally inconsistent')
    return dict(steps=steps, accepted_draft_tokens=accepted, proposed_draft_tokens=proposed,
        mean_accepted_draft_tokens=accepted/steps if steps else None,
        mean_acceptance_length=1+accepted/steps if steps else None,
        draft_acceptance_rate=accepted/proposed if proposed else None,
        zero_acceptance_fraction=histogram[0]/steps if steps else None,
        full_15_acceptance_fraction=histogram[15]/steps if steps else None,
        acceptance_histogram=histogram,
        scope='Native verify counters before EOS/max-token clipping; excludes non-speculative prefill step')


def aggregate(batches):
    rows = [r for b in batches for r in b['rows']]
    tokens = sum(len(r['tokens']) for r in rows)
    seconds = sum(b['seconds'] for b in batches)
    by_prompt = defaultdict(list)
    for b in batches:
        for r in b['rows']:
            m = r['metrics']
            by_prompt[r['id']].append(dict(ttft=m['first_token_latency'],
                core_sojourn=m['last_token_ts']-m['queued_ts'],
                decode_tpot=(m['last_token_ts']-m['first_token_ts'])/(len(r['tokens'])-1)
                    if len(r['tokens'])>1 else None,
                wall=b['seconds'] if b['batch_size']==1 else None))
    distributions = {}
    for name in ('ttft','core_sojourn','decode_tpot','wall'):
        values = [statistics.median(v[name] for v in observations if v[name] is not None)
                  for observations in by_prompt.values() if any(v[name] is not None for v in observations)]
        distributions[name] = dict(p50=quantile(values,.5),p95=quantile(values,.95),
                                  mean=statistics.mean(values) if values else None)
    return dict(emitted_tokens=tokens,seconds=seconds,output_tokens_per_second=tokens/seconds,
        requests=len(rows),unique_prompts=len(by_prompt),mean_output_tokens=tokens/len(rows),
        length_capped_requests=sum(r['finish_reason']=='length' for r in rows),
        eos_or_stop_requests=sum(r['finish_reason']=='stop' for r in rows),
        request_latency_seconds=distributions,acceptance=acceptance(rows),
        preemptions=sum(r['metrics']['num_preemptions'] for r in rows),
        peak_allocated_bytes=max(b['memory']['peak_allocated_bytes'] for b in batches),
        peak_reserved_bytes=max(b['memory']['peak_reserved_bytes'] for b in batches))


def summarize(directory):
    directory = Path(directory)
    inputs = json.loads((directory/'inputs.json').read_text())
    all_batches = []
    sessions = ['greedy-0','dflash-0','dflash-1','greedy-1']
    for session in sessions:
        path = directory/session
        complete = json.loads((path/'complete.json').read_text())
        if sha(path/'measurements.jsonl')!=complete['measurements_sha256']:
            raise ValueError('Measurement artifact changed')
        with (path/'measurements.jsonl').open() as stream:
            batches = [json.loads(line) for line in stream]
        if len(batches)!=complete['measured_batches']:
            raise ValueError('Incomplete measurement journal')
        all_batches.extend(batches)
    observations, cells, identities = defaultdict(list), defaultdict(list), set()
    for b in all_batches:
        cells[(b['mode'],b['cap'],b['batch_size'],b['source'])].append(b)
        if len(b['rows'])!=b['batch_size']:
            raise ValueError('Unexpected partial batch')
        for row in b['rows']:
            key = (row['id'],b['cap'])
            identity = (b['mode'],b['repetition'],b['batch_size'],*key)
            if identity in identities:
                raise ValueError('Duplicate measurement')
            identities.add(identity)
            observations[key].append(row)
    mismatches = []
    expected = {(p['id'],64) for p in inputs['prompts']} | {(p,256) for p in inputs['extended_ids']}
    if set(observations)!=expected or any(len(rows)!=12 for rows in observations.values()):
        raise ValueError('Missing mode/repetition/batching measurements')
    for key,rows in observations.items():
        if any((r['tokens'],r['finish_reason'])!=(rows[0]['tokens'],rows[0]['finish_reason']) for r in rows):
            mismatches.append(dict(id=key[0],cap=key[1],reason='cross-path_or_repeat_disagreement'))
        if key[1]==256 and rows[0]['tokens'][:64]!=observations[(key[0],64)][0]['tokens']:
            mismatches.append(dict(id=key[0],cap=256,reason='64_vs_256_prefix_disagreement'))
    results = []
    for (mode,cap,batch,source),measurements in sorted(cells.items()):
        summary = aggregate(measurements)
        repeats = [aggregate([b for b in measurements if b['repetition']==r]) for r in range(3)]
        summary.update(mode=mode,cap=cap,batch_size=batch,source=source,
                       repeat_output_tokens_per_second=[r['output_tokens_per_second'] for r in repeats])
        results.append(summary)
    comparisons = []
    for d in [r for r in results if r['mode']=='dflash']:
        g = next(r for r in results if r['mode']=='greedy' and
                 (r['cap'],r['batch_size'],r['source'])==(d['cap'],d['batch_size'],d['source']))
        comparisons.append(dict(cap=d['cap'],batch_size=d['batch_size'],source=d['source'],
            greedy_output_tokens_per_second=g['output_tokens_per_second'],
            dflash_output_tokens_per_second=d['output_tokens_per_second'],
            speedup=g['seconds']/d['seconds'] if not mismatches else None,
            repeat_speedups=[a/b for a,b in zip(d['repeat_output_tokens_per_second'],g['repeat_output_tokens_per_second'])]))
    return dict(schema=1,correctness=dict(passed=not mismatches,unique_prompts=64,
                prompt_cap_pairs=len(observations),request_observations=len(identities),mismatches=mismatches),
        comparisons=comparisons,cells=results,input_sha256=sha(directory/'inputs.json'),session_order=sessions,
        scope='Warm offline generation on fixed training-prompt sample; natural EOS caps64/256; pretokenized inputs; excludes network/startup; batch4 is closed batches, not saturated serving; acceptance before clipping')
