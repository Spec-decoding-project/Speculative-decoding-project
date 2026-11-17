"""Independent CPU audit of raw requests; does not import the summarizer."""
from collections import defaultdict
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics


def audit(directory):
    inputs=json.loads((directory/'inputs.json').read_text())
    lookup={p['id']:p for p in inputs['prompts']}
    rows, times = {}, defaultdict(list)
    batch_count=0
    for session in ('greedy-0','dflash-0','dflash-1','greedy-1'):
        path=directory/session
        meta=json.loads((path/'run.json').read_text())
        complete=json.loads((path/'complete.json').read_text())
        raw=(path/'measurements.jsonl').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==complete['measurements_sha256']
        assert len(raw.splitlines())==complete['measured_batches']
        for line in raw.splitlines():
            b=json.loads(line)
            assert b['mode']==meta['mode'] and b['repetition'] in meta['repetitions']
            assert b['seconds']>0 and len(b['rows'])==b['batch_size']
            batch_count+=1
            for r in b['rows']:
                key=(r['id'],b['cap'],b['mode'],b['batch_size'],b['repetition'])
                assert key not in rows
                rows[key]=r
                p=lookup[r['id']]
                assert p['split']=='train' and r['source']==p['source']==b['source']
                assert r['prompt_tokens']==len(p['prompt'])
                assert 0<len(r['tokens'])<=b['cap'] and r['finish_reason'] in ('stop','length')
                assert r['finish_reason']!='length' or len(r['tokens'])==b['cap']
                assert r['num_cached_tokens']==0
                m=r['metrics']
                assert 0<m['queued_ts']<=m['scheduled_ts']<=m['first_token_ts']<=m['last_token_ts']
                assert m['first_token_latency']>0 and not m['is_corrupted'] and m['num_preemptions']==0
                if r['speculative']:
                    s=r['speculative']; h=s['acceptance_histogram']
                    assert len(h)==16 and all(type(v) is int and v>=0 for v in h)
                    assert sum(h)==s['num_spec_steps']
                    assert sum(j*n for j,n in enumerate(h))==s['num_accepted_draft_tokens']
                    assert s['num_accepted_draft_tokens']<=s['num_draft_tokens']<=15*sum(h)
                if b['batch_size']==1:
                    times[(r['source'],b['cap'],r['id'],b['mode'])].append(b['seconds'])
    expected=set()
    for name in lookup:
        for cap in ([64,256] if name in inputs['extended_ids'] else [64]):
            for mode,batch,rep in itertools.product(('greedy','dflash'),(1,4),range(3)):
                expected.add((name,cap,mode,batch,rep))
    assert set(rows)==expected
    for name,cap in {(k[0],k[1]) for k in rows}:
        base=rows[(name,cap,'greedy',1,0)]
        for mode,batch,rep in itertools.product(('greedy','dflash'),(1,4),range(3)):
            r=rows[(name,cap,mode,batch,rep)]
            assert r['tokens']==base['tokens'] and r['finish_reason']==base['finish_reason']
        assert cap!=256 or base['tokens'][:64]==rows[(name,64,'greedy',1,0)]['tokens']
    intervals=[]
    rng=random.Random(20261117)
    for source,cap in sorted({k[:2] for k in times}):
        names=sorted({k[2] for k in times if k[:2]==(source,cap)})
        pairs=[tuple(statistics.mean(times[(source,cap,n,m)]) for m in ('greedy','dflash')) for n in names]
        estimates=[]
        for _ in range(5000):
            sample=[rng.choice(pairs) for _ in pairs]
            estimates.append(sum(g for g,d in sample)/sum(d for g,d in sample))
        estimates.sort()
        intervals.append(dict(source=source,cap=cap,unique_prompts=len(names),
            speedup=sum(g for g,d in pairs)/sum(d for g,d in pairs),
            paired_prompt_bootstrap_95_interval=[estimates[125],estimates[4874]]))
    return dict(passed=True,request_observations=len(rows),timed_batches=batch_count,
        token_observations=sum(len(r['tokens']) for r in rows.values()),unique_prompts=len(lookup),
        single_request_speedup_intervals=intervals,
        interval_scope='5000 paired prompt resamples of three-repeat means; prompt variation, not independent-engine uncertainty')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    print(json.dumps(audit(p.parse_args().directory),indent=2))
