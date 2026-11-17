"""Run clean native generation, with built-in request and acceptance statistics."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from .common import prepare, save, sha


def child(args):
    import torch
    import transformers
    import vllm
    from vllm import LLM, SamplingParams
    if vllm.__version__ != '0.34.0' or os.environ.get('VLLM_BATCH_INVARIANT') != '1':
        raise ValueError('Require pinned invariant vLLM runtime')
    torch.set_num_threads(4)
    inputs = json.loads((args.output/'inputs.json').read_text())
    path = args.output/args.session
    path.mkdir()
    config = dict(model=str(args.project/'data/models/qwen3-8b'), dtype='bfloat16',
        tensor_parallel_size=1, max_model_len=4096, max_num_seqs=4, max_num_batched_tokens=256,
        enable_chunked_prefill=True, enable_prefix_caching=False, enforce_eager=True,
        async_scheduling=False, seed=0, kv_cache_memory_bytes=2048*1024**2,
        attention_config={'backend':'FLASH_ATTN'}, generation_config='vllm',
        worker_extension_cls='dflash_baseline.worker.BaselineWorker',
        disable_log_stats=False,
        per_request_spec_decode_metrics='summary' if args.mode == 'dflash' else 'none')
    if args.mode == 'dflash':
        config['speculative_config'] = dict(method='dflash',
            model=str(args.project/'data/models/qwen3-8b-dflash-b16'),
            num_speculative_tokens=15, max_model_len=4096)
    run = dict(config=config, mode=args.mode, repetitions=args.repetitions,
        input_sha256=sha(args.output/'inputs.json'),
        runtime=dict(vllm=vllm.__version__, torch=str(torch.__version__),
                     transformers=transformers.__version__, python=platform.python_version(),
                     cuda=torch.version.cuda, host=platform.node(),
                     job_id=os.environ.get('SLURM_JOB_ID'), visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')),
        timing='perf_counter around blocking llm.generate; worker synchronized outside timed regions; pretokenized input, detokenization enabled; excludes startup/warmup/serialization',
        sampling=dict(temperature=0, seed=0, ignore_eos=False, logprobs=None))
    save(path/'run.json', run)
    started = time.monotonic()
    llm = LLM(**config)
    startup = llm.collective_rpc('baseline_state', kwargs={'reset_peak':True})[0]
    if (not startup['invariant_active'] or startup['model_class'] != 'Qwen3ForCausalLM'
            or not startup['attention'] or any(not a['batch_invariant'] for a in startup['attention'])):
        raise ValueError('Canonical runtime activation failed')
    save(path/'startup.json', dict(**startup, initialization_seconds=time.monotonic()-started))
    cells = [(64,1),(64,4),(256,1),(256,4)]
    # Complete representative warmups for every execution shape and output budget.
    for cap, batch_size in cells:
        sampling = SamplingParams(temperature=0, max_tokens=cap, seed=0)
        for j in range(3):
            warmup = [inputs['warmup'][(j+i)%len(inputs['warmup'])] for i in range(batch_size)]
            llm.generate([{'prompt_token_ids':p['prompt']} for p in warmup], sampling, use_tqdm=False)
    llm.collective_rpc('baseline_state', kwargs={'reset_peak':True})
    measured_batches = 0
    with (path/'measurements.jsonl').open('w') as stream:
        for repetition in args.repetitions:
            plan = cells if repetition % 2 == 0 else list(reversed(cells))
            for cap, batch_size in plan:
                sources = sorted(inputs['population'], reverse=bool(repetition%2))
                for source in sources:
                    prompts = [r for r in inputs['prompts'] if r['source']==source and
                               (cap==64 or r['id'] in inputs['extended_ids'])]
                    random.Random(1729+repetition).shuffle(prompts)
                    sampling = SamplingParams(temperature=0, max_tokens=cap, seed=0)
                    for lo in range(0,len(prompts),batch_size):
                        batch = prompts[lo:lo+batch_size]
                        requests = [{'prompt_token_ids':p['prompt']} for p in batch]
                        llm.collective_rpc('baseline_state')  # Outside measured generation.
                        started = time.perf_counter()
                        outputs = llm.generate(requests, sampling, use_tqdm=False)
                        seconds = time.perf_counter()-started
                        memory = llm.collective_rpc('baseline_state')[0]
                        if len(outputs) != len(batch):
                            raise ValueError('Missing requests')
                        rows = []
                        for p, o in zip(batch, outputs):
                            if list(o.prompt_token_ids) != p['prompt'] or not o.finished:
                                raise ValueError('Request identity/completion mismatch')
                            completion = o.outputs[0]
                            stats = asdict(o.metrics) if o.metrics is not None else None
                            spec = completion.spec_decode_metrics
                            if stats is None or stats['first_token_latency'] <= 0:
                                raise ValueError('Missing native request timing')
                            if args.mode == 'dflash' and len(completion.token_ids)>1 and spec is None:
                                raise ValueError('Missing native speculative statistics')
                            rows.append(dict(id=p['id'], source=source, prompt_tokens=len(p['prompt']),
                                tokens=list(completion.token_ids), finish_reason=completion.finish_reason,
                                stop_reason=completion.stop_reason, metrics=stats,
                                speculative=None if spec is None else spec.to_dict(),
                                num_cached_tokens=o.num_cached_tokens))
                        record = dict(mode=args.mode, repetition=repetition, cap=cap, batch_size=batch_size,
                                      source=source, seconds=seconds, rows=rows,
                                      memory={k:v for k,v in memory.items() if k.endswith('_bytes')})
                        stream.write(json.dumps(record)+'\n'); stream.flush()
                        measured_batches += 1
                    print(json.dumps(dict(session=args.session,repetition=repetition,cap=cap,
                                          batch_size=batch_size,source=source,measured_batches=measured_batches)),flush=True)
    save(path/'complete.json', dict(measurements_sha256=sha(path/'measurements.jsonl'),
                                   measured_batches=measured_batches, final_state=llm.collective_rpc('baseline_state')[0]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--preflight',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['greedy','dflash'])
    p.add_argument('--session')
    p.add_argument('--repetitions',type=int,nargs='+')
    args=p.parse_args()
    if args.session:
        child(args)
        return
    args.output.mkdir(parents=True,exist_ok=False)
    prepare(args.project,args.preflight,args.output)
    # Reverse backend order between early and late measurements to expose drift.
    for session,mode,repetitions in [('greedy-0','greedy',[0]),('dflash-0','dflash',[0]),
                                    ('dflash-1','dflash',[1,2]),('greedy-1','greedy',[1,2])]:
        command=[sys.executable,'-u','-m','dflash_baseline.run','--project',str(args.project),
                 '--output',str(args.output),'--mode',mode,'--session',session,'--repetitions',
                 *map(str,repetitions)]
        with (args.output/(session+'.log')).open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    from .summarize import summarize
    save(args.output/'result.json',summarize(args.output))


if __name__=='__main__':
    main()
