import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def order(identity):
    return hashlib.sha256(('dflash-baseline-20261117:' + identity).encode()).hexdigest()


def select(rows):
    sources = sorted({r['source'] for r in rows if r['split'] == 'train'})
    if sources != ['HuggingFaceH4/ultrachat_200k', 'openai/gsm8k']:
        raise ValueError('Unexpected corpus sources')
    selected, warmup, population = [], [], {}
    for source in sources:
        candidates = sorted((r for r in rows if r['split'] == 'train' and r['source'] == source),
                            key=lambda r: order(r['id']))
        if len(candidates) < 36:
            raise ValueError('Insufficient distinct training prompts')
        population[source] = len(candidates)
        selected.extend(candidates[:32])
        warmup.extend(candidates[32:36])
    if len({r['id'] for r in selected + warmup}) != 72:
        raise ValueError('Duplicate benchmark identities')
    return dict(prompts=selected, warmup=warmup, population=population,
                extended_ids=[r['id'] for source in sources
                              for r in [x for x in selected if x['source'] == source][:8]],
                selection='First 32 training IDs per source by SHA256(dflash-baseline-20261117:ID); next four warmups; first eight extended')


def prepare(project, preflight, output):
    report = json.loads((preflight/'summary.json').read_text())
    if sha(preflight/'prompts.jsonl') != report['index_sha256']:
        raise ValueError('Authenticated corpus index changed')
    with (preflight/'prompts.jsonl').open() as stream:
        dataset = select([json.loads(line) for line in stream])
    if dataset['population'] != {'HuggingFaceH4/ultrachat_200k':44000, 'openai/gsm8k':6000}:
        raise ValueError('Unexpected training inventory')
    bundle = Path(__file__).parent
    expected = json.loads((bundle/'target_files.json').read_text())
    target = project/'data/models/qwen3-8b'
    if json.loads((target/'pinned_revision.json').read_text()) != {
            'model_id':'Qwen/Qwen3-8B', 'revision':expected['revision']}:
        raise ValueError('Target revision changed')
    hashes = {}
    for item in expected['files']:
        path = target/item['rfilename']
        if path.stat().st_size != item['size']:
            raise ValueError('Target file size changed')
        actual = sha(path) if 'lfs' in item else hashlib.sha1(
            f'blob {item["size"]}\0'.encode()+path.read_bytes()).hexdigest()
        wanted = item['lfs']['sha256'] if 'lfs' in item else item['blobId']
        if actual != wanted:
            raise ValueError(f'Target hash changed: {path.name}')
        hashes[path.name] = actual
    draft = json.loads((bundle/'model_pin.json').read_text())
    for name, item in draft['files'].items():
        path = project/'data/models/qwen3-8b-dflash-b16'/name
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError(f'Draft hash changed: {name}')
    dataset.update(preflight_sha256=sha(preflight/'summary.json'),
                   prompt_index_sha256=report['index_sha256'], target_hashes=hashes,
                   target_revision=expected['revision'], draft_pin=draft)
    save(output/'inputs.json', dataset)
    save(output/'selection.json', {**{k:v for k,v in dataset.items() if k not in ('prompts','warmup')},
         'prompts':[{k:v for k,v in r.items() if k != 'prompt'} | {'prompt_tokens':len(r['prompt'])}
                    for r in dataset['prompts']]})
    return dataset
