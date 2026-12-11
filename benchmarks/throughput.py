#!/usr/bin/env python3
"""Warmed CPU throughput, exact-ID parity and explicit workload provenance."""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LANGUAGES = json.loads((HERE / 'languages.json').read_text())
SUPPORTED = {r['code'] for r in LANGUAGES}

def load_rows(path, split='dev'):
    if path is None:
        return [dict(r, text=t, split='dev', id=i) for i, (r, t) in enumerate(zip(LANGUAGES, [
            'এইখন এখন সুন্দৰ ঠাই।', 'এটি একটি সুন্দর জায়গা।', 'बेयो मोनसे मोजां जायगा।',
            'एह् इक सुन्दर थाह्र ऐ।', 'This is a beautiful place with a long history.',
            'ही एक सुंदर सुवात आसा.', 'આ એક સુંદર સ્થળ છે.', 'यह एक सुंदर स्थान है।',
            'ಇದು ಒಂದು ಸುಂದರ ಸ್ಥಳ.', 'یہِ چھُ اَکھ خوبصورت جاے۔', 'ई एक सुन्दर स्थान अछि।',
            'ഇതൊരു മനോഹരമായ സ്ഥലമാണ്.', 'हे एक सुंदर ठिकाण आहे.', 'ꯃꯁꯤ ꯑꯐꯕ ꯃꯐꯝ ꯑꯃꯅꯤ꯫',
            'यो एउटा सुन्दर ठाउँ हो।', 'ଏହା ଏକ ସୁନ୍ଦର ସ୍ଥାନ।', 'ਇਹ ਇੱਕ ਸੁੰਦਰ ਥਾਂ ਹੈ।',
            'इदं सुन्दरं स्थानम् अस्ति।', 'ᱱᱚᱣᱟ ᱢᱤᱫ ᱥᱩᱱᱫᱚᱨ ᱡᱟᱭᱜᱟ ᱠᱟᱱᱟ᱾', 'هي هڪ خوبصورت جڳهه آهي.',
            'இது ஒரு அழகான இடம்.', 'ఇది ఒక అందమైన ప్రదేశం.', 'یہ ایک خوبصورت جگہ ہے۔']))]
    opener = gzip.open if str(path).endswith('.gz') else open
    rows = []
    with opener(path, 'rt', encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get('split', 'dev') != split:
                continue
            if row.get('code') not in SUPPORTED:
                raise ValueError(f'unsupported language code on line {number}: {row.get("code")!r}')
            if not isinstance(row.get('text'), str):
                raise ValueError(f'text must be a string on line {number}')
            rows.append(row)
    if not rows:
        raise ValueError(f'no rows in split {split!r}')
    return rows

def digest_texts(texts):
    h = hashlib.sha256()
    for text in texts:
        raw = text.encode('utf-8'); h.update(len(raw).to_bytes(8, 'little')); h.update(raw)
    return h.hexdigest()

def digest_ids(batch):
    h = hashlib.sha256()
    for ids in batch:
        h.update(len(ids).to_bytes(8, 'little'))
        for token in ids:
            h.update(token.to_bytes(4, 'little'))
    return h.hexdigest()

def workloads(rows, profile, batch_size, length):
    if profile == 'sentence':
        for code in sorted({r['code'] for r in rows}):
            texts = [r['text'] for r in rows if r['code'] == code]
            yield dict(label=code, length_chars=None, batch_size=batch_size, texts=texts)
    else:
        groups = {code: [r['text'] for r in rows if r['code'] == code] for code in sorted({r['code'] for r in rows})}
        mixed = '\n'.join(groups[code][i] for i in range(5) for code in groups if i < len(groups[code]))
        if not mixed:
            raise ValueError('a throughput workload needs nonempty input text')
        for chars in ([64, 256, 1024, 4096, 16384] if profile == 'matrix' else [length]):
            for size in ([1, 8, 32, 128] if profile == 'matrix' else [batch_size]):
                texts = []
                for i in range(size):
                    j = i % len(mixed); rotated = mixed[j:] + mixed[:j]
                    texts.append((rotated * (chars // len(rotated) + 1))[:chars])
                yield dict(label=f'mixed-{chars}-batch-{size}', length_chars=chars, batch_size=size, texts=texts)

def trials(fn, repetitions, seconds):
    fn()  # Warm lazy tables and native engines outside the timing window.
    start = time.perf_counter(); fn(); elapsed = time.perf_counter() - start
    inner = max(1, min(10000, int(seconds / max(elapsed, 1e-9))))
    observations = []
    for _ in range(repetitions):
        enabled = gc.isenabled(); gc.disable()
        try:
            start = time.perf_counter_ns()
            for _ in range(inner):
                fn()
            total = (time.perf_counter_ns() - start) / 1e9
        finally:
            if enabled:
                gc.enable()
        observations.append(total)
    return {'inner_iterations': inner, 'total_trial_seconds': observations,
            'seconds_per_pass': [x / inner for x in observations]}

def worker(args):
    if args.cpus:
        if not hasattr(os, 'sched_setaffinity'):
            raise RuntimeError('--cpus requires Linux CPU affinity support')
        os.sched_setaffinity(0, set(map(int, args.cpus.split(','))))
    if args.mode == 'python' and args.reference_source:
        base = Path(args.reference_source).resolve() / 'indic_shift'
        spec = importlib.util.spec_from_file_location('indic_shift_benchmark_reference', base / '__init__.py', submodule_search_locations=[str(base)])
        module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    else:
        import indic_shift as module
    tok = module.load(args.size)
    backend = getattr(tok, 'backend', 'python'); bpe = getattr(tok, 'bpe_backend', 'tokenizers')
    if args.mode == 'native' and (backend, bpe) != ('native', 'tiktoken'):
        raise RuntimeError(f'expected native+tiktoken, got {backend}+{bpe}; install the patched package and ./native')
    rows = load_rows(args.input, args.split); results = []
    for case in workloads(rows, args.profile, args.batch_size, args.length):
        texts = case.pop('texts'); bs = case['batch_size']
        batches = [texts[i:i + bs] for i in range(0, len(texts), bs)]
        ids = [tok.encode_batch(batch) for batch in batches]
        decoded = [s for batch in ids for s in tok.decode_batch(batch)]
        if decoded != texts:
            raise AssertionError(f'round-trip failure: {case["label"]}')
        enc = trials(lambda: [tok.encode_batch(batch) for batch in batches], args.trials, args.min_trial_seconds)
        dec = trials(lambda: [tok.decode_batch(batch) for batch in ids], args.trials, args.min_trial_seconds)
        count = sum(len(s.encode('utf-8')) for s in texts); flat = [i for batch in ids for i in batch]
        results.append({**case, 'documents': len(texts), 'input_bytes': count, 'input_sha256': digest_texts(texts),
                        'ids_sha256': digest_ids(flat), 'tokens': sum(map(len, flat)), 'roundtrip_failures': 0,
                        'encode_mib_s': count / 2**20 / statistics.median(enc['seconds_per_pass']),
                        'decode_mib_s': count / 2**20 / statistics.median(dec['seconds_per_pass']),
                        'encode': enc, 'decode': dec})
    return {'mode': args.mode, 'size': args.size, 'backend': backend, 'bpe_backend': bpe,
            'python': sys.version, 'platform': platform.platform(), 'cpu': platform.processor(),
            'affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'threads': args.threads, 'environment': {k: os.environ.get(k) for k in ['TOKENIZERS_PARALLELISM', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS']},
            'profile': args.profile, 'source': str(args.input.resolve()) if args.input else 'synthetic 23-language smoke fixture; not FLORES+',
            'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest() if args.input else None,
            'loaded_rows': len(rows), 'languages': sorted({r['code'] for r in rows}),
            'cases': results}

def compare(results):
    gains = []
    for optimized in [r for r in results if r['mode'] == 'native']:
        reference = next((r for r in results if r['mode'] == 'python' and r['size'] == optimized['size']), None)
        if reference is None:
            continue
        assert len(reference['cases']) == len(optimized['cases'])
        for a, b in zip(reference['cases'], optimized['cases']):
            for key in ['label', 'input_sha256', 'ids_sha256', 'tokens', 'documents', 'input_bytes']:
                if a[key] != b[key]:
                    raise AssertionError(f'original/native mismatch: {key} in {a["label"]}')
            gains.append({'size': optimized['size'], 'label': a['label'],
                          'encode_speedup': b['encode_mib_s'] / a['encode_mib_s'],
                          'decode_speedup': b['decode_mib_s'] / a['decode_mib_s']})
    return gains

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='JSONL[.gz] with code,text and optional split; omit for clearly labeled synthetic smoke data')
    p.add_argument('--split', default='dev')
    p.add_argument('--profile', choices=['sentence', 'throughput', 'matrix'], default='throughput')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--length', type=int, default=4096, help='Unicode characters per document for throughput profile')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--cpus', help='Linux CPU affinity list, e.g. 2,3,4,5; use one CPU with --threads 1 for matched single-core results')
    p.add_argument('--trials', type=int, default=7)
    p.add_argument('--min-trial-seconds', type=float, default=0.15)
    p.add_argument('--size', choices=['131k', '262k'], default='262k')
    p.add_argument('--compare-python', action='store_true', help='paired fresh-process Python/HF comparison; exact ID hashes must match')
    p.add_argument('--reference-source', type=Path, help='optional pinned upstream repo/src; otherwise Python path of patched package')
    p.add_argument('--output', type=Path, default=Path('runs/throughput.json'))
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--mode', choices=['python', 'native'], default='native', help=argparse.SUPPRESS)
    return p

def main():
    args = parser().parse_args()
    if args.threads > 32:
        raise SystemExit('threads must be at most 32, matching the native worker cap')
    if min(args.batch_size, args.length, args.threads, args.trials) < 1 or args.min_trial_seconds <= 0:
        raise SystemExit('batch size, length, threads, trials and minimum trial duration must be positive')
    if args.worker:
        print(json.dumps(worker(args))); return
    results = []
    for mode in (['python', 'native'] if args.compare_python else ['native']):
        env = os.environ.copy(); env['TOKENIZERS_PARALLELISM'] = 'true' if args.threads > 1 else 'false'
        env['RAYON_NUM_THREADS'] = str(args.threads); env['OMP_NUM_THREADS'] = str(args.threads)
        env.pop('INDIC_SHIFT_BPE_BACKEND', None)
        if mode == 'python':
            env['INDIC_SHIFT_DISABLE_NATIVE'] = '1'
        else:
            env.pop('INDIC_SHIFT_DISABLE_NATIVE', None)
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker', '--mode', mode]
        results.append(json.loads(subprocess.check_output(command, env=env, text=True)))
    output = {'schema_version': 1, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'results': results, 'paired_speedups': compare(results),
              'interpretation': 'Median warmed throughput; every trial retained. Synthetic/large-batch scores are distinct from FLORES+ sentence macro results.'}
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(json.dumps(output, indent=2) + '\n')
    print('mode      size  workload                      encode MiB/s  decode MiB/s')
    for r in results:
        for x in r['cases']:
            print(f'{r["mode"]:9} {r["size"]:5} {x["label"]:29} {x["encode_mib_s"]:12.2f} {x["decode_mib_s"]:13.2f}')
    print(f'Raw observations and parity hashes: {args.output}')

if __name__ == '__main__':
    main()
