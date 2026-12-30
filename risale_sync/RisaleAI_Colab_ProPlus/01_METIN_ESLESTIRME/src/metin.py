"""Run PILOT, FULL, RESUME, INCREMENTAL, REVIEW or EXPORT without Android tooling."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

from replay import read, check, each
from corpus import Library
from vectors import Model, disk, hardware, save, stable
import jobs
import reports

HOME = Path(__file__).resolve().parents[1]
SHARED = HOME.parent/'03_ORTAK_VERILER'
CONFIG = HOME/'configs/metin.json'


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices='PILOT FULL RESUME INCREMENTAL REVIEW EXPORT'.split(), default='PILOT')
    parser.add_argument('--model', choices='saved-e5 saved-mini hash e5 mini bge labse'.split())
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, default=HOME/'outputs')
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--level', choices=['paragraph','sentence'])
    parser.add_argument('--strategy', choices=['flow','chain-first'])
    parser.add_argument('--pair', action='append', help='162_286')
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--price-hour', type=float)
    parser.add_argument('--reranker', action='store_true')
    parser.add_argument('--approved', type=Path)
    parser.add_argument('--version', type=int)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--scope', choices=['pilot', 'full'])
    return parser.parse_args(argv)


def recipe(args, out):
    restore = args.mode in ('RESUME', 'INCREMENTAL', 'EXPORT', 'REVIEW')
    previous = read(out/'run.json') if restore else {}
    scope = args.scope or previous.get('scope') or ('full' if args.mode == 'FULL' else 'pilot')
    if args.mode in ('FULL', 'PILOT'):
        check(scope == args.mode.lower(), 'Kapsam ve mod çelişiyor')
    model = args.model or previous.get('model') or ('saved-e5' if scope == 'pilot' else 'e5')
    level = args.level or previous.get('level') or 'sentence'
    strategy = args.strategy or previous.get('strategy') or 'chain-first'
    selected = args.pair or previous.get('pair')
    if args.mode == 'RESUME':
        check([model, level, selected, scope] == [previous[k] for k in ('model','level','pair','scope')],
              'Farklı parametreler için INCREMENTAL kullanın')
    if model.startswith('saved-'):
        check(scope == 'pilot' and level == 'sentence',
              'Kayıtlı vektörler yalnızca pilot cümle deneyine aittir')
    if args.mode == 'RESUME':
        check(strategy == previous['strategy'], 'RESUME yöntem değişimini desteklemez')
    return dict(scope=scope, model=model, level=level, pair=selected, strategy=strategy)


def select(lib, cfg, spec):
    if spec['model'].startswith('saved-'):
        ordered = {tuple(sorted([q[s+'Book'].split(':')[-1] for s in ('source', 'target')], key=int))
                   for q in each(lib.data/'benchmark/queries.jsonl')}
        pairs = {'_'.join(p) for p in ordered}
    elif spec['scope'] == 'pilot':
        pairs = {p for p in lib.eligible if set(p.split('_')) <= set(cfg['pilot'])}
    else:
        check(lib.manifest.get('profile') == 'full' and lib.avail == set(lib.books),
              'FULL için ortak verilerin tamamı gerekiyor')
        pairs = set(lib.eligible)
    check(pairs and pairs <= set(lib.eligible), 'Eşleşmeye kapalı bir baskı var')
    if spec['pair']:
        check(set(spec['pair']) <= pairs, 'Bu seçim kullanılamıyor', spec['pair'])
        pairs = set(spec['pair'])
    return sorted(pairs, key=lambda p:tuple(map(int,p.split('_'))))


def progress(n, count, start, label):
    elapsed = time.monotonic()-start
    eta = elapsed*(count-n)/max(n, 1)
    bars = n*18//count
    print(f"[{'#'*bars}{'.'*(18-bars)}] {n}/{count} {label} • kalan ~{eta:.1f} sn", flush=True)


def main(argv=None):
    start = time.monotonic()
    args = arguments(argv)
    check(0 <= args.retries <= 5, 'Yeniden deneme 0 ile 5 arasında olmalı')
    check(args.price_hour is None or 0 <= args.price_hour < 1e9, 'Saat ücreti geçersiz')
    cfg = read(args.config)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    disk(out, cfg['diskMinimumMiB'])
    spec = recipe(args, out)
    scope, level, name = spec['scope'], spec['level'], spec['model']
    cfg['strategy'] = spec['strategy']
    folder = out/scope/name/level
    if spec['strategy'] == 'chain-first':
        folder = folder/'chain-first'
    data = args.data or (HOME/'data' if scope == 'pilot' else SHARED)
    lib = Library(data)
    reports.inventory(lib, out)
    if scope == 'pilot':
        counts = lib.benchmark()
        print('Önceki E5 zinciri', dict(counts['e5']['chain']), flush=True)
        reports.accuracy(lib, out/'baseline')
    pairs = select(lib, cfg, spec)
    hw = hardware()
    print('Donanım', hw, 'kitap çifti', len(pairs), 'model', name, flush=True)
    model = Model(name, cfg, out, args.allow_download, hw, lib.data)
    if args.mode in ('REVIEW', 'EXPORT'):
        from transfer import dispatch
        return dispatch(args, lib, cfg, model, spec, pairs, folder)
    save(out/'run.json', spec)
    save(folder/'model.json', model.id)
    failures, complete, predictions = {}, {}, {}
    reused, processed, begin = 0, set(), time.monotonic()
    for number, pair in enumerate(pairs, 1):
        files = jobs.paths(folder, pair)
        for attempt in range(args.retries+1):
            try:
                signature = jobs.identity(lib, pair, scope, level, cfg, model)
                item = jobs.valid(files, signature)
                if item is None:
                    disk(out, cfg['diskMinimumMiB'])
                    item = jobs.compute(lib, pair, files, signature, scope, level, cfg, model)
                else:
                    reused += 1
                if 'matrix' in model.spec:
                    jobs.collect_predictions(files[0], predictions)
                complete[pair] = item
                processed.update(pair.split('_'))
                break
            except Exception as exc:
                if attempt == args.retries:
                    failures[pair] = dict(error=type(exc).__name__, message=str(exc)[:300], tries=attempt+1)
                    save(folder/'quarantine.json', failures)
                else:
                    time.sleep(min(4, 2**attempt))
        progress(number, len(pairs), begin, pair + (' HATA' if pair in failures else ''))
    save(folder/'quarantine.json', failures)
    reports.coverage(lib, folder, complete)
    result = None
    if 'matrix' in model.spec:
        result = reports.accuracy(lib, folder, predictions, name, complete, spec['strategy'])
    wall = time.monotonic()-start
    gpu = model.seconds if hw['device'] == 'cuda' else 0.
    summary = dict(mode=args.mode, **spec, hardware=hw, requested=len(pairs), completed=len(complete),
                   failed=len(failures), reused=reused, books=len(processed), audio=0,
                   rows=sum(x['rows'] for x in complete.values()), review=sum(x['queue'] for x in complete.values()),
                   counts=dict(sum((Counter(x['counts']) for x in complete.values()), Counter())),
                   accuracy=result, batch=model.batch, cacheHits=model.hits, cacheMisses=model.misses,
                   seconds=round(wall,3), inferenceSeconds=round(model.seconds,3),
                   gpuInferenceWallSeconds=round(gpu,3), oomReductions=model.oom,
                   estimatedSessionCost=None if args.price_hour is None else args.price_hour*wall/3600)
    save(folder/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    check(not failures, 'Eksik çiftler var. quarantine.json ve RESUME ile devam edin')
    return summary


if __name__ == '__main__':
    main()

