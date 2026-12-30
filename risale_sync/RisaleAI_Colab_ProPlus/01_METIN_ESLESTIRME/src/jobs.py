"""A task is one eligible book pair and one fixed model/configuration."""
from collections import Counter
import gzip
import json
import os

import numpy as np

from flow import bidirectional, divisions
from replay import check, digest, read
from vectors import save, stable


def rows(path):
    with gzip.open(path) as source:
        yield from map(json.loads, source)


def emit(stream, obj):
    stream.write((json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode())


def identity(lib, pair, scope, level, cfg, model):
    left, right = pair.split('_')
    refs = lib.book_files(left) + lib.book_files(right)
    if 'matrix' in model.spec:
        refs.extend(['benchmark/passages.jsonl', 'experiments/'+model.spec['matrix']+'.vectors.jsonl'])
    else:
        refs.append(f'existing_alignments/pairs/{pair}.jsonl')
    for name in refs:
        lib.verify(name)
    return stable([lib.books[left], lib.books[right], lib.eligible[pair],
                   {key:lib.verified[key] for key in refs}, scope, level, cfg, model.id])


def paths(folder, pair):
    return (folder/'pairs'/f'{pair}.jsonl.gz', folder/'review_queue'/f'{pair}.jsonl.gz',
            folder/'state'/f'{pair}.json')


def commit(path, queue, state, item):
    for file in (path, queue):
        os.replace(file.with_suffix('.part'), file)
    item.update(sha256=digest(path), queueSha256=digest(queue))
    save(state, item)
    return item


def valid(files, signature):
    path, queue, state = files
    if not all(f.exists() for f in files):
        return None
    item = read(state)
    if (item.get('input') == signature and item.get('sha256') == digest(path)
            and item.get('queueSha256') == digest(queue)):
        return item


def record(base, left, right, status):
    r = dict(base, **status)
    for side, members in [('source', left), ('target', right)]:
        r[side+'Passages'] = [x['id'] for x in members]
        r[side+'Ranges'] = [loc for x in members for loc in x['ranges']]
        r[side+'Pages'] = sorted({span['page'] for span in r[side+'Ranges']})
    if any(u.get('heading') for u in left+right):
        r['reasons'].append('heading')
        if len(left) == len(right) == 1 and left[0].get('heading') and right[0].get('heading'):
            r['level'] = 'section'
    r['kind'] = f"{len(left)}:{len(right)}"
    r['verification'] = 'unmatched' if not left or not right else 'candidate'
    r['unit'] = stable([r[s] for s in ('sourceEdition', 'targetEdition', 'level',
                                      'sourceRanges', 'targetRanges')])[:16]
    r['reviewKey'] = stable(r)
    return r


def compute(lib, pair, files, signature, scope, level, cfg, model):
    path, queue, state = files
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
    a, b = pair.split('_')
    work, p0, p1, q0, q1 = lib.eligible[pair]
    matrix = model.spec.get('matrix')
    base = dict(work=work, model=model.name, method=cfg['strategy'] + '-' + cfg['version'], modelFingerprint=stable(model.id),
                level=level)
    sides, units, vectors, skips = [], [], [], []
    for key, side, low, high in [(a, 'source', p0, p1), (b, 'target', q0, q1)]:
        pub = lib.books[key]
        check(pub['lang'] != '' and pub['editionId'], 'Baskı bilgisi eksik', key)
        base.update({side:pub['bookId'],side+'Lang':pub['lang'],side+'Edition':pub['editionId'],
                     side+'Sha256':pub['sha256'],side+'TextSha256':pub['textSha256'],
                     side+'CorpusSha256':lib.verified[lib.book_files(key)[0]]})
        if scope == 'pilot' and not matrix:
            first, last = cfg['pilot'][key]
            low, high = max(low, first), min(high, last)
        series, skipped = lib.units(key, (low, high), level, matrix)
        check(series, "Uygun metin yok", key, low, high)
        check(all(low <= r['page'] <= high for row in series for r in row['ranges']),
              "Kaynak sınırı dışında", pair)
        sides.append([len(series), 0, len(skipped)])
        skips.extend(skipped)
        units.append(series)
        if matrix:
            vectors.append(lib.vectors[matrix][[r['index'] for r in series]])
        else:
            vectors.append(model.encode([r['working'] for r in series]))
    cuts = divisions(*units, [] if matrix else lib.anchors(pair))
    counts, total, flagged = Counter(), 0, 0
    with gzip.open(path.with_suffix('.part'), 'wb', compresslevel=3) as data, \
         gzip.open(queue.with_suffix('.part'), 'wb', compresslevel=3) as review:
        for (i, j), (u, v) in zip(cuts, cuts[1:]):
            for (x, z, y, t), status in bidirectional(vectors[0][i:u], vectors[1][j:v],
                                                      cfg, model.spec['threshold']):
                left, right = units[0][i+x:i+z], units[1][j+y:j+t]
                item = record(base, left, right, status)
                counts[item['kind']] += 1
                emit(data, item)
                total += 1
                if left and right:
                    sides[0][1] += len(left)
                    sides[1][1] += len(right)
                if item['reasons']:
                    emit(review, {k:item[k] for k in ('unit','reviewKey','reasons','confidence')})
                    flagged += 1
        for omission in skips:
            emit(review, omission)
            flagged += 1
    return commit(path, queue, state, dict(pair=pair, input=signature, sides=sides, queue=flagged,
                  scope='benchmark' if matrix else scope, counts=counts, rows=total, windows=len(cuts)-1))


def collect_predictions(path, predictions):
    """Only exact 1-to-1 passage predictions can answer the retrieval benchmark."""
    for r in rows(path):
        if r['kind'] == '1:1':
            a, b = r['sourcePassages'][0], r['targetPassages'][0]
            predictions[a, r['target']] = b
            predictions[b, r['source']] = a

