"""Review jobs and generate unsigned, source-bound RAIP bodies, never a signature."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
import gzip
import os

import jobs
from replay import check, digest, each, sha, read
from vectors import Model, atomic, save, stable, disk
import validate_alignment_package as raip


def current(lib, pair, cfg, model, spec, folder):
    files = jobs.paths(folder, pair)
    sig = jobs.identity(lib, pair, spec['scope'], spec['level'], cfg, model)
    check(jobs.valid(files, sig), "Güncel ve eksiksiz iş bulunamadı", pair)
    return files[0]


def extract(blocks, ranges):
    chunks = []
    for span in ranges:
        text = blocks[span['page'], span['block']]['text']
        check(sha(text.encode()) == span['paragraphSha256'], "İnceleme kaynağı değişmiş")
        chunks.append(text.encode('utf-16-le')[2*span['start']:2*span['end']].decode('utf-16-le'))
    return ' '.join(chunks)


def rerank(scoring, lib, pair, records):
    blocks = [lib.blocks(k)[0] for k in pair.split('_')]
    batches, links = [], []
    for r in records:
        if r['verification'] != 'candidate':
            continue
        x, y = [extract(b, r[k+'Ranges']) for b,k in zip(blocks, ('source','target'))]
        batches.extend([(x, y), (y, x)])
        links.append(r)
    if not batches:
        return
    results = scoring.infer(batches)
    for r, f, b in zip(links, results[::2], results[1::2]):
        r['rerank'] = dict(forward=float(f), backward=float(b), bottleneck=float(min(f,b)),
                           model=stable(scoring.id))


def review(args, lib, cfg, model, spec, pairs, folder):
    other = 'flow' if spec['strategy'] == 'chain-first' else 'chain-first'
    variant = dict(cfg, strategy=other, band=2*cfg['band'])
    scoring = Model('rerank', cfg, model.out, args.allow_download, model.hw, lib.data) if args.reranker else None
    dest = folder/('review-rerank' if scoring else 'review')
    dest.mkdir(exist_ok=True, parents=True)
    if scoring:
        save(dest/'model.json', scoring.id)
    counts = Counter()
    for i, pair in enumerate(pairs, 1):
        base = current(lib, pair, cfg, model, spec, folder)
        queue = [r for r in jobs.rows(base) if r['reasons']]
        counts['pairs'] += 1
        if not queue:
            continue
        signature = jobs.identity(lib, pair, spec['scope'], spec['level'], variant, model)
        files = jobs.paths(dest/'alternative', pair)
        if not jobs.valid(files, signature):
            disk(folder, cfg['diskMinimumMiB'])
            jobs.compute(lib, pair, files, signature, spec['scope'], spec['level'], variant, model)
        alternatives = {r['unit']: r['confidence'] for r in jobs.rows(files[0])}
        if scoring:
            rerank(scoring, lib, pair, queue)
        new = dest/f'{pair}.jsonl.gz'
        with gzip.open(new.with_suffix('.part'), 'wb') as stream:
            for row in queue:
                match = row['unit'] in alternatives
                counts['sameCoordinates' if match else 'changedCoordinates'] += 1
                row['review'] = dict(strategy=other, sameCoordinates=match,
                                     confidence=alternatives.get(row['unit']), humanReviewRequired=True)
                jobs.emit(stream, row)
        os.replace(new.with_suffix('.part'), new)
        print(f'İnceleme {i}/{len(pairs)} {pair}', flush=True)
    if scoring:
        counts['rerankInferenceSeconds'] = round(scoring.seconds, 3)
    save(dest/'summary.json', dict(counts))
    print(dict(counts))
    return dict(counts)


def approvals(path):
    selected = defaultdict(dict)
    for item in each(path):
        check(set(item) == {'pair','reviewKey','decision','reference'}, 'Karar alanları')
        if item['decision'] == 'reject':
            continue
        check(item['decision'] == 'approve' and raip.SLUG.fullmatch(item['reference']),
              "İnceleme kararı veya belge kimliği")
        key = item['reviewKey']
        check(re.fullmatch('[0-9a-f]{64}', key) and key not in selected[item['pair']],
              'Onay anahtarı geçersiz veya yinelenmiş')
        selected[item['pair']][key] = item['reference']
    check(selected, 'Onaylanmış satır yok')
    return selected


def approved_row(r, reference):
    check(r['verification'] == 'candidate' and r['sourceRanges'] and r['targetRanges'],
          'Boş eşleşme yayımlanamaz')
    check(r['reviewKey'] == stable({k:v for k,v in r.items() if k != 'reviewKey'}), 'Aday değişmiş')
    fields = 'work source target level unit sourceRanges targetRanges'.split()
    row = {key:r[key] for key in fields}
    row.update(verification='reviewed', reference=reference,
               kind=f"{len(r['sourceRanges'])}:{len(r['targetRanges'])}",
               model=f"{r['model']}-{r['method']}-{r['modelFingerprint'][:12]}", score=r['confidence'])
    return row


def export(args, lib, cfg, model, spec, pairs, folder):
    dest = model.out/'export'
    if not args.approved:
        # The only implicit export is the *existing* reviewed contract sample.
        body = lib.verify('examples/v2.jsonl').read_bytes()
        header = raip.validate_body(body, lib.data)
        atomic(dest/'demo-v2.jsonl', body)
        print('Yalnız mevcut sözleşme örneği', header['count'])
        return {'demo':header['count']}
    check(args.version is not None and args.version > 0, "Pozitif --version gerekli")
    selected = approvals(args.approved)
    check(set(selected) <= set(pairs), 'Karar bu çalışmaya ait değil')
    entries = []
    for pair, keys in selected.items():
        source = current(lib, pair, cfg, model, spec, folder)
        reviewed = [approved_row(r, keys[r['reviewKey']]) for r in jobs.rows(source)
                    if r['reviewKey'] in keys]
        check(len(reviewed) == len(keys), "Onay güncel adaya bağlanamadı", pair)
        for i in range(0, len(reviewed), 20000):
            block = reviewed[i:i+20000]
            identifier = f'text-{pair}-{1+i//20000}'
            payload = b''.join(map(raip.raw, block))
            editions = [raip.declaration(lib.books[k]) for k in pair.split('_')]
            body = raip.raw(dict(schema=1, packageId=identifier, version=args.version, count=len(block),
                                 sha256=sha(payload), editions=editions)) + payload
            raip.validate_body(body, lib.data)
            name = f'{identifier}-v{args.version}.jsonl'
            file = dest/name
            check(not file.exists() or digest(file) == sha(body), 'Bu sürüm kullanılmış', name)
            atomic(file, body)
            entries.append(dict(path=name, sha256=sha(body), count=len(block), jobSha256=digest(source)))
    result = dict(createdUtc=datetime.now(timezone.utc).isoformat(), method=spec,
                  reviewSha256=digest(args.approved), signed=False, entries=entries)
    save(dest/f"reviewed-v{args.version}-{result['reviewSha256'][:12]}.json", result)
    print('İmzasız, onaylı dosya sayısı', len(entries))
    return result


def dispatch(args, lib, cfg, model, spec, pairs, folder):
    fn = review if args.mode == 'REVIEW' else export
    return fn(args, lib, cfg, model, spec, pairs, folder)

