"""Published Android block coordinates stay in original UTF-16 units."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import replay
from replay import read, each, sha, digest, check
from flow import normalize


def location(row, start, end):
    part = f"{row['paragraphId']}:u{start}-{end}"
    return dict(page=row['page'], block=row['paragraph'], start=start, end=end,
                sectionId=row['sectionId'], paragraphId=row['paragraphId'],
                sentenceStartId=part, sentenceEndId=part,
                paragraphSha256=sha(row['text'].encode()))


def passage(blocks, spans, key=None):
    chunks, ranges = [], []
    for p, b, x, y in spans:
        row = blocks[p, b]
        buf = row['text'].encode('utf-16-le')
        check(0 <= x < y <= len(buf)//2, "Geçersiz UTF-16 aralığı", p, b)
        original = buf[2*x:2*y].decode('utf-16-le')
        check(original.strip(), "Boş aralık")
        chunks.append(original)
        ranges.append(location(row, x, y))
    original = " ".join(chunks)
    return dict(id=key or ranges[0]['sentenceStartId'], original=original,
                working=normalize(original), ranges=ranges)


class Library:
    def __init__(self, data):
        self.data = Path(data)
        self.manifest = read(self.data/'manifest.json')
        self.files = {r['path']: r for r in self.manifest['files']}
        self.verified = {}
        self.books = read(self.verify('metadata/books.json'))['books']
        self.research = read(self.verify('metadata/research.json'))['books']
        self.eligible = read(self.verify('schema/eligible.json'))
        self.avail = {k for k in self.books if f'corpus/{k}.jsonl.gz' in self.files}
        self.reading, self.references = {}, defaultdict(list)

    def verify(self, path):
        if path not in self.verified:
            entry = self.files[path]
            f = self.data/path
            check(f.stat().st_size == entry['bytes'] and digest(f) == entry['sha256'],
                  'Dosya değişti', path)
            self.verified[path] = entry['sha256']
        return self.data/path

    def book_files(self, key):
        return [f'corpus/{key}.jsonl.gz', f'structure/{key}.json']

    def blocks(self, key):
        if key in self.reading:
            return self.reading[key]
        body, meta = map(self.verify, self.book_files(key))
        structure = read(meta)
        edition = self.books[key]['editionId']
        check(structure['editionId'] == edition, 'Baskı değişti', key)
        detail = {p['page']: p for p in structure['pages']}
        headings = {s['sectionId']: normalize(s['title']) for s in structure['sections']}
        pages = defaultdict(list)
        blocks = {}
        with gzip.open(body) as stream:
            for row in map(json.loads, stream):
                p, b = row['page'], row['paragraph']
                check(b == len(pages[p]) and row['paragraphId'] == f'{edition}:p{p}:b{b}',
                      'Paragraf kimliği', key, p, b)
                check(not row['sectionId'] or row['sectionId'] in headings, 'Başlık', key, p, b)
                blocks[p, b] = row
                pages[p].append(row['text'])
        for num, texts in pages.items():
            check(detail[num]['blocks'] == len(texts)
                  and detail[num]['sha256'] == sha('\n'.join(texts).encode()),
                  'Sayfa eşleşmedi', key, num)
        wanted = self.manifest.get('pages', {}).get(key, detail)
        empty = {p for p in wanted if detail[p]['blocks'] == 0 and detail[p]['sha256'] == sha(b'')}
        check(set(pages) == set(wanted)-empty, "Eksik sayfa", key)
        if len(self.reading) >= 2:
            del self.reading[next(iter(self.reading))]
        self.reading[key] = blocks, headings
        return blocks, headings

    def benchmark(self):
        for path in self.files:
            if path.startswith(('benchmark/', 'experiments/')) and path.endswith(('.json', '.jsonl')):
                self.verify(path)
        counts = replay.replay(self.data, vectors_again=True)
        samples = list(each(self.data/'benchmark/passages.jsonl'))
        texts = replay.texts(self.data, samples)
        self.vectors = replay.vectors(self.data, samples, texts)
        self.references.clear()
        for i, r in enumerate(samples):
            key = r['book'].split(':')[-1]
            self.references[key].append((r['ranges'], r['passage'], i))
        return counts

    def units(self, key, pages, level, matrix=None):
        blocks, headings = self.blocks(key)
        blocked = set(map(tuple, self.books[key].get('excludedBlocks', [])))
        result, skipped = [], []
        if matrix:
            selection = sorted(self.references[key])
            for spans, name, i in selection:
                check(all((p, b) not in blocked for p, b, x, y in spans), "Kısıtlı pasaj")
                part = passage(blocks, spans, name)
                part.update(index=i)
                result.append(part)
            return result, skipped
        for (p, b), row in blocks.items():
            if not pages[0] <= p <= pages[1]:
                continue
            text = row['text']
            if not text.strip():
                continue
            if row.get('note') or (p, b) in blocked:
                skipped.append(dict(paragraphId=row['paragraphId'],
                                    reason='note' if row.get('note') else 'excluded'))
                continue
            spans = row['sentences'] if level == "sentence" else []
            if not spans:
                spans = [(0, len(text.encode('utf-16-le'))//2)]
            for x, y in spans:
                r = passage(blocks, [(p, b, x, y)])
                r['heading'] = bool(r['working'] and r['working'] == headings.get(row['sectionId']))
                if any(c.isalnum() for c in r['working']):
                    result.append(r)
                else:
                    skipped.append(dict(paragraphId=row['paragraphId'], reason='non-text'))
        return result, skipped

    def anchors(self, pair):
        a, b = pair.split('_')
        def first(span):
            x = span[0]
            return x['page'], x['block'], x['start']
        for r in each(self.verify(f'existing_alignments/pairs/{pair}.jsonl')):
            if r['level'] not in ('section', 'subsection'):
                continue
            check(r['sourceEdition'] == self.books[a]['editionId'] and
                  r['targetEdition'] == self.books[b]['editionId'], 'Başlık baskısı', pair)
            yield (first(r['sourceRanges']), first(r['targetRanges']))

