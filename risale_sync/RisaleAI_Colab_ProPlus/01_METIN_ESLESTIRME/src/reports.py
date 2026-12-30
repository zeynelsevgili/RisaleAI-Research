"""Measure correctness only where a held-out, directed question exists."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import io
from replay import each
from vectors import atomic


def table(file, header, rows):
    buf = io.StringIO(newline='')
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(header)
    writer.writerows(rows)
    atomic(file, buf.getvalue().encode('utf-8-sig'))


def inventory(lib, out):
    rows = []
    for k, v in list(lib.books.items()) + list(lib.research.items()):
        rows.append([v['bookId'], v.get('editionId'), v['work'], v['lang'], v['title'],
                     v['sha256'], 'android' if v['bookId'] == lib.books.get(k, {}).get('bookId')
                     else 'research', int(k in lib.avail and v['bookId'] == lib.books[k]['bookId'])])
    table(out/'inventory.csv', ['bookId', 'edition', 'work', 'lang', 'title', 'sourceSha256',
                               'scope', 'localAndroidCorpus'], rows)


def metrics(n, right, wrong, missing):
    answered = right + wrong
    return [n, right, wrong, missing, round(right/answered, 6) if answered else None,
            round(answered/n, 6) if n else None, round(right/n, 6) if n else None]


def accuracy(lib, out, predictions=None, model=None, completed=None, strategy='flow'):
    # Gold is opened only here, after prediction.
    questions = {q['query']: q for q in each(lib.data/'benchmark/queries.jsonl')}
    answers = {r['query']: r for r in each(lib.data/'benchmark/answers.jsonl')}
    counts, errors = defaultdict(Counter), []
    def grade(qid, engine, method, pick):
        q, gold = questions[qid], answers[qid]
        result = 'missing' if pick is None else ('correct' if pick == gold['expected'] else 'wrong')
        a, b = [q[t+'Book'].split(':')[-1] for t in ('source', 'target')]
        left, right = lib.books[a]['lang'], lib.books[b]['lang']
        for level, first, second in [('book', a, b), ('language', left, right), ('all', '*', '*')]:
            counts[engine, method, level, first, second][result] += 1
        if result != 'correct':
            errors.append([engine, method, a, b, qid, pick, gold['expected'], result, gold['assessment']])
    if predictions is None:
        for p in each(lib.data/'experiments/predictions.jsonl'):
            for method, choice in p['choices'].items():
                grade(p['query'], p['model'], method, choice['passage'] if choice else None)
    else:
        for key, q in questions.items():
            a, b = [q[t+'Book'].split(':')[-1] for t in ('source', 'target')]
            pair = '_'.join(sorted([a, b], key=int))
            if pair in completed:
                grade(key, model, strategy, predictions.get((q['source'], q['targetBook'])))
    table(out/'accuracy.csv', ['model','method','scope','source','target','questions',
                               'correct','wrong','missing','precision','coverage','correctPerQuestion'],
          [[*k, *metrics(sum(c.values()), c['correct'], c['wrong'], c['missing'])]
           for k, c in sorted(counts.items())])
    table(out/'errors.csv', ['model','method','source','target','query','prediction',
                             'expected','result','assessment'], errors)
    return [dict(model=k[0], method=k[1], correct=c['correct'], wrong=c['wrong'],
                 missing=c['missing']) for k,c in counts.items() if k[2]=='all']


def coverage(lib, out, done):
    records, languages = [], defaultdict(Counter)
    for pair, (work, _, _, _, _) in lib.eligible.items():
        one, two = pair.split('_')
        item = done.get(pair)
        for side, (a, b) in enumerate(((one, two), (two, one))):
            lang = lib.books[a]['lang'], lib.books[b]['lang']
            key = [pair, work, a, b, *lang]
            c = languages[lang]
            c['eligible'] += 1
            if item is None:
                records.append(key + ['not_measured', None, None, None, None, None])
                continue
            total, linked, skipped = item['sides'][side]
            records.append(key + [item['scope'], total, linked, skipped,
                                  round(linked/total, 6) if total else None, item['queue']])
            c.update(dict(processed=1, units=total, linked=linked, skipped=skipped, queue=item['queue']))
    table(out/'coverage.csv',
          ['pair','work','source','target','sourceLang','targetLang','scope',
           'units','linked','excluded','candidateCoverage','reviewRows'], records)
    table(out/'languages.csv',
          ['sourceLang','targetLang','eligiblePairs','measuredPairs','units','linked',
           'excluded','candidateCoverage','reviewRows'],
          [[*k, c['eligible'], c['processed'], c['units'], c['linked'], c['skipped'],
            round(c['linked']/c['units'], 6) if c['units'] else None, c['queue']]
           for k,c in sorted(languages.items())])

