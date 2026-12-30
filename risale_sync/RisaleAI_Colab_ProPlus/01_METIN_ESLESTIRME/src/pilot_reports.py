"""Publish the measured local pilot and package it without local models or private keys."""
from pathlib import Path
import csv
import json
import sys
import shutil
import zipfile
import hashlib
from replay import each, read, digest, check
from jobs import rows
from reports import table

HERE = Path(__file__).resolve().parents[1]
REPORTS = HERE.parent/'05_RAPORLAR'
OUT = HERE/'outputs'


def publish():
    root = OUT/'pilot'
    choices = [root/model/'sentence'/extra for model in ('saved-e5','saved-mini')
               for extra in ('chain-first','')]
    answers = [OUT/'baseline', *choices]
    single, general, incorrect = [], [], []
    for source in answers:
        with (source/'accuracy.csv').open(encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            header = next(reader)
            for entry in reader:
                general.append(entry)
                if entry[2]=='all':
                    single.append(entry)
        with (source/'errors.csv').open(encoding='utf-8-sig') as f:
            reader = csv.reader(f)
            error_head = next(reader)
            incorrect.extend(reader)
    table(REPORTS/'accuracy/METIN_SORULAR.csv', header, general)
    table(REPORTS/'benchmarks/METIN_YONTEMLER.csv', header, single)
    table(REPORTS/'review_queue/METIN_SORU_HATALARI.csv', error_head, incorrect)
    best = choices[0]
    selected = []
    for path in sorted((best/'review').glob('*.jsonl.gz')):
        for r in rows(path):
            selected.append([path.name.split('.')[0], r['unit'], r['reviewKey'], r['kind'],
                             r['confidence'], r['review']['sameCoordinates'], '|'.join(r['reasons'])])
    table(REPORTS/'review_queue/METIN_ADAYLARI.csv',
          ['pair','unit','reviewKey','kind','confidence','stable','reasons'], selected)
    for file, name in [('coverage','BASKILAR'),('languages','DILLER')]:
        target = REPORTS/f'coverage/METIN_{name}.csv'
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(best/(file+'.csv'),target)
    stats = []
    for path in [*choices, root/'hash'/'sentence']:
        r = read(path/'summary.json')
        check(r['failed']==0 and r['completed']==r['requested'], 'Missing jobs', path)
        stats.append(r)
    (HERE/'pilot'/'measurements.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print('Compared methods',len(single),'review',len(selected))


def package(dest):
    # Only package these known local measurements. No Drive paths, user runs or model caches.
    includes = {'README_TR.md','requirements.txt','RisaleAI_Text_Alignment.ipynb'}
    files = []
    for file in HERE.rglob('*'):
        if not file.is_file() or file.is_symlink():
            continue
        key = file.relative_to(HERE)
        if len(key.parts)==1 and key.name not in includes:
            continue
        if len(key.parts)>1 and key.parts[0] not in ('src','tests','configs','data','pilot','outputs'):
            continue
        if any(v in key.parts for v in ['__pycache__','models','vectors','notebook','alternative','review-rerank']):
            continue
        if key.parts[:2] == ('outputs','export') and key.name != 'demo-v2.jsonl':
            continue
        if key.parts[0]=='outputs' and key.parts[1] not in ('baseline','export','pilot','inventory.csv','run.json'):
            continue
        if key.parts[0]=='tests' and len(key.parts)>2:
            continue
        if file.suffix not in ('.py','.csv','.md','.txt','.ipynb','.jsonl','.json','.gz'):
            continue
        files.append(file)
    files.extend(f for f in REPORTS.rglob('METIN_*') if f.is_file() and f.suffix in ('.csv','.md'))
    dest.parent.mkdir(exist_ok=True, parents=True)
    temp = dest.with_suffix('.partial')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(HERE.parents[1]).as_posix())
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None, "ZIP CRC")
        for f in files:
            name = f.relative_to(HERE.parents[1]).as_posix()
            raw = z.read(name)
            check(hashlib.sha256(raw).hexdigest()==digest(f), 'ZIP SHA', name)
            check((b'PRIVATE' + b' KEY-----') not in raw, 'Key material', name)
    temp.replace(dest)
    print(dest.name,len(files),dest.stat().st_size,digest(dest))


if __name__ == '__main__':
    publish()
    if len(sys.argv) > 1:
        package(Path(sys.argv[1]))

