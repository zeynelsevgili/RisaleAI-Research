"""Kaynak kimlikleri, UTF-16, tutarlı adaylar. Başlangıç dahil, bitiş hariç."""
import csv
import gzip
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

def normalize(word):
    # Asıl sözcükte değişiklik yok. Osmanlıca ve Arapça diyakritikler yalnız aramada açılır.
    value = unicodedata.normalize('NFKD', word.casefold().replace('ı','i'))
    return ''.join(ch for ch in value if ch.isalnum()).translate(str.maketrans('يىك','ییک'))

def utf16(text):
    return len(text.encode('utf-16-le'))//2

def cut(text, start, end):
    if not (0 <= start < end <= utf16(text)):
        raise ValueError('Metin sınırı')
    return text.encode('utf-16-le')[2*start:2*end].decode('utf-16-le')

def edition(common, book):
    with (common/'CORPUS_INVENTORY.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = [r for r in csv.DictReader(stream,delimiter=';') if r['bookId']==book]
    if len(rows)!=1:
        raise ValueError('Tekil baskı yok')
    return rows[0]

def corpus(common, ed, first, last):
    number = ed['bookId'].split(':')[-1]
    if not number.isdecimal() or not int(ed['first'])<=first<=last<=int(ed['last']):
        raise ValueError('Baskı sayfa sınırları')
    path = common/f'corpus/{number}.jsonl.gz'
    prefix = ed['editionId']
    if prefix!=f"e{number}-v{ed['revision']}-{ed['sha256'][:16]}":
        raise ValueError('Eski baskı kimliği')
    with gzip.open(path,'rt',encoding='utf8') as f:
        for row in map(json.loads,f):
            p,i = row['page'],row['paragraph']
            if not first<=p<=last:
                continue
            if row['paragraphId']!=f'{prefix}:p{p}:b{i}':
                raise ValueError('Paragraf kimliği değişti')
            for a,b in row['sentences']:
                s = cut(row['text'],a,b)
                for m in re.finditer(r'\S+',s):
                    if normalize(m[0]):
                        x = a+utf16(s[:m.start()])
                        yield (p,i,x,x+utf16(m[0]),a,b,row['sectionId'],m[0])

def make_row(track, ed, word, start, end, score, method):
    p,i,x,y,a,b,section,original = word
    if not 0<=start<end<=track['duration_ms'] or not math.isfinite(score) or not 0<=score<=1:
        raise ValueError('Zaman veya güven sınırı')
    if not a<=x<y<=b or not section or not section.startswith(ed['editionId']+':s'):
        raise ValueError('Bölüm veya aralık eksik')
    page = ed['editionId']+f':p{p}'
    block = page+f':b{i}'
    return dict(audio_id=track['audio_id'],book_id=ed['bookId'],edition_id=ed['editionId'],
        language=track['language'],narrator_id=track['narrator_id'],reader=track['reader'],section_id=section,
        page_id=page,paragraph_id=block,sentence_id=block+f':u{a}-{b}',word_id=block+f':w{x}-{y}',
        original_text=original,page=p,paragraph=i,start=x,end=y,sentence_start=a,sentence_end=b,
        start_ms=int(start),end_ms=int(end),duration_ms=track['duration_ms'],confidence=round(float(score),5),
        verification_status='candidate',audio_sha256=track['audio_sha256'],text_version=int(ed['revision']),
        text_sha256=ed['sha256'],method=method)

def anchors(words, speech):
    """voice.py bağlam eşiği + seyrek tam ikililerle pasaj arama + monoton düzenleme."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.fuzz import ratio
    src=[normalize(w[-1]) for w in words]
    heard=[normalize(v[0]) for v in speech]
    if len(heard)<3 or not src:
        return {}
    # Uzun eserde tüm matrisi döndürmeden önce benzersiz komşu ikililerden sınırla.
    if len(src)>max(4000,len(heard)*4):
        pairs={}
        for i,t in enumerate(zip(src,src[1:])):
            pairs[t]=i if t not in pairs else None
        hits=[(i,pairs[p]) for i,p in enumerate(zip(heard,heard[1:])) if pairs.get(p) is not None]
        if len(hits)<3:
            return {}
        from statistics import median
        shift=round(median(x-i for i,x in hits))
        margin=max(200,len(heard)//2)
        base=max(0,shift-margin)
        src=src[base:shift+len(heard)+margin]
    else:
        base=0
    links={}
    for op,a,b,c,d in Levenshtein.opcodes(src,heard):
        if op not in ('equal','replace') or b-a!=d-c:
            continue
        for t in range(b-a):
            similarity=ratio(src[a+t],heard[c+t])/100
            if similarity==1 or (similarity>=.75 and len(heard[c+t])>=5):
                links[a+t]=(c+t,similarity)
    result={}
    for j,(i,sim) in links.items():
        _,st,en,prob=speech[i]
        neighbors=[k for k in range(max(0,j-4),min(len(src),j+5)) if k!=j and k in links
                   and abs(links[k][0]-i-(k-j))<=1 and links[k][1]>.85]
        if (len(neighbors)<2 or not any(len(src[k])>=4 for k in neighbors)
                or prob<.35 or not 50<=en-st<=3100):
            continue
        score=.5*sim+.25*prob+.25*min(len(neighbors)/4,1)
        if score>=.79:
            result[base+j]=(i,score)
    return result

def summaries(rows):
    """İlk ve son gözlenen sözcük. Konuşulmayan aralık için sözcük oluşturulmaz."""
    for level in ('sentence','paragraph'):
        by_id=defaultdict(list)
        for row in rows:
            by_id[row['audio_id'],row[level+'_id']].append(row)
        for (aid,unit),group in by_id.items():
            yield dict(audio_id=aid,level=level,unit=unit,start_ms=group[0]['start_ms'],
                end_ms=group[-1]['end_ms'],observed_words=len(group),verification_status='partial',
                confidence=min(x['confidence'] for x in group))

def measure(rows, refs):
    values={(r['audio_id'],r['word_id'],r['audio_sha256'],r['text_sha256']):r for r in rows}
    errors=[]
    seen=set()
    for x in refs:
        key=(x['audio_id'],x['word_id'],x['audio_sha256'],x['text_sha256'])
        if key in seen or x.get('kind')!='independent-human' or not x.get('reviewer'):
            raise ValueError('Tekil, bağımsız insan referansı gerekir')
        seen.add(key)
        if key in values:
            errors.append(abs(values[key]['start_ms']-int(x['start_ms'])))
    errors.sort()
    n=len(errors)
    return dict(samples=len(seen),matched=n,missing=len(seen)-n,
        median_abs_start_ms=(errors[n//2]+errors[(n-1)//2])/2 if n else None,
        p95_abs_start_ms=errors[math.ceil(.95*n)-1] if n else None)
