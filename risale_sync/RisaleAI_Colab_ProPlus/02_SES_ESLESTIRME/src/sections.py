"""Yalnız başlıklardan sayfa önerisi çıkarır. Bunlar kullanım izni veya onay sayılmaz."""
from pathlib import Path
import csv
import json
import re
from words import normalize

TR=('birinci ikinci üçüncü dördüncü beşinci altıncı yedinci sekizinci dokuzuncu onuncu').split()
DE=('erst zweit dritt viert fünft sechst siebt acht neunt zehnt elft zwölft dreizehnt vierzehnt '
    'fünfzehnt sechzehnt siebzehnt achtzehnt neunzehnt zwanzigst').split()
EN=('first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth '
    'fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth').split()

def ordinal(n,lang):
    if lang=='tr':
        return TR[n-1] if n<=10 else ('on' if n<20 else 'yirmi' if n<30 else 'otuz')+(
            TR[n%10-1] if n%10 else 'nci' if n==20 else 'uncu')
    if lang=='en':
        return EN[n-1] if n<=20 else 'thirtieth' if n==30 else ('twenty' if n<30 else 'thirty')+EN[n%10-1]
    return DE[n-1] if n<=20 else 'dreißigst' if n==30 else (
        ('ein zwei drei vier fünf sechs sieben acht neun').split()[n%10-1]+'und'+
        ('zwanzigst' if n<30 else 'dreißigst'))

def candidate(t):
    lang=t['language']
    if lang=='tr':
        names={'soz':('162','söz'),'mektup':('163','mektub'),'mektub':('163','mektub'),
               'lema':('164','lema'),'sua':('165','şua')}
        title=re.sub(r'^\s*\d+\s*[-–]\s*','',t['title'])
    elif lang=='de':
        names={'wort':('risaleoku:272','es wort'),'brief':('risaleoku:273','er brief'),
               'blitz':('risaleoku:274','er blitz'),'strahl':('risaleoku:654','er strahl')}
        title=t['title']
    elif lang=='en':
        names={'word':('risaleoku:286','word')}
        title=t['title']
    else:
        return
    m=re.match(r"(\d{1,2})\s*\.\s*([\w'’]+)",title)
    if m and 1<=int(m[1])<=33 and normalize(m[2]) in names:
        book,kind=names[normalize(m[2])]
        if not t['book_id'] or book==t['book_id']:
            return book,normalize(('the' if lang=='en' else '')+ordinal(int(m[1]),lang)+kind)

def suggest(tracks,common):
    structures={}
    for t in tracks:
        hint=candidate(t)
        if not hint:
            continue
        book,title=hint
        if book not in structures:
            path=common/f"structure/{book.split(':')[-1]}.json"
            structures[book]=json.loads(path.read_text('utf8'))
        meta=structures[book]
        selected=[s for s in meta['sections'] if s['depth']<=1 and normalize(s['title'])==title]
        if len(selected)==1:
            s=selected[0]
            yield dict(audio_id=t['audio_id'],book_id=book,edition_id=meta['editionId'],title=t['title'],
                       section_id=s['sectionId'],section_title=s['title'],page=s['page'],status='title-hint')

if __name__=='__main__':
    base=Path(__file__).resolve().parents[1]
    tracks=map(json.loads,(base/'manifests/audio.jsonl').read_text('utf8').splitlines())
    rows=list(suggest(tracks,base.parent/'03_ORTAK_VERILER'))
    with (base/'manifests/section_hints.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(len(rows))
