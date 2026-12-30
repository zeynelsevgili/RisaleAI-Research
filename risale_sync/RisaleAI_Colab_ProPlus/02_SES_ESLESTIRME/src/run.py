"""Tek kayıtlık işlem, güvenli yeniden başlatma ve sözcük denetimi."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from tqdm.auto import tqdm

from engine import REV,METHOD,hardware,model_for,decode,infer
from words import corpus,edition,make_row,measure,summaries
from transport import atomic,digest,fetch,verify_heads

BASE=Path(__file__).resolve().parents[1]
MODES=['PILOT','FULL','RESUME','INCREMENTAL','REVIEW','EXPORT']
KEYS=['audio_id','word_id','audio_sha256','text_sha256']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def lines(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(l) for l in f if l.strip()]

def emit(path,rows):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='utf8',newline='\n') as fp:
        for x in rows:
            fp.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(tmp,path)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()

def inventory(common):
    path=BASE/'manifests/audio.jsonl'
    tracks=lines(path)
    lock=read(BASE/'manifests/source.lock.json')
    if digest(path)!=lock['inventory'] or len(tracks)!=lock['count']:
        raise ValueError('Katalog özeti değişti')
    by_id={t['audio_id']:t for t in tracks}
    if len(by_id)!=len(tracks) or len({t['url'] for t in tracks})!=len(tracks):
        raise ValueError('Tekrarlanan ses adresi veya kimliği')
    if common:
        for name,h in lock['catalog'].items():
            if digest(common/'catalog'/name)!=h:
                raise ValueError('Katalog değişmiş '+name)
            for x in read(common/'catalog'/name)['audio']:
                t=by_id[x['id']]
                if t['url']!=x['url'] or t['language']!=x['language']:
                    raise ValueError('Katalog eşleşmiyor')
    return by_id

def selection(track,job,common,cloud):
    if job.get('authorized') is not True or (cloud and job.get('cloud_authorized') is not True):
        raise PermissionError('Ses ve metin işleme/kullanım izni gerekiyor')
    if job.get('audio_id')!=track['audio_id']:
        raise ValueError('Ses kimliği')
    book=job.get('book_id') or track['book_id']
    ed=edition(common,book)
    name='corpus/'+book.split(':')[-1]+'.jsonl.gz'
    locked=read(BASE/'manifests/source.lock.json')['corpus']
    if digest(common/name)!=locked[name] or digest(common/'CORPUS_INVENTORY.csv')!=locked['CORPUS_INVENTORY.csv']:
        raise ValueError('Metin dışa aktarımı değişti')
    if ed['lang']!=track['language'] or ed['editionId']!=(job.get('edition_id') or track['edition_id']):
        raise ValueError('Dil veya baskı farklı')
    if track['mapping']=='existing-partial' and track['edition_id']!=ed['editionId']:
        raise ValueError('Bilinen kayıtla baskı uyuşmadı')
    expected=job.get('audio_sha256') or track['audio_sha256']
    if not re.fullmatch('[a-f0-9]{64}',expected) or track['audio_sha256'] and expected!=track['audio_sha256']:
        raise ValueError('Güvenilir ses özeti gerekli')
    first=job.get('first') or track['first'] or int(ed['first'])
    last=job.get('last') or track['last'] or int(ed['last'])
    if not (type(first)==type(last)==int and int(ed['first'])<=first<=last<=int(ed['last'])):
        raise ValueError('Sayfa aralığı')
    offset=job.get('offset_ms',0)
    if type(offset)!=int or abs(offset)>1000 or offset and not job.get('calibration'):
        raise ValueError('Ölçülmüş zaman telafisi gerekli')
    return dict(track,book_id=book,edition_id=ed['editionId'],first=first,last=last,audio_sha256=expected,
                text_sha256=ed['sha256'],text_version=int(ed['revision'])),ed

def check(rows,t,ed,words):
    lookup={(w[0],w[1],w[2],w[3]):(index,w) for index,w in enumerate(words)}
    last=-1
    end=0
    for r in rows:
        idx,w=lookup[r['page'],r['paragraph'],r['start'],r['end']]
        if idx<=last or r['start_ms']<end or r!=make_row(t,ed,w,r['start_ms'],r['end_ms'],r['confidence'],METHOD):
            raise ValueError('Değiştirilmiş metin, zaman, durum veya kimlik')
        last,end=idx,r['end_ms']

def approvals(rows,decisions):
    known={fingerprint(x):x for x in rows}
    accepted={}
    for x in decisions:
        key=x['candidate_sha256']
        if key not in known or key in accepted or x.get('decision') not in ('accept','reject') or not x.get('reviewer','').strip():
            raise ValueError('Tekil ve geçerli inceleme kararı gerekli')
        accepted[key]=x['decision']
    for row in rows:
        choice=accepted.get(fingerprint(row))
        if choice=='accept':
            yield dict(row,verification_status='reviewed')
        elif choice!='reject':
            yield row

def replay(common,tracks):
    rows=[]
    details=[]
    lock=read(BASE/'manifests/source.lock.json')
    paths={p.name for p in (BASE/'pilot').glob('*.json*')}
    if paths!=set(lock['pilot']) or any(digest(BASE/'pilot'/p)!=h for p,h in lock['pilot'].items()):
        raise ValueError('Pilot özeti değişmiş')
    for path in sorted((BASE/'pilot').glob('????????????????????.json')):
        meta=read(path)
        t=tracks[meta['audio_id']]
        if meta['audio_sha256']!=t['audio_sha256'] or meta['method']!=METHOD:
            raise ValueError('Pilot kaydı değişti')
        sample=lines(path.with_suffix('.jsonl'))
        if not sample or len(sample)!=meta['candidate_count']:
            raise ValueError('Pilot sayımı')
        if common:
            ed=edition(common,t['book_id'])
            corpus_path='corpus/'+t['book_id'].split(':')[-1]+'.jsonl.gz'
            if any(digest(common/p)!=lock['corpus'][p] for p in (corpus_path,'CORPUS_INVENTORY.csv')):
                raise ValueError('Pilot kaynak sürümü farklı')
            check(sample,t,ed,list(corpus(common,ed,t['first'],t['last'])))
        else:
            for r in sample:
                if (r['verification_status']!='candidate' or r['audio_id']!=t['audio_id'] or
                    r['audio_sha256']!=t['audio_sha256'] or r['text_sha256']!=t['text_sha256'] or
                    not 0<=r['start_ms']<r['end_ms']<=meta['analyzed_ms']):
                    raise ValueError('Geçersiz pilot adayı')
        rows.extend(sample)
        details.append(meta)
    if not rows:
        raise ValueError('Gerçek pilot kaydı eksik')
    return rows,details

def run(args):
    started=time.perf_counter()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    common=args.common.resolve()
    work=read(args.config)
    jobs=work['jobs']
    cloud=args.cloud or 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ or 'COLAB_GPU' in os.environ
    if not jobs and args.mode!='PILOT':
        raise ValueError('Önce açıkça izin verilen iş listesini ayarlayın')
    if args.mode=='EXPORT' and not args.decisions:
        raise ValueError('Karar dosyası olmadan aktarım yapılamaz')
    if len(jobs)!=len({j['audio_id'] for j in jobs}):
        raise ValueError('Tek dosyaya çelişkili iş tanımı')
    if cloud and jobs and any(j.get('cloud_authorized') is not True for j in jobs):
        raise PermissionError('Bulut işleme izni olmadan çalışma engellendi')
    tracks=inventory(common if jobs or common.is_dir() else None)
    if args.head:
        verify_heads([dict(t,id=t['audio_id']) for t in tracks.values()],out/'heads.jsonl')
    failures=[]
    details=[]
    rows=[]
    hw=hardware(args.cpu)
    model=None
    gpu_start=None
    cache=out/'cache'
    if not jobs:
        rows,details=replay(common if common.is_dir() else None,tracks)
    else:
        if args.mode=='PILOT':
            jobs=jobs[:int(work.get('pilot_count',3))]
        for j in tqdm(jobs,desc='İzinli kayıtlar',unit='kayıt'):
            try:
                t,ed=selection(tracks[j['audio_id']],j,common,cloud)
                n=t['audio_id'][6:]
                limit=int(work.get('pilot_seconds',150)) if args.mode=='PILOT' else 0
                if limit<0 or (args.mode=='PILOT' and limit<1):
                    raise ValueError('Pilot süresi')
                build=[digest(Path(__file__).with_name(p)) for p in ('engine.py','words.py')]
                tag=fingerprint([t,REV,METHOD,build,limit,j.get('offset_ms',0)])
                folder=cache/n/tag
                saved=folder/'done.json'
                if shutil.disk_usage(out).free<2**30:
                    raise OSError('Çalışma diski için en az 1 GiB boş alan gerekli')
                words=list(corpus(common,ed,t['first'],t['last']))
                if not words:
                    raise ValueError('Boş pasaj')
                if saved.exists() and not (args.mode=='REVIEW' and j.get('retry') is True):
                    data=read(saved)
                    if data['tag']!=tag or data['sha256']!=fingerprint([data['rows'],data['metrics']]):
                        raise ValueError('Checkpoint bozuk')
                    t['duration_ms']=data['duration_ms']
                    check(data['rows'],t,ed,words)
                    rows.extend(data['rows'])
                    details.append(dict(data['metrics'],reused=True))
                    continue
                if args.mode=='EXPORT':
                    raise ValueError('Tam kapsamlı işin doğrulanmış checkpoint kaydı yok')
                path=(args.config.resolve().parent/j['path'] if j.get('path') else fetch(t,cache/'audio',j))
                if path.stat().st_size!=t['bytes'] or digest(path)!=t['audio_sha256']:
                    raise ValueError('Bozuk ses dosyası')
                pcm,clock=decode(path)
                t['duration_ms']=t['duration_ms'] or j.get('duration_ms') or clock['decoded_ms']
                if abs(t['duration_ms']-clock['decoded_ms'])>150:
                    raise ValueError('Çözülen sesin süresi tutarsız')
                if limit:
                    pcm=pcm[:16000*limit]
                if model is None:
                    if hw['device']=='cuda':
                        gpu_start=time.perf_counter()
                    model=model_for(hw,args.model,cache/'models')
                result,meta=infer(model,hw,pcm,t,ed,words,folder/'vectors',j.get('offset_ms',0))
                meta.update(clock)
                if not result:
                    raise ValueError('Yeterli özgün sözcük bağlantısı bulunamadı')
                check(result,t,ed,words)
                atomic(saved,dict(tag=tag,duration_ms=t['duration_ms'],rows=result,metrics=meta,
                                   sha256=fingerprint([result,meta])))
                rows.extend(result)
                details.append(meta)
                del pcm
            except Exception as ex:
                failures.append(dict(audio_id=j['audio_id'],error=type(ex).__name__,reason=str(ex)[:220]))
                emit(out/'errors.jsonl',failures)
    elapsed=time.perf_counter()-gpu_start if gpu_start else 0
    emit(out/'errors.jsonl',failures)
    emit(out/'review_queue.jsonl',(dict(candidate_sha256=fingerprint(x),**x)
         for x in sorted(rows,key=lambda x:x['confidence'])))
    approved=list(approvals(rows,lines(args.decisions) if jobs and args.decisions else []))
    stats=measure(rows,lines(args.refs) if args.refs else [])
    publish=[r for r in approved if r['verification_status']=='reviewed']
    emit(out/'audio_words.jsonl',approved)
    emit(out/'observed_units.jsonl',summaries(approved))
    emit(out/'reviewed.jsonl',publish)
    gpu_rate=work.get('cost_per_gpu_hour')
    summary=dict(mode=args.mode,replay_only=not jobs,live_model=model is not None,
        checked_against_corpus=common.is_dir(),catalog=len(tracks),completed=len(details),
        selected=len(jobs),errors=len(failures),reviewed=len(publish),word_candidates=len(rows),
        books=len(set(x['book_id'] for x in rows)),languages=dict(Counter(x['language'] for x in rows)),
        timing=stats,elapsed_seconds=round(time.perf_counter()-started,3),
        gpu_session_seconds=round(elapsed,3),gpu_cost_estimate=gpu_rate*elapsed/3600 if gpu_rate else None,
        currency=work.get('currency'),detected=hw,records=details)
    atomic(out/'quality.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},ensure_ascii=False,indent=2))
    if failures:
        raise RuntimeError('Hatalı işler var. errors.jsonl kayıtlarını inceleyin.')
    if args.mode=='EXPORT' and not publish:
        raise RuntimeError('İnsan onayından geçen sözcük yok. Dışa aktarım kapalı.')
    if args.mode=='EXPORT':
        root=out/'android'/fingerprint(publish)[:16]
        index=[]
        for key in sorted({x['audio_id'] for x in publish}):
            path=root/(key[6:]+'.jsonl')
            selected=[x for x in publish if x['audio_id']==key]
            emit(path,selected)
            index.append(dict(audio_id=key,file=path.name,sha256=digest(path),words=len(selected)))
        atomic(root/'manifest.json',index)
        print('Android için imzasız, insan onaylı girdi',root)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=MODES,default='PILOT')
    p.add_argument('--config',type=Path,default=BASE/'configs/jobs.json')
    p.add_argument('--common',type=Path,default=BASE.parent/'03_ORTAK_VERILER')
    p.add_argument('--out',type=Path,default=BASE/'outputs')
    p.add_argument('--decisions',type=Path)
    p.add_argument('--refs',type=Path)
    p.add_argument('--model',type=Path)
    for flag in ('head','cpu','cloud'):
        p.add_argument('--'+flag,action='store_true')
    run(p.parse_args())
