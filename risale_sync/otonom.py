"""Offline reference worker. No external I/O, no automatic runtime allocation.
Drive checkpoints belong to the cloud coordinator. Do not run paid jobs through
this idempotent local fixture runner.
"""
import argparse, hashlib, json, os, tempfile, time, sys
from pathlib import Path
from contextlib import contextmanager
from baslat import git_marker, HERE, T, A, encoded, seed, require, load_at
from olcum import joint, timing, text_scores
DAG={'text':(), 'audio':(), 'joint':('text','audio'), 'report':('joint',)}
def sha(b):
    return hashlib.sha256(b).hexdigest()

def version():
    files=[HERE/'baslat.py',HERE/'olcum.py',HERE/'otonom.py',T/'src/flow.py',A/'src/words.py',T/'configs/metin.json']
    return sha(encoded([sha(x.read_bytes().replace(b'\r\n',b'\n')) for x in files]+[sha(x) for x in seed().values()]))

def put(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        p=Path(f.name)
        f.write(content);f.flush();os.fsync(f.fileno())
    try:os.replace(p,path)
    finally:p.unlink(missing_ok=True)

@contextmanager
def lock(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a+b') as f:
        try:
            if os.name=='nt':
                import msvcrt
                if not f.tell():f.write(b'0');f.flush()
                f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as ex:raise RuntimeError('BUSY') from ex
        yield

def example_job(task,parents):
    if task=='text':
        import numpy as np
        flow=load_at(T/'src/flow.py','rai_flow')
        # Deliberately constructed vectors for grouping, not language inference.
        a,b,c,d,e=np.eye(5,dtype=np.float32)
        xs=np.stack([a,(b+c)/np.sqrt(np.float32(2)),d,e])
        cfg=json.loads((T/'configs/metin.json').read_bytes())
        samples=json.loads(seed()['ornek_metin.json'])
        groups={}
        for lang,ys in [('en',np.stack([a,b,c,d,e])),('de',xs[[0,1,3]])]:
            pred=[[] for _ in xs]
            for i,u,j,v,s in flow.walk(xs,ys,cfg,.80):
                if s is not None:
                    for k in range(i,u):pred[k]=list(range(j,v))
            require(pred==samples['expected_tr_'+lang],lang+' groups')
            groups[lang]=pred
        return {'kind':'synthetic_vectors','groups':groups}
    if task=='audio':
        x=json.loads(seed()['ornek_zaman.json'])
        words=load_at(A/'src/words.py','rai_words')
        labels=[words.cut(x['sample'],*span) for span in x['spans']]
        require(labels==['Güneş','doğdu'],'UTF-16')
        active=[next((i for i,(a,b) in enumerate(x['intervals']) if a<=t<b),None) for t in x['control_ms']]
        require(active==x['expected_index'],'intervals')
        return {'kind':'synthetic_intervals','active':active,'human_timing':timing([],[])}
    if task=='joint':
        # Route a synthetic playback interval through source group 1.
        a=parents['audio']['active']; g=parents['text']['groups']
        screen=[None if i is None else g['en'][1] for i in a]
        expected=json.loads(seed()['ornek_zaman.json'])['expected_index']
        require(screen==[None if i is None else [1,2] for i in expected],'joint')
        require(g['de'][2]==[],'missing translation')
        return {'kind':'routing_only','screen':screen,'observed_joint':joint([],[])}
    if task=='report':
        return {'kind':'fixture_only','quality':text_scores(0,0,0),'release':False,'device':'NOT_TESTED'}
    raise ValueError('unsupported task')

def work(base, *, job=example_job, steps=4, now=time.time, checkpoint=None):
    base=Path(base).resolve()
    require(base!=HERE and HERE not in base.parents and not any(git_marker(x) for x in (base,*base.parents)),'use an external work directory')
    revision=version()
    folder=base/('fixture-'+revision[:20])
    with lock(folder):
        state_file=folder/'state.json'
        s=json.loads(state_file.read_bytes()) if state_file.exists() else {
            'schema':1,'revision':revision,'synthetic_only':True,
            'jobs':{k:{'status':'PENDING','attempts':0} for k in DAG}}
        require(s['revision']==revision and set(s['jobs'])==set(DAG),'checkpoint mismatch')
        js=s['jobs']
        def persist():
            done=sum(t['status']=='DONE' for t in js.values())
            s.update(done=done,total=len(js),heartbeat_unix=int(now()),
                     status=('FIXTURE_COMPLETE' if done==len(js) else
                         'ATTENTION' if any(t['status']=='FAILED' for t in js.values()) else
                         'RETRY' if any(t['status']=='RETRY' for t in js.values()) else 'PENDING'))
            put(state_file,encoded(s))
            if checkpoint:checkpoint(folder,s)
        def result(k):
            path=folder/(k+'.json')
            data=path.read_bytes()
            require(sha(data)==js[k]['sha256'],'output hash mismatch')
            return json.loads(data)
        for k in DAG:
            t=js[k]
            if t['status']=='DONE':
                result(k)
                continue
            if t['status']=='FAILED' or steps<=0:continue
            if now()<t.get('retry_at',0) or any(js[p]['status']!='DONE' for p in DAG[k]):continue
            if t['attempts']>=3:
                t['status']='FAILED';t['reason']='ATTEMPTS';persist();continue
            t.update(status='RUNNING',attempts=t['attempts']+1)
            persist();steps-=1
            try:
                v=job(k,{n:result(n) for n in DAG[k]})
                b=encoded(v);path=folder/(k+'.json')
                put(path,b)
                require(path.read_bytes()==b,'write failed')
                t.update(status='DONE',sha256=sha(b));t.pop('retry_at',None);t.pop('reason',None)
            except (TimeoutError,ConnectionError) as ex:
                t.update(status='RETRY' if t['attempts']<3 else 'FAILED',
                         reason=type(ex).__name__,retry_at=int(now())+30*2**(t['attempts']-1))
            except Exception as ex:
                t.update(status='FAILED',reason=type(ex).__name__)
            persist()
        persist()
        return s

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--steps',type=int,default=len(DAG),choices=range(1,len(DAG)+1))
    args=p.parse_args()
    state=work(args.work,steps=args.steps)
    print(encoded(state).decode(),end='')
    sys.exit({'FIXTURE_COMPLETE':0,'PENDING':0,'ATTENTION':2,'RETRY':3}[state['status']])
