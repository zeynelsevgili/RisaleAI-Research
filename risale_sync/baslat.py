"""Offline only. Creates small independently authored examples and validates the code.
No runtime, credentials, uploads, private publications or downloaded audio.
"""
import argparse, hashlib, importlib.util, json, sys, tempfile
from pathlib import Path
from olcum import text_scores,timing,joint,progress

HERE=Path(__file__).resolve().parent
BASE=HERE/'RisaleAI_Colab_ProPlus'
T=BASE/'01_METIN_ESLESTIRME'
A=BASE/'02_SES_ESLESTIRME'

def encoded(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf-8')

def seed():
    plan={'schema':1,'mode':'synthetic_only','release':False,'external_audio':False,
          'real_text':False,'gpu_autostart':False,'allow_paid_runtime':False,
          'order':['text','audio','joint','android_device'],'heartbeat_seconds':300,
          'metrics':{'precision_min':0.99,'coverage_min':0.95,'correct_over_all_min':0.95,
                     'false_link_rate_max':0.01,'round_trip_min':0.99,
                     'start_p50_ms_max':100,'start_p95_ms_max':250,'joint_min':0.98,
                     'device_response_p95_ms_max':50,'reverse_jumps_max':0},
          'thresholds':'provisional','human_reference':False,
          'folders':['00_Girdi','01_Durum','02_Deneyler','03_Kontrol_Noktalari','04_Inceleme','05_Onayli']}
    text={'schema':1,'kind':'synthetic','unit':'sentence','source':'tr','references_are_test_only':True,
          'tr':['Sabah bahçeye çıktık.','Çiçeğe su verdim, sonra defterimi açtım.','Kuş geri döndü.','Kapıyı kapattım.'],
          'en':['We went into the garden in the morning.','I watered the flower.','Then I opened my notebook.','The bird came back.','I shut the door.'],
          'de':['Morgens gingen wir in den Garten.','Ich goss die Blume und öffnete dann mein Heft.','Ich schloss die Tür.'],
          'index_origin':0,'expected_tr_en':[[0],[1,2],[3],[4]],'expected_tr_de':[[0],[1],[],[2]]}
    cues={'schema':1,'kind':'synthetic_coordinates','audio':None,'unit':'media_ms',
          'sample':'Güneş doğdu.','offsets':'UTF-16, half open',
          'spans':[[0,5],[6,11]],'intervals':[[120,530],[620,1150]],
          'control_ms':[119,120,529,530,619,620,1149,1150],
          'expected_index':[None,0,0,None,None,1,1,None]}
    return {'plan.json':encoded(plan),'ornek_metin.json':encoded(text),'ornek_zaman.json':encoded(cues)}

def git_marker(folder):
    marker = folder / '.git'
    # Some sandboxes mount an empty read-only .git guard under /tmp.
    return marker.is_symlink() or marker.is_file() or (marker.is_dir() and any(marker.iterdir()))

def write_seed(target):
    target=target.resolve()
    if target==HERE or HERE in target.parents or any(git_marker(x) for x in (target,*target.parents)):
        raise ValueError('Use an output directory outside Git')
    target.mkdir(parents=True,exist_ok=True)
    for k,v in seed().items():
        p=target/k
        if p.is_symlink() or (p.exists() and p.read_bytes()!=v):
            raise ValueError('existing seed differs: '+k)
        if not p.exists():
            with p.open('xb') as f:
                f.write(v)
        require(p.read_bytes()==v,'write failed')

def require(check,msg):
    if not check:raise ValueError(msg)

def load_at(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def check(strict_flow=False):
    if sys.version_info < (3,11):raise RuntimeError('Python 3.11+')
    sources=sorted(BASE.glob('*/src/*.py'))
    require(len(sources)>=15,'missing engine source')
    for p in sources:compile(p.read_bytes(),p.name,'exec')
    for p in BASE.glob('*/configs/*.json'):json.loads(p.read_bytes())
    require(json.loads((A/'configs/jobs.json').read_bytes())['jobs']==[],'initial jobs must be empty')
    words=load_at(A/'src/words.py','rai_check_words')
    require(words.cut('📖 İlim',3,7)=='İlim','UTF-16')
    require(words.normalize('Âlim')==words.normalize('Alim'),'normalization')
    x=json.loads(seed()['ornek_zaman.json'])
    require([words.cut(x['sample'],*p) for p in x['spans']]==['Güneş','doğdu'],'timing text')
    actual=[next((i for i,(a,b) in enumerate(x['intervals']) if a<=t<b),None) for t in x['control_ms']]
    require(actual==x['expected_index'],'media interval boundaries')
    flow_status='SKIP_NO_NUMPY'
    if importlib.util.find_spec('numpy') is not None:
        import numpy as np
        flow=load_at(T/'src/flow.py','rai_check_flow')
        cfg=json.loads((T/'configs/metin.json').read_bytes())
        xy=np.eye(4,dtype=np.float32)
        pairs=list(flow.bidirectional(xy,xy,cfg,.65))
        require(len(pairs)==4 and all(u==(i,i+1,i,i+1) and m['reverse'] for i,(u,m) in enumerate(pairs)),'flow roundtrip')
        yz=xy[[0,1,3]]
        require(any(b-a==1 and d==c and a==2 for a,b,c,d,_ in flow.walk(xy,yz,cfg,.95)),'gap')
        flow_status='PASS'
    elif strict_flow:raise RuntimeError('NumPy is required for --flow')
    require(text_scores(3,1,1)['coverage']==.8,'coverage')
    require(timing([],[])['p95_abs_ms'] is None,'undefined timing')
    require(joint([True,False],[True,True])['joint_accuracy']==.5,'joint moments')
    require(progress(10,None)['fraction'] is None,'unknown total')
    with tempfile.TemporaryDirectory() as tmp:
        write_seed(Path(tmp));write_seed(Path(tmp))
    return {'status':'OFFLINE_CHECKED','text_flow':flow_status,'python_sources':len(sources),
            'inputs':{k:hashlib.sha256(b).hexdigest() for k,b in seed().items()},
            'real_data':False,'cloud_started':False,'device_tested':False,
            'release_ready':False,'human_timing':timing([],[])}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,help='write synthetic input files in a new or matching directory')
    p.add_argument('--flow',action='store_true',help='fail on missing NumPy')
    args=p.parse_args()
    r=check(args.flow)
    if args.out:write_seed(args.out)
    print(encoded(r).decode('utf-8'),end='')
