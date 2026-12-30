"""Offline RAIP/1 verification against the specific research corpus. No Android SDK."""
from __future__ import annotations
import argparse, base64, gzip, hashlib, json, math, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX = 64*1024*1024
MAGIC = b'RAIP/1\n'
SAMPLE = '85a79ab3bc516a89'
SLUG = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,94}')
FIELDS = 'bookId editionId revision lang sha256 work'.split()
def check(test,message):
    if not test: raise ValueError(message)
def sha(data):return hashlib.sha256(data).hexdigest()
def raw(record):
    return (json.dumps(record,sort_keys=True,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')
def parse(line):
    def obj(pairs):
        d=dict(pairs)
        check(len(d)==len(pairs),'duplicate key')
        return d
    return json.loads(line,object_pairs_hook=obj)
def exact(d,fields):
    check(isinstance(d,dict) and set(d)==set(fields.split()),'unexpected or missing field')
def number(n,lo=0,hi=2**31-1):
    check(type(n) is int and lo<=n<=hi,'integer outside bounds')
    return n
def corpus(root):
    return json.loads((root/'metadata/books.json').read_bytes())['books']
def declaration(meta):
    return {s:meta[s] for s in FIELDS}
def blocks(root,key):
    path=root/f'corpus/{key}.jsonl.gz'
    with gzip.open(path) as f:yield from map(json.loads,f)

def validate_body(body, root=ROOT):
    root=Path(root)
    check(0<len(body)<=MAX and body.endswith(b'\n'),'size or LF')
    check(not re.search(rb'[^\x20-\x7e\n]',body),'expected ASCII JSONL')
    header,rest=body.split(b'\n',1)
    check(len(header)<=65536,'manifest too long')
    m=parse(header)
    exact(m,'schema packageId version count sha256 editions')
    number(m['schema'],1,1);number(m['version'],1);number(m['count'],1,50000)
    check(SLUG.fullmatch(m['packageId']),'package id')
    check(m['sha256']==sha(rest) and rest.count(b'\n')==m['count'],'rows or digest')
    catalog=corpus(root)
    pairs=json.loads((root/'schema/eligible.json').read_bytes())
    check(isinstance(m['editions'],list) and 2<=len(m['editions'])<=160,'edition count')
    ed={}
    for e in m['editions']:
        exact(e,' '.join(FIELDS))
        key=e['bookId'].split(':')[-1]
        x=catalog[key]
        number(e['revision'])
        check(e==declaration(x) and e['bookId'] not in ed,'incompatible or duplicate edition')
        check(e['editionId']==f"e{key}-v{e['revision']}-{e['sha256'][:16]}",'edition id')
        ed[e['bookId']]=x
    used=set(); units=set(); overlaps=defaultdict(list); wanted=defaultdict(dict)
    for line in rest.splitlines():
        check(0<len(line)<=65536,'row length')
        row=parse(line)
        exact(row,'source target work unit level kind model score verification reference sourceRanges targetRanges')
        a,b=row['source'],row['target']
        key=a.split(':')[-1]+'_'+b.split(':')[-1]
        check(a in ed and b in ed and key in pairs,'unsupported direction or edition')
        used.update([a,b])
        work,a0,a1,b0,b1=pairs[key]
        check(row['work']==work,'wrong work')
        u=row['unit']
        check(re.fullmatch('[a-f0-9]{16}',u) and (key,u) not in units,'duplicate or invalid semantic unit')
        units.add((key,u))
        level=row['level']
        check(level in ['section','subsection','paragraph','sentence'],'level')
        check(row['verification']=='reviewed' and SLUG.fullmatch(row['reference']),'missing review')
        model,score=row['model'],row['score']
        if model is None:check(score is None,'unattributed score')
        else:check(SLUG.fullmatch(model) and type(score) in (float,int) and math.isfinite(score) and 0<=score<=1,'model score')
        check(row['kind']==f"{len(row['sourceRanges'])}:{len(row['targetRanges'])}",'cardinality')
        for name,book,lo,hi in [('sourceRanges',a,a0,a1),('targetRanges',b,b0,b1)]:
            side=row[name]
            check(isinstance(side,list) and 1<=len(side)<=32,'range count')
            last=(-1,-1,-1)
            for r in side:
                exact(r,'page block start end sectionId paragraphId sentenceStartId sentenceEndId paragraphSha256')
                p=number(r['page'],lo,hi);i=number(r['block'],0,65535)
                start=number(r['start']);end=number(r['end'],start+1)
                check((p,i,start)>=last,'unordered ranges')
                last=(p,i,end)
                par=f"{ed[book]['editionId']}:p{p}:b{i}"
                check(r['paragraphId']==par,'paragraph id')
                check(r['sentenceStartId']==r['sentenceEndId']==f'{par}:u{start}-{end}','sentence interval')
                section=r['sectionId']
                if section is not None:
                    check(re.fullmatch(re.escape(ed[book]['editionId'])+r':s[0-9]+',section),'section id')
                overlaps[(key,book,p,i,level)].append((start,end))
                wanted[book].setdefault((p,i),[]).append((start,end,section,r['paragraphSha256']))
    check(used==set(ed),'orphan declarations')
    for spans in overlaps.values():
        spans.sort()
        check(all(x[1]<=y[0] for x,y in zip(spans,spans[1:])),'ambiguous range')
    for book,points in wanted.items():
        for block in blocks(root,book.split(':')[-1]):
            loc=(block['page'],block['paragraph'])
            if loc not in points: continue
            text=block['text']
            utf16=text.encode('utf-16-le')
            for start,end,section,digest in points.pop(loc):
                check(section==block['sectionId'] and digest==sha(text.encode()),'source integrity or section')
                check(end*2<=len(utf16) and utf16[2*start:2*end].decode('utf-16-le').strip(),'UTF-16 interval')
            if not points:break
        check(not points,'paragraph not found')
    return m

def validate(data,root=ROOT):
    from cryptography.hazmat.primitives import serialization, hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    check(data.startswith(MAGIC) and len(data)<=MAX+121,'RAIP envelope')
    sig,body=data[len(MAGIC):].split(b'\n',1)
    check(len(sig)<=112,'signature size')
    signature=base64.b64decode(sig,validate=True)
    check(base64.b64encode(signature)==sig,'encoding')
    der=base64.b64decode((Path(root)/'schema/public.spki').read_bytes().strip(),validate=True)
    key=serialization.load_der_public_key(der)
    check(isinstance(key,ec.EllipticCurvePublicKey) and key.curve.name=='secp256r1','signer')
    key.verify(signature,MAGIC+body,ec.ECDSA(hashes.SHA256()))
    return validate_body(body,root)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--unsigned',action='store_true',help='Check the body only. Not sufficient for activation.')
    args=parser.parse_args()
    check(args.file.stat().st_size<=MAX+121,'size')
    result=(validate_body if args.unsigned else validate)(args.file.read_bytes(),args.root)
    print('Unsigned body valid' if args.unsigned else 'Signature and body valid',
          result['packageId'],result['version'],result['count'],result['sha256'])
if __name__=='__main__':main()
