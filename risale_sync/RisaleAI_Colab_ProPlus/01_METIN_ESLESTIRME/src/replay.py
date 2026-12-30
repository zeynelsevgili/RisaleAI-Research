"""Read the frozen passage retrieval experiment, no app, network or GPU.

Default: replay float32 similarities and validate every historical count
(full only), prediction and error using the Python standard library.
--vectors: independently recompute similarities from the retained vectors
and TF-IDF from corpus text (NumPy). --model-dir: additionally run the
two original, locally supplied ONNX encoders sequentially on a CPU.
"""
import argparse
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import struct

os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  TOKENIZERS_PARALLELISM='false',NUMEXPR_NUM_THREADS='1')

HOME=Path(__file__).resolve().parents[1]
MODELS=('tfidf','emb','e5')
RULES=('top','mutual','margin','chain')


def check(value,*where):
    if not value:
        raise ValueError(' | '.join(map(str,where)))


def read(path):
    return json.loads(path.read_bytes())


def each(path):
    with path.open(encoding='utf8') as file:
        for line in file:
            yield json.loads(line)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(262144),b''):
            h.update(data)
    return h.hexdigest()


def f32(v):
    return struct.unpack('<f',struct.pack('<f',v))[0]


def decode(row,width):
    blob=base64.b64decode(row,validate=True)
    check(len(blob)==width*4,'non-float32 vector')
    values=struct.unpack('<'+str(width)+'f',blob)
    check(all(math.isfinite(x) and -1.001<x<1.001 for x in values),'non-finite or unnormalized score')
    return values


def texts(root,passages):
    """Recover the exact 274 passages (173 in pilot) from Android blocks."""
    groups=defaultdict(list)
    for r in passages:
        groups[r['book']].append(r)
    books=read(root/'metadata/books.json')['books']
    out={}
    for book,rows in groups.items():
        b=book.split(':')[-1]
        check(book==books[b]['bookId'],'wrong publication',b)
        needed={(p,i) for r in rows for p,i,x,y in r['ranges']}
        found={}
        with gzip.open(root/'corpus'/f'{b}.jsonl.gz','rt',encoding='utf8') as file:
            for line in file:
                item=json.loads(line)
                k=item['page'],item['paragraph']
                if k in needed:
                    check(k not in found,'repeated paragraph',book,k)
                    found[k]=item['text'].encode('utf-16-le')
        for row in rows:
            check(row['editionId']==books[b]['editionId'] and row['bookSha256']==books[b]['sha256'],
                  'wrong edition',book)
            pieces=[]
            for p,i,x,y in row['ranges']:
                data=found[p,i]
                check(0<=x<y<=len(data)//2,'range',book,p,i)
                pieces.append(data[x*2:y*2].decode('utf-16-le'))
            text=' '.join(pieces)
            check(sha(text.encode())==row['textSha256'],'text mismatch',row['passage'])
            out[row['passage']]=text
    check(len(out)==len(passages),'duplicate passage')
    return out


def lexical(samples):
    """Unmodified casefold, padding, trigram weighting and L2 normalization."""
    import numpy as np
    hist=[]
    freq=Counter()
    for s in samples:
        t=' '+s.casefold()+' '
        h=Counter(t[i:i+3] for i in range(len(t)-2))
        hist.append(h)
        freq.update(h.keys())
    keys=list(freq)
    matrix=np.array([[h[k]*(1+math.log((1+len(samples))/(1+freq[k]))) for k in keys]
                     for h in hist],dtype='float32')
    return matrix/np.linalg.norm(matrix,axis=1,keepdims=True)


def chain(score,threshold):
    """Noncrossing maximum score minus threshold, free gaps on both sides.

    Float64 accumulation, float32 threshold comparison, lexicographic tie
    break, identical to the original numpy table in original/unit_compare.py.txt.
    """
    m,n=len(score),len(score[0])
    opt=[[0.]*(n+1) for _ in range(m+1)]
    back={}
    for i in range(1,m+1):
        for j in range(1,n+1):
            choices=[(opt[i-1][j],i-1,j),(opt[i][j-1],i,j-1)]
            sim=float(score[i-1][j-1])
            if sim>f32(threshold):
                choices.append((opt[i-1][j-1]+sim-threshold,i-1,j-1))
            best,x,y=max(choices)
            opt[i][j]=best
            back[i,j]=x,y
    result={}
    i,j=m,n
    while i and j:
        x,y=back[i,j]
        if x<i and y<j:
            result[i-1]=j-1
        i,j=x,y
    return result


def infer(config,base,enc,samples):
    """Optional local ONNX verification. No model downloads or providers."""
    import numpy as np
    import onnxruntime as ort
    import tokenizers
    cfg=config[enc]
    path=base/enc/cfg['onnx']
    vocab=base/enc/'tokenizer.json'
    check(digest(path)==cfg['onnxSha256'] and digest(vocab)==cfg['tokenizerSha256'],'model bytes',enc)
    tok=tokenizers.Tokenizer.from_file(str(vocab))
    tok.enable_truncation(max_length=128)
    codes=[tok.encode(cfg['prefix']+s).ids for s in samples]
    del tok
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    opts.enable_cpu_mem_arena=False
    opts.enable_mem_pattern=False
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    engine=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    keys={i.name for i in engine.get_inputs()}
    out=[]
    for ids in codes:
        values=np.asarray([ids],dtype=np.int64)
        feed={'input_ids':values,'attention_mask':np.ones_like(values),'token_type_ids':np.zeros_like(values)}
        x=engine.run(None,{k:feed[k] for k in keys})[0]
        if x.ndim==3:
            x=x.mean(axis=1)
        out.append(x[0]/np.linalg.norm(x[0]))
    return np.asarray(out)


def vectors(root,passages,source,model_dir=None):
    import numpy as np
    x=root/'experiments'
    samples=[source[r['passage']] for r in passages]
    mats={'tfidf':lexical(samples)}
    for model in ('emb','e5'):
        rows=list(each(x/(model+'.vectors.jsonl')))
        check([r['passage'] for r in rows]==[r['passage'] for r in passages],'vector order',model)
        matrix=np.asarray([decode(r['f32le'],384) for r in rows],dtype=np.float32)
        check(np.allclose(np.linalg.norm(matrix,axis=1),1.,atol=1e-6),'normalization')
        if model_dir:
            live=infer(read(x/'models.json'),Path(model_dir),model,samples)
            check(np.allclose(live,matrix,atol=1e-4,rtol=1e-4),'model replay drift',model)
            matrix=live
        mats[model]=matrix
    return mats


def validate_original_outputs(root,passages,queries):
    """Verify provenance only AFTER predictions. Labels never feed scoring."""
    import numpy as np
    x=root/'experiments'
    answers={r['query']:r for r in each(root/'benchmark/answers.jsonl')}
    labels={q['source']:answers[q['query']]['label'] for q in queries}
    full=read(root/'benchmark/index.json')['profile']=='full'
    for model in ('emb','e5'):
        cfg=read(x/'models.json')[model]
        samples=[]
        mat=[]
        for loc,row in zip(passages,each(x/(model+'.vectors.jsonl')),strict=True):
            check(0<row['tokenCount']==len(row['tokenIds'])<=128,'token length')
            check(all(type(t) is int and t>=0 for t in row['tokenIds']),'token type')
            p,i=loc['ranges'][0][:2]
            b=int(loc['book'].split(':')[-1])
            tag=labels.get(loc['passage'],f'-{b}-{p}-{i}')
            samples.append([b,tag,row['tokenIds'],loc['textSha256']])
            mat.append(decode(row['f32le'],384))
        if full:
            # The four-book pilot deliberately cannot recover the other inputs.
            buf=io.BytesIO()
            np.save(buf,np.asarray(mat,dtype='<f4'),allow_pickle=False)
            check(sha(buf.getvalue())==cfg['originalNpySha256'],'original vector file',model)
            check(sha(json.dumps(samples).encode())==cfg['originalTokensSha256'],'original tokenizer output',model)


def grouped(passages):
    books=defaultdict(list)
    for row in passages:
        books[row['book']].append(row['passage'])
    return books


def matrix_rows(passages,queries,mats):
    loc={row['passage']:i for i,row in enumerate(passages)}
    books=grouped(passages)
    pairs={(q['sourceBook'],q['targetBook']) for q in queries}
    for model,mat in mats.items():
        for a,b in combinations(books,2):
            for source,target in ((a,b),(b,a)):
                if (source,target) not in pairs:
                    continue
                left=mat[[loc[k] for k in books[source]]]
                right=mat[[loc[k] for k in books[target]]]
                scores=(left@right.T).astype('<f4')
                yield dict(model=model,source=source,target=target,
                           f32le=base64.b64encode(scores.tobytes()).decode('ascii'))


def unpack(row,books):
    n=len(books[row['target']])
    m=len(books[row['source']])
    values=decode(row['f32le'],m*n)
    return [values[i:i+n] for i in range(0,m*n,n)]


def predict(passages,queries,matrices):
    """Produce candidates before opening any expected answers."""
    books=grouped(passages)
    q={(r['sourceBook'],r['source'],r['targetBook']):r['query'] for r in queries}
    check(len(q)==len(queries),'duplicate query')
    seen=set()
    for grid in matrices:
        model,a,b=grid['model'],grid['source'],grid['target']
        check(model in MODELS and a!=b and (model,a,b) not in seen,'repeated grid')
        seen.add((model,a,b))
        score=unpack(grid,books)
        x,y=books[a],books[b]
        dynamic=chain(score,.08 if model=='tfidf' else .65)
        for i,label in enumerate(x):
            query=q.get((a,label,b))
            if query is None:
                continue
            top,second=sorted(range(len(y)),key=lambda j:-score[i][j])[:2]
            order=sorted(range(len(x)),key=lambda k:-score[k][top])
            mutual=order[0]==i
            gap=f32(score[i][top]-score[i][second])
            gap2=f32(score[i][top]-score[order[1]][top])
            picks=[top,top if mutual else None,
                   top if mutual and min(gap,gap2)>f32(.035) else None,dynamic.get(i)]
            choices={rule:(dict(passage=y[j],score=score[i][j]) if j is not None else None)
                     for rule,j in zip(RULES,picks)}
            yield dict(query=query,model=model,choices=choices)


def evaluate(root,predictions):
    expected={r['query']:r['expected'] for r in each(root/'benchmark/answers.jsonl')}
    counts={m:{k:Counter() for k in RULES} for m in MODELS}
    seen=set()
    errors=[]
    for row in predictions:
        model,query=row['model'],row['query']
        check((model,query) not in seen,'duplicate prediction')
        seen.add((model,query))
        for rule in RULES:
            pick=row['choices'][rule]
            status='missing' if pick is None else 'correct' if pick['passage']==expected[query] else 'wrong'
            counts[model][rule].update(['n',status])
            if status!='correct':
                errors.append(dict(model=model,query=query,rule=rule,expected=expected[query],
                                   result=status,actual=pick))
    check(len(seen)==len(expected)*3,'missing predictions')
    return counts,errors


def replay(root,vectors_again=False,model_dir=None):
    root=Path(root)
    x=root/'experiments'
    bench=root/'benchmark'
    meta=read(bench/'index.json')
    passages=list(each(bench/'passages.jsonl'))
    queries=list(each(bench/'queries.jsonl'))
    content=texts(root,passages)
    books=grouped(passages)
    editions=read(root/'metadata/books.json')
    check(meta['split']=='evaluation-only' and meta['train']==meta['validation']==0,'test separation')
    check(meta['profile']==editions['profile'] and meta['profile'] in ('pilot','full'),'profile mismatch')
    if meta['profile']=='pilot':
        check(set(books)=={'162','risaleoku:261','risaleoku:272','risaleoku:286'},'pilot scope')
    check(all(r['source'] in books[r['sourceBook']] and r['sourceBook']!=r['targetBook']
              and r['targetBook'] in books for r in queries),'query scope')
    check(len(passages)==meta['passages'] and len(queries)==meta['directedQueries'],'input length')
    matrices=list(each(x/'scores.jsonl'))
    predictions=list(predict(passages,queries,matrices))
    check(predictions==list(each(x/'predictions.jsonl')),'prediction mismatch')
    answers={r['query']:r for r in each(bench/'answers.jsonl')}
    directed={(q['source'],answers[q['query']]['expected']) for q in queries}
    check(len(directed)==len(queries)==len(answers) and all((b,a) in directed for a,b in directed),
          'missing reverse example')
    for q in queries:
        gold=answers[q['query']]
        check(gold['split']=='evaluation-only' and not gold['expertVerified'] and
              gold['expected'] in books[q['targetBook']],'reference edition or split')
    totals,errors=evaluate(root,predictions)
    check(errors==list(each(x/'errors.jsonl')),'error inventory')
    check([e for e in errors if e['model']=='e5' and e['rule']=='chain']
          ==list(each(x/'e5_chain_errors.jsonl')),'E5 chain errors')
    check(totals==read(x/'recomputed_counts.json'),'recomputed totals')
    if meta['profile']=='full':
        check(totals==read(x/'original/comparison.json'),'historical aggregate')
    if vectors_again or model_dir:
        validate_original_outputs(root,passages,queries)
        actual=list(matrix_rows(passages,queries,vectors(root,passages,content,model_dir)))
        for saved,new in zip(matrices,actual,strict=True):
            check(all(saved[k]==new[k] for k in ('source','target','model')),'matrix order')
            delta=max(abs(a-b) for r,s in zip(unpack(saved,books),unpack(new,books)) for a,b in zip(r,s))
            check(delta<(1e-4 if model_dir else 1e-5),'matrix drift',delta)
        measured=list(predict(passages,queries,actual))
        for prior,new in zip(predictions,measured,strict=True):
            for k in RULES:
                check((prior['choices'][k] or {}).get('passage')==(new['choices'][k] or {}).get('passage'),
                      'changed candidate',new['query'],new['model'],k)
        check(evaluate(root,measured)[0]==totals,'vector-based replay')
    return totals


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HOME)
    parser.add_argument('--vectors',action='store_true')
    parser.add_argument('--model-dir',type=Path)
    options=parser.parse_args()
    print(json.dumps(replay(options.root,options.vectors,options.model_dir),indent=2))
