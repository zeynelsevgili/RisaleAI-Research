"""Özgün sözcük dizisini Whisper kodlayıcısına zorlayan çevrimdışı hizalama."""
import gc
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np

from words import anchors, make_row, normalize
from transport import atomic, digest

REV='ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66'
FILES={
 'config.json':'56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a',
 'model.bin':'d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9',
 'tokenizer.json':'fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab',
 'vocabulary.txt':'34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913'}
METHOD='whisper-base-ct2-source-dtw-v1'

def hardware(cpu=False):
    gpu=None
    if not cpu and shutil.which('nvidia-smi'):
        try:
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free',
                    '--format=csv,noheader,nounits'],text=True,timeout=5).splitlines()
            name,memory=lines[0].rsplit(',',1)
            import ctranslate2
            if int(memory)>=1400 and ctranslate2.get_cuda_device_count():
                gpu=(name,int(memory),ctranslate2.get_supported_compute_types('cuda'))
        except (OSError,IndexError,ValueError,RuntimeError,subprocess.SubprocessError):
            pass
    if gpu:
        name,mb,types=gpu
        precision='float16' if 'float16' in types else 'float32'
        return dict(device='cuda',name=name,free_mib=mb,precision=precision,batch=max(1,min(16,mb//1400)))
    return dict(device='cpu',name='CPU',free_mib=None,precision='int8',batch=1)

def model_for(hw,path=None,cache=None):
    from faster_whisper import WhisperModel
    if path is None:
        from huggingface_hub import snapshot_download
        path=snapshot_download('Systran/faster-whisper-base',revision=REV,
                               allow_patterns=list(FILES),cache_dir=str(cache))
    if any(digest(Path(path)/f)!=checksum for f,checksum in FILES.items()):
        raise ValueError('Model özeti uyuşmuyor')
    return WhisperModel(str(path),device=hw['device'],compute_type=hw['precision'],
                        cpu_threads=min(4,os.cpu_count() or 2),local_files_only=True)

def decode(path):
    import av
    with av.open(str(path)) as src:
        stream=src.streams.audio[0]
        start_ms=round((stream.start_time or 0)*stream.time_base*1000,3)
        rate=stream.rate
        decoder=av.AudioResampler(format='flt',layout='mono',rate=16000)
        frames=[]
        frame_ms=None
        expected=None
        for frame in src.decode(stream):
            clock=float(frame.time or 0)*1000
            if frame_ms is None:
                frame_ms=round(clock,3)
            if frame.time is not None and expected is not None and abs(clock-expected)>80:
                raise ValueError('Ses zaman çizelgesinde kesinti')
            expected=clock+1000*frame.samples/frame.sample_rate
            frames.extend(x.to_ndarray().reshape(-1) for x in decoder.resample(frame))
        frames.extend(x.to_ndarray().reshape(-1) for x in decoder.resample(None))
    # Zaman ekseni ilk çözülen örnek. MP3/AAC başlangıç ve bitiş padding'ini libav düşürür.
    pcm=np.concatenate(frames)
    if pcm.size==0 or not np.all(np.isfinite(pcm)):
        raise ValueError('Geçersiz PCM')
    return pcm,dict(native_rate=rate,stream_origin_ms=float(start_ms),first_frame_ms=frame_ms,
                    decoded_ms=round(pcm.size/16))

def groups(links,speech):
    run=[]
    for j in sorted(links):
        i=links[j][0]
        if run and (j-run[-1]>3 or i-links[run[-1]][0]>3 or
                    speech[i][1]-speech[links[run[-1]][0]][2]>1500 or
                    speech[i][2]-speech[links[run[0]][0]][1]>15000):
            yield run
            run=[]
        run.append(j)
    if run:
        yield run

def batches(values,limit,fn,details):
    cursor=0
    while cursor<len(values):
        n=min(limit,len(values)-cursor)
        try:
            out=fn(values[cursor:cursor+n])
            if len(out)!=n:
                raise ValueError('Yarım model çıktısı')
        except RuntimeError as ex:
            if n<=1 or not any(k in str(ex).lower() for k in ('out of memory','alloc_failed','memory allocation')):
                raise
            limit=n//2
            details['oom_reductions']+=1
            gc.collect()
            continue
        yield from out
        cursor+=n

def infer(model,hw,pcm,track,ed,words,cache=None,offset=0):
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.vad import get_speech_timestamps,VadOptions
    from faster_whisper.audio import pad_or_trim
    lang=track['language']
    if lang not in {'tr','en','de','ru','ar','es'}:
        raise ValueError('Desteklenmeyen ana dil')
    vad=get_speech_timestamps(pcm,VadOptions(min_silence_duration_ms=650,speech_pad_ms=180))
    spans=[(v['start']//16,v['end']//16) for v in vad]
    started=time.perf_counter()
    chunks,_=model.transcribe(pcm,language=lang,word_timestamps=True,beam_size=2,
                              condition_on_previous_text=False,vad_filter=True,
                              vad_parameters=dict(min_silence_duration_ms=650,speech_pad_ms=180))
    speech=[(w.word,round(w.start*1000),round(w.end*1000),float(w.probability))
            for seg in chunks for w in (seg.words or []) if normalize(w.word)]
    asr_time=time.perf_counter()-started
    links=anchors(words,speech)
    tok=Tokenizer(model.hf_tokenizer,True,task='transcribe',language=lang)
    details=dict(audio_id=track['audio_id'],language=lang,method=METHOD,hardware=hw,
        analyzed_ms=len(pcm)//16,asr_word_count=len(speech),source_words=len(words),vad_ms=spans,
        asr_seconds=round(asr_time,3),anchor_count=len(links),oom_reductions=0,offset_ms=offset,
        source_sha256=ed['sha256'],audio_sha256=track['audio_sha256'])
    jobs=[]
    for indices in groups(links,speech):
        if len(indices)<2:
            continue
        left,right=indices[0],indices[-1]
        lo=max(0,speech[links[left][0]][1]-140)
        hi=min(len(pcm)//16,speech[links[right][0]][2]+180)
        units=[tok.encode(' '+w[-1]) for w in words[left:right+1]]
        if hi-lo<200 or sum(map(len,units))>410 or any(not u for u in units):
            continue
        jobs.append((lo,hi,indices,units))
    def force(part):
        features=[]
        tokens=[]
        for lo,hi,_,units in part:
            path=cache/f'{lo}-{hi}.npy' if cache else None
            if path and path.exists():
                feat=np.load(path,allow_pickle=False)
            else:
                feat=model.feature_extractor(pcm[lo*16:hi*16])[:,:-1]
                if path:
                    path.parent.mkdir(exist_ok=True,parents=True)
                    with path.with_suffix('.part').open('wb') as stream:
                        np.save(stream,feat,allow_pickle=False)
                    os.replace(path.with_suffix('.part'),path)
            features.append(feat)
            tokens.append([token for u in units for token in u])
        encoded=model.encode(np.stack([pad_or_trim(f) for f in features]))
        # Gerçek referans token'ları. ASR sözcük zamanları yalnız pencere ve fark testi içindir.
        return model.model.align(encoded,tok.sot_sequence,tokens,[f.shape[-1] for f in features])
    rows=[]
    deltas=[]
    for (lo,hi,idx,units),alignment in zip(jobs,batches(jobs,hw['batch'],force,details)):
        path=np.asarray(alignment.alignments)
        jumps=np.pad(np.diff(path[:,0]),(1,0),constant_values=1).astype(bool)
        times=lo+np.rint(path[:,1][jumps]*1000/model.tokens_per_second).astype(int)
        boundaries=np.cumsum([0]+[len(u) for u in units])
        if boundaries[-1]>=len(times):
            continue
        for source in idx:
            i,similarity=links[source]
            _,heard_start,heard_end,_=speech[i]
            k=source-idx[0]
            a,b=boundaries[k:k+2]
            start,end=int(times[a]),int(times[b])
            prob=float(np.mean(alignment.text_token_probs[a:b]))
            delta=abs(start-heard_start)
            confidence=.65*similarity+.25*prob+.10*max(0,1-delta/500)
            if (not words[source][6] or not 50<=end-start<=3000 or delta>650 or
                abs(end-heard_end)>720 or confidence<.69 or
                not any(start<y and x<end for x,y in spans) or end>hi or start<lo or
                start+offset<0 or end+offset>track['duration_ms'] or
                (rows and rows[-1]['end_ms']>start+offset)):
                continue
            rows.append(make_row(track,ed,words[source],start+offset,end+offset,confidence,METHOD))
            deltas.append(delta)
    details.update(windows=len(jobs),candidate_count=len(rows),
                   omitted_source=len(words)-len(rows),processing_seconds=round(time.perf_counter()-started,3),
                   asr_dtw_start_delta_median_ms=float(np.median(deltas)) if deltas else None,
                   asr_dtw_start_delta_p95_ms=float(np.percentile(deltas,95)) if deltas else None)
    return rows,details
