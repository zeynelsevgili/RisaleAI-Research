"""Yalnız katalogdaki HTTPS uçları. HEAD asla GET isteğine düşmez."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from urllib.parse import urljoin, urlsplit
import requests

HOSTS = {'www.rnknesriyat.com','rnknesriyat.com','anchor.fm','d3ctxlq1ktw2nl.cloudfront.net',
         'nurderyasi.com','risale-audio.de'}
_local = threading.local()
_lock = threading.Lock()
_next = {}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for chunk in iter(lambda: fp.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.writing')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    os.replace(tmp,path)

def request(url, method='HEAD', extra=None):
    if not hasattr(_local,'session'):
        _local.session=requests.Session()
    for _ in range(5):
        part=urlsplit(url)
        host=part.hostname
        if part.scheme!='https' or host not in HOSTS or part.username or part.password or part.port not in (None,443):
            raise ValueError('Katalog dışında yönlendirme')
        with _lock:
            now=time.monotonic()
            start=max(_next.get(host,0),now)
            _next[host]=start+0.26
        time.sleep(max(0,start-time.monotonic()))
        r=_local.session.request(method,url,allow_redirects=False,stream=True,
             headers={'User-Agent':'RisaleAI-Catalog-Validation/1.0','Accept-Encoding':'identity',**(extra or {})},
             timeout=(6,18))
        if r.status_code==429:
            with _lock:
                _next[host]=max(_next[host],time.monotonic()+30)
        if not r.is_redirect:
            return r
        url=urljoin(url,r.headers['Location'])
        r.close()
    raise ValueError('Fazla yönlendirme')

def probe(row):
    info=dict(audio_id=row['id'],checked_utc=datetime.now(timezone.utc).isoformat(),method='HEAD',
              read_bytes=0,status=0,match=False)
    try:
        with request(row['url']) as r:
            n=int(r.headers.get('Content-Length','0') or 0)
            mime=r.headers.get('Content-Type','').split(';')[0].strip().lower()
            info.update(status=r.status_code,host=urlsplit(r.url).hostname,bytes=n,mime=mime,
                match=r.status_code in (200,206) and n>0 and n==row.get('bytes') and
                      (mime.startswith('audio/') or mime in ('application/octet-stream','video/mp4')))
    except (requests.RequestException,ValueError,OSError) as e:
        info['error']=type(e).__name__
    return info

def verify_heads(rows, output, again=False):
    output=Path(output)
    old={} if again or not output.exists() else {x['audio_id']:x for x in
        (json.loads(s) for s in output.read_text('utf8').splitlines() if s.strip())}
    output.parent.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool, output.open('w' if again else 'a',encoding='utf8') as fp:
        tasks=[pool.submit(probe,r) for r in rows if r['id'] not in old]
        for task in as_completed(tasks):
            result=task.result()
            fp.write(json.dumps(result,ensure_ascii=False)+'\n')
            fp.flush()
            old[result['audio_id']]=result
    return old

def fetch(row, root, permission):
    """Dışarıdan izin ve içerik özeti gerekir. Ağsız kopya da tam denetlenir."""
    key=row['audio_id']
    expected=permission.get('audio_sha256') or row.get('audio_sha256')
    if not (permission.get('authorized') is True and permission.get('audio_id')==key
            and permission.get('allow_download') is True and re.fullmatch('[a-f0-9]{64}',expected or '')):
        raise PermissionError('İzin ve güvenilir ses SHA-256 gerekli')
    if not re.fullmatch('audio:[a-f0-9]{20}',key) or row['kind'] not in ('mp3','m4a'):
        raise ValueError('Kimlik veya biçim')
    if row.get('audio_sha256') and expected!=row['audio_sha256']:
        raise ValueError('Bilinen kayıt özeti değiştirilemez')
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    dest=root/(key[6:]+'.'+row['kind'])
    if dest.exists():
        if digest(dest)!=expected or dest.stat().st_size!=row['bytes']:
            raise ValueError('Yerel ses özeti farklı')
        return dest
    tmp=dest.with_suffix('.part')
    size=row['bytes']
    if size<=0 or shutil.disk_usage(root).free<size+256*2**20:
        raise OSError('Yetersiz disk alanı veya geçersiz boyut')
    for attempt in range(4):
        offset=tmp.stat().st_size if tmp.exists() else 0
        if offset>=size:
            if offset==size and digest(tmp)==expected:
                os.replace(tmp,dest)
                return dest
            tmp.unlink()
            offset=0
        try:
            with request(row['url'],'GET',{'Range':f'bytes={offset}-'} if offset else {}) as r:
                if r.status_code==416 and offset:
                    tmp.unlink()
                    continue
                if r.status_code in (429,500,502,503,504):
                    raise requests.ConnectionError(f'HTTP {r.status_code}')
                if r.status_code not in (200,206) or r.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError(f'Beklenmeyen HTTP yanıtı {r.status_code}')
                if r.status_code==206 and r.headers.get('Content-Range')!=f'bytes {offset}-{size-1}/{size}':
                    raise ValueError('Sunucu aralığı tutarsız')
                if r.status_code==200:
                    offset=0
                if int(r.headers.get('Content-Length',size-offset))!=size-offset:
                    raise ValueError('Dosya boyutu değişmiş')
                with tmp.open('ab' if offset else 'wb') as fp:
                    for data in r.iter_content(65536):
                        if fp.tell()+len(data)>size:
                            raise ValueError('Boyut aşımı')
                        fp.write(data)
            if tmp.stat().st_size!=size:
                raise requests.ConnectionError('Kesilen aktarım')
            if digest(tmp)!=expected:
                tmp.unlink()
                raise ValueError('Ses özeti farklı')
            os.replace(tmp,dest)
            return dest
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(2**attempt)
    raise OSError('İndirme tamamlanamadı')
