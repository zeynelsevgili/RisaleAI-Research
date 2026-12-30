"""Create-only Drive bootstrap for the existing pilot/auth.py environment.
Only seed() bytes can be written. Never traverses a directory to upload files.
Production orchestration must provide a single writer. No credential in repo.
"""
import argparse,json,os,re,sys,uuid
from pathlib import Path
from baslat import seed, require
FOLDER='application/vnd.google-apps.folder'
FIELDS='id,name,mimeType,parents,shared,trashed,appProperties,size'
TAG={'risale_sync':'seed_v1'}
BASE='https://www.googleapis.com/'
ROOT='RisaleAI_Codex_Pilot'
CHILD='RisaleAI_Senkron_v1'

def valid_id(x):
    require(type(x)==str and bool(re.fullmatch('[A-Za-z0-9_-]{8,200}',x)),'invalid id')
    return x

def safe(obj,name,mime,parent=None):
    require(obj.get('name')==name and obj.get('mimeType')==mime and obj.get('shared') is False
            and obj.get('trashed') is False,'metadata mismatch')
    if parent:
        require(obj.get('parents')==[parent] and obj.get('appProperties',{}).get('risale_sync')==TAG['risale_sync'],'foreign object')
    return valid_id(obj['id'])

class Client:
    def __init__(self,headers):
        self.headers=headers

    def call(self,method,route,params,body=None,mime=None,raw=False):
        import requests
        h=dict(self.headers)
        if mime:h['Content-Type']=mime
        r=requests.request(method,BASE+route,params=params,headers=h,data=body,timeout=(8,25),allow_redirects=False)
        require(r.status_code==200,'Drive response')
        return r.content if raw else r.json()

    def account(self):
        return self.call('GET','drive/v3/about',{'fields':'user(emailAddress)'})['user']['emailAddress']
    def get(self,fid):
        return self.call('GET','drive/v3/files/'+valid_id(fid),{'fields':FIELDS})
    def find(self,parent,name):
        require(bool(re.fullmatch('[a-zA-Z0-9_.-]+',name)),'invalid name')
        q="'"+valid_id(parent)+"' in parents and trashed=false and name='"+name+"'"
        r=self.call('GET','drive/v3/files',{'q':q,'fields':'nextPageToken,incompleteSearch,files('+FIELDS+')','spaces':'drive','pageSize':10})
        require('files' in r and not r.get('nextPageToken') and not r.get('incompleteSearch') and len(r['files'])<=1,'ambiguous')
        return r['files'][0] if r['files'] else None
    def create(self,parent,name,b):
        kind=FOLDER if b is None else 'application/json'
        meta=json.dumps({'parents':[valid_id(parent)],'name':name,'mimeType':kind,'appProperties':TAG}).encode()
        if b is None:
            return self.call('POST','drive/v3/files',{'fields':FIELDS},meta,'application/json')
        require(seed().get(name)==b,'not allowlisted')
        key=uuid.uuid4().hex
        boundary=b'--'+key.encode()
        payload=b''.join(boundary+b'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'+part+b'\r\n' for part in (meta,b))+boundary+b'--\r\n'
        return self.call('POST','upload/drive/v3/files',{'uploadType':'multipart','fields':FIELDS},payload,'multipart/related; boundary='+key)
    def read(self,fid):
        return self.call('GET','drive/v3/files/'+valid_id(fid),{'alt':'media'},raw=True)

def ensure(api,parent,name,b=None):
    mime=FOLDER if b is None else 'application/json'
    obj=api.find(parent,name)
    created=not obj
    if created:obj=api.create(parent,name,b)
    ident=safe(obj,name,mime,parent)
    if created:
        confirmed=api.find(parent,name)
        require(confirmed is not None and safe(confirmed,name,mime,parent)==ident,'recheck before retry')
    if b is not None:
        require(int(obj.get('size',-1))==len(b) and api.read(ident)==b,'payload mismatch')
    return ident,created

def setup(api,root,account):
    valid_id(root)
    require(bool(account) and api.account().casefold()==account.casefold(),'unexpected account')
    require(safe(api.get(root),ROOT,FOLDER)==root,'unexpected parent')
    folder,created=ensure(api,root,CHILD)
    nf=int(created);new=0;inputs=seed()
    for name in json.loads(inputs['plan.json'])['folders']:
        fid,created=ensure(api,folder,name)
        nf+=int(created)
        if name=='00_Girdi':
            for fn,b in inputs.items():
                _,created=ensure(api,fid,fn,b)
                new+=int(created)
    return {'status':'SEED_VERIFIED','new_folders':nf,'new_files':new,'verified_files':len(inputs)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true',help='create missing synthetic files after validation')
    args=p.parse_args()
    if not args.apply:
        print('DRY_RUN',CHILD,', '.join(seed()))
        return
    root=os.environ.get('RISALE_SYNC_FOLDER','')
    email=os.environ.get('RISALE_SYNC_EMAIL','')
    require(root and email,'missing private session selectors')
    repo=Path(__file__).resolve().parents[1]
    require((repo/'pilot/auth.py').is_file(),'pilot/auth.py unavailable')
    sys.path.insert(0,str(repo))
    from pilot.auth import drive
    print(json.dumps(setup(Client(drive()),root,email)))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('SETUP_INCOMPLETE',type(e).__name__,file=sys.stderr)
        sys.exit(2)
