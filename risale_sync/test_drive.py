from drive_hazirla import setup,ROOT,FOLDER,TAG
import unittest

class Mock:
    def __init__(self):
        self.items={};self.files={};self.shared=False
    def account(self):return 'fixture'
    def get(self,k):return dict(id=k,name=ROOT,ownedByMe=True,shared=self.shared,trashed=False,mimeType=FOLDER)
    def find(self,parent,name):return self.items.get((parent,name))
    def create(self,parent,name,b):
        i='synthetic'+str(len(self.items))
        obj=dict(id=i,parents=[parent],appProperties=TAG.copy(),name=name,ownedByMe=True,shared=False,trashed=False,
                 mimeType=FOLDER if b is None else 'application/json',size=len(b or b''))
        self.items[parent,name]=obj
        if b is not None:self.files[i]=b
        return obj
    def read(self,i):return self.files[i]
class SetupTest(unittest.TestCase):
    def test_resume(self):
        m=Mock()
        self.assertEqual(setup(m,'fixture_root','fixture')['new_files'],3)
        self.assertEqual(setup(m,'fixture_root','fixture')['new_files'],0)
        self.assertEqual(len(m.items),10)
    def test_shared(self):
        m=Mock();m.shared=True
        with self.assertRaises(ValueError):setup(m,'fixture_root','fixture')
        self.assertEqual(m.items,{})
    def test_account(self):
        m=Mock()
        with self.assertRaises(ValueError):setup(m,'fixture_root','other')
        self.assertEqual(m.items,{})
    def test_foreign(self):
        m=Mock();setup(m,'fixture_root','fixture')
        next(iter(m.items.values()))['appProperties']={}
        with self.assertRaises(ValueError):setup(m,'fixture_root','fixture')
    def test_wrong_bytes(self):
        m=Mock();setup(m,'fixture_root','fixture')
        k=next(iter(m.files));m.files[k]=b'broken'
        with self.assertRaises(ValueError):setup(m,'fixture_root','fixture')
        self.assertEqual(m.files[k],b'broken')
if __name__=='__main__':unittest.main()
