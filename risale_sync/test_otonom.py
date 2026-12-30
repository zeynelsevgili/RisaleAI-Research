import unittest,tempfile
from pathlib import Path
from otonom import work,example_job,lock,version
class Queue(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name)
        self.out=self.base/('fixture-'+version()[:20])
    def test_resume(self):
        a=work(self.base,steps=1);self.assertEqual(a['done'],1)
        b=work(self.base);self.assertEqual(b['status'],'FIXTURE_COMPLETE')
        self.assertEqual(b['jobs'],work(self.base)['jobs'])
        self.assertTrue(all(t['attempts']==1 for t in b['jobs'].values()))
    def test_transient(self):
        def fail(k,p):
            if k=='text':raise TimeoutError()
            return example_job(k,p)
        a=work(self.base,job=fail,now=lambda:0)
        self.assertEqual(a['jobs']['audio']['status'],'DONE')
        self.assertEqual(a['status'],'RETRY')
        self.assertEqual(work(self.base,now=lambda:15)['done'],1)
        self.assertEqual(work(self.base,now=lambda:31)['status'],'FIXTURE_COMPLETE')
    def test_bounded(self):
        def fail(k,p):raise TimeoutError()
        for n in [0,31,92,200]:
            r=work(self.base,job=fail,now=lambda:n)
        self.assertEqual(r['jobs']['text']['attempts'],3)
        self.assertEqual(r['status'],'ATTENTION')
    def test_no_dependency(self):
        def fail(k,p):
            if k=='text':raise ValueError('no')
            return example_job(k,p)
        r=work(self.base,job=fail)
        self.assertEqual(r['jobs']['audio']['status'],'DONE')
        self.assertEqual(r['jobs']['joint']['status'],'PENDING')
        self.assertEqual(r['status'],'ATTENTION')
    def test_corrupt(self):
        work(self.base)
        (self.out/'text.json').write_text('{}')
        with self.assertRaises(ValueError):work(self.base)
    def test_lock(self):
        with lock(self.out):
            with self.assertRaises(RuntimeError):work(self.base)
    def test_interrupted_ack(self):
        def checkpoint(folder,s):
            if s['done']==1:raise TimeoutError()
        with self.assertRaises(TimeoutError):work(self.base,checkpoint=checkpoint)
        b=work(self.base)
        self.assertEqual(b['done'],4)
        self.assertEqual(b['jobs']['text']['attempts'],1)
if __name__=='__main__':unittest.main()
