import unittest,tempfile
from pathlib import Path
from olcum import text_scores,timing,joint,progress
from baslat import write_seed,seed

class IndependentTests(unittest.TestCase):
    def test_isabet(self):
        m=text_scores(3,1,2,4,1)
        self.assertEqual(m['precision'],.75)
        self.assertEqual(m['coverage'],4/6)
        self.assertEqual(m['correct_over_all'],.5)
        self.assertEqual(m['false_link_rate'],.25)
    def test_bos(self):
        self.assertIsNone(text_scores(0,0,2)['precision'])
        self.assertIsNone(timing([],[])['p95_abs_ms'])
        self.assertIsNone(joint([],[])['joint_accuracy'])
        self.assertIsNone(progress(100,None)['fraction'])
    def test_zaman(self):
        z=timing([100,400,800,1500],[160,None,700,1800])
        self.assertEqual([z['p95_abs_ms'],z['median_abs_ms'],z['within_all']],[300,100,.5])
    def test_yuzdelik(self):
        self.assertEqual(timing([0]*20,list(range(1,21)))['p95_abs_ms'],19)
    def test_birlikte(self):
        self.assertEqual(joint([False,True],[True,False])['joint_accuracy'],0)
    def test_yanlis_girdi(self):
        for fn,args in [(text_scores,(2,1,-1)),(timing,([11],[2,3])),(progress,(9,8)),
                        (joint,([True],[0])),(text_scores,(2,2,2,0,1)),(timing,([3],[-1]))]:
            with self.assertRaises(ValueError):fn(*args)
    def test_farkli_dosyayi_koru(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write_seed(p);write_seed(p)
            self.assertEqual(len(list(p.iterdir())),len(seed()))
            f=p/'plan.json';f.write_bytes(b'modified')
            with self.assertRaises(ValueError):write_seed(p)
            self.assertEqual(f.read_bytes(),b'modified')
if __name__=='__main__':unittest.main()
