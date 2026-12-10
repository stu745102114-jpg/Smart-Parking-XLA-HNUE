import unittest,tempfile,json
from pathlib import Path
import cv2,numpy as np,joblib
from ma_nguon.du_lieu import ROOT,doc_xml,hop_le,tach_ngay,chon_anh,kiem_tra_manifest,doc_json,doc_anh,ma_hash
from ma_nguon.xu_ly_anh import cat_roi,tien_xu_ly,dac_trung,ve_ket_qua
from ma_nguon.mo_hinh import fit_svm,du_doan
from ma_nguon.danh_gia import chi_so
from tai_du_lieu import hf_slots,original_metadata

class Tests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((240,240,3),np.uint8); self.p=[[20,20],[100,20],[100,160],[20,160]]
    def test_roi(self):
        a=cat_roi(self.a,self.p); self.assertEqual(a.shape,(128,128,3))
        self.assertFalse(hop_le([[-1,0],[10,20],[40,5]],240,240))
        with self.assertRaises(ValueError): cat_roi(self.a,[[0,0],[1,0],[2,0]])
    def test_hog(self):
        for mode in ('goc','clahe','gaussian'):
            h,e=dac_trung(cat_roi(self.a,self.p),mode); self.assertEqual(h.shape,(8100,)); self.assertTrue(np.isfinite(h).all()); self.assertTrue(np.isfinite(e))
    def test_xml(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.xml'; p.write_text('<parking><space id="1" occupied="0"><contour><point x="20" y="20"/><point x="100" y="20"/><point x="100" y="160"/><point x="20" y="160"/></contour></space><space id="2"><rotatedRect><center x="100" y="100"/><size w="40" h="80"/><angle d="-15"/></rotatedRect></space></parking>'); r=doc_xml(p); self.assertEqual([s['y'] for s in r],[0,None]); self.assertEqual(len(r[1]['poly']),4)
    def test_hf_slots(self):
        r=hf_slots([{'space_id':1,'occupancy_status':'occupied','points':[[[.1,.1],[.3,.1],[.3,.4],[.1,.4]]]},{'space_id':2,'occupancy_status':'not occupied','points':[[.4,.1],[.6,.1],[.6,.4],[.4,.4]]},{'space_id':3,'occupancy_status':'unknown','points':[[[.6,.6],[.8,.6],[.8,.8],[.6,.8]]]}],1000,500)
        self.assertEqual([x['y'] for x in r],[1,0,None]); self.assertEqual(r[0]['poly'][0],[100,50])
    def test_split(self):
        a=[dict(key=f'{i}_{j}',date=f'2020-01-{i+1:02}',weather='sunny') for i in range(10) for j in range(8)]; b=chon_anh(tach_ngay(a),(10,4,5)); self.assertEqual(len(b),19)
        for day in {x['date'] for x in b}: self.assertEqual(len({x['split'] for x in b if x['date']==day}),1)
        self.assertEqual(b,chon_anh(tach_ngay(a),(10,4,5)))
    def test_manifest(self):
        m=doc_json(ROOT/'du_lieu/mo_phong/nhan.json'); self.assertTrue(kiem_tra_manifest(m)); m['frames'][0]['split']='test'
        with self.assertRaises(ValueError): kiem_tra_manifest(m)
    def test_metrics(self):
        # same total but wrong locations: not equal to exact slots
        rows=[dict(frame='a',y=0,pred=1),dict(frame='a',y=1,pred=0),dict(frame='b',y=1,pred=1),dict(frame='b',y=0,pred=0)]
        m=chi_so(rows); self.assertEqual(m['accuracy'],.5); self.assertEqual(m['exact_count'],1); self.assertEqual(m['exact_slots'],.5)
    def test_unknown(self):
        m=chi_so([dict(frame='a',y=1,pred=-1),dict(frame='a',y=0,pred=0),dict(frame='b',y=None,pred=0)])
        self.assertEqual(m['accuracy'],.5); self.assertEqual(m['coverage'],.5); self.assertEqual(m['recall'],0); self.assertEqual(m['n_frames_complete'],1)
    def test_svm(self):
        x=np.array([[0,0],[0,1],[1,0],[1,1]],np.float32); m=fit_svm(x,[0,0,1,1],1.); self.assertEqual(list(m.predict(x)),[0,0,1,1])
    def test_demo_model(self):
        md=ROOT/'mo_hinh/mo_phong'; cfg=doc_json(md/'cau_hinh.json'); mf=ROOT/'du_lieu/mo_phong/nhan.json'; self.assertEqual(cfg['manifest_sha256'],ma_hash(mf)); r=doc_json(mf)['frames'][-1]; a=doc_anh(mf.parent/r['image']);
        for k in cfg['models']:
            p=md/f'{k}.joblib'; self.assertEqual(ma_hash(p),cfg['models'][k]['sha256']); m=joblib.load(p); rr=du_doan(a,r['slots'],m); self.assertEqual(len(rr),12); self.assertTrue(all(x['pred'] in (0,1) for x in rr)); self.assertEqual(ve_ket_qua(a,rr).shape,a.shape)
    def test_manual_import(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'PKLot'/'UFPR04'/'Sunny'/'2012-12-01'; p.mkdir(parents=True); f=p/'2012-12-01_09_00_00.xml'; f.write_text('<parking/>'); f.with_suffix('.jpg').write_bytes(b'fixture'); self.assertEqual(original_metadata(d,'UFPR04')[0]['date'],'2012-12-01')
    def test_all_rejected(self):
        m={'kind':'opencv','mode':'goc','threshold':0.,'sign':1}; r=du_doan(self.a,[dict(id='x',poly=self.p)],m,margin=1.); self.assertEqual(r[0]['pred'],-1)
if __name__=='__main__': unittest.main()
