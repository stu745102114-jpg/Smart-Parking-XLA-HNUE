"""Kiểm thử hai phương pháp đã khóa. Xuất CSV, JSON, biểu đồ và tối đa 8 ảnh lỗi."""
import argparse, time
from datetime import datetime
from pathlib import Path
import pandas as pd, joblib, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,kiem_tra_manifest,ma_hash,luu_json,ghi_anh
from ma_nguon.mo_hinh import du_doan
from ma_nguon.xu_ly_anh import ve_ket_qua
from ma_nguon.danh_gia import chi_so

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--nhan',type=Path,default=ROOT/'du_lieu'/'pklot'/'nhan.json'); ap.add_argument('--model-dir',type=Path); ap.add_argument('--split',choices=['test','validation'],default='test'); args=ap.parse_args(); mf=args.nhan.resolve(); data=doc_json(mf); kiem_tra_manifest(data)
    md=args.model_dir or ROOT/'mo_hinh'/data['kind']; cfg=doc_json(md/'cau_hinh.json');
    if cfg['manifest_sha256']!=ma_hash(mf): raise ValueError('Manifest da thay doi; khong dung cau hinh cu')
    out=ROOT/'ket_qua'/f'{data["kind"]}_{args.split}_{datetime.now():%Y%m%d_%H%M%S_%f}'; out.mkdir(parents=True); summary=[]; details=[]
    frames=[r for r in data['frames'] if r['split']==args.split]
    for kind,info in cfg['models'].items():
        p=md/f'{kind}.joblib'
        if ma_hash(p)!=info['sha256']: raise ValueError('Trong so khong khop cau hinh khoa')
        m=joblib.load(p); rows=[]; errors=[]; times=[]
        for i,r in enumerate(frames,1):
            a=doc_anh(duong_dan_anh(mf,r)); t=time.perf_counter(); preds=du_doan(a,r['slots'],m); times.append((time.perf_counter()-t)*1000)
            truth={s['id']:s['y'] for s in r['slots']}; rr=[dict(frame=r['id'],camera=r['camera'],date=r['date'],weather=r['weather'],y=truth[x['id']],**x) for x in preds]; rows+=rr
            known=[x for x in rr if x['y'] in (0,1)]; err=sum(x['pred']!=x['y'] for x in known); errors.append((err,r,rr)); print(f'{kind}: {i}/{len(frames)}',flush=True)
        met=chi_so(rows); summary.append(dict(method=kind,model=m['name'],mean_ms=float(np.mean(times)),**met)); details.extend(dict(method=kind,**{k:v for k,v in x.items() if k!='poly'}) for x in rows)
        for err,r,rr in sorted(errors,key=lambda v:(-v[0],v[1]['id']))[:8]:
            a=doc_anh(duong_dan_anh(mf,r)); gt=[dict(x,pred=x['y'] if x['y'] in (0,1) else -1) for x in rr]; left=ve_ket_qua(a,gt); right=ve_ket_qua(a,rr); both=np.hstack([left,right]); cvlabel=f'{kind} - GT | PRED, errors={err}'; import cv2; cv2.putText(both,cvlabel,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2); ghi_anh(out/'anh_doi_chieu'/f'{kind}_{r["id"]}.jpg',both)
    pd.DataFrame(summary).to_csv(out/'tong_hop.csv',index=False,encoding='utf-8-sig'); pd.DataFrame(details).to_csv(out/'chi_tiet.csv',index=False,encoding='utf-8-sig'); luu_json(out/'tong_hop.json',dict(dataset=data['kind'],source=data['source'],split=args.split,main=cfg['main'],results=summary)); luu_json(out/'cau_hinh_da_dung.json',cfg)
    df=pd.DataFrame(summary).set_index('method'); ax=(100*df[['accuracy','macro_f1','recall']]).plot.bar(rot=0,figsize=(8,4)); ax.set_ylim(0,100); ax.set_ylabel('%'); ax.set_title(f'{data["kind"]} / {args.split}'); plt.tight_layout(); plt.savefig(out/'bieu_do.png',dpi=150); plt.close()
    print(df[['accuracy','macro_f1','recall','mae_free','exact_slots']].to_string()); print('Ket qua:',out)
if __name__=='__main__': main()
