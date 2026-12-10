"""Train/Validation only; test is never read for choosing a model."""
import argparse, time, json
from pathlib import Path
import numpy as np, pandas as pd, joblib, sklearn
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,kiem_tra_manifest,ma_hash,luu_json
from ma_nguon.xu_ly_anh import cat_roi,dac_trung
from ma_nguon.mo_hinh import fit_svm,scores
from ma_nguon.danh_gia import chi_so

def trich(mf,frames,mode,known_only=False):
    X=[]; E=[]; rows=[]
    for i,r in enumerate(frames):
        a=doc_anh(duong_dan_anh(mf,r))
        if a.shape[:2]!=(r['height'],r['width']): raise ValueError('Kich thuoc khong khop '+r['id'])
        for s in r['slots']:
            if known_only and s['y'] not in (0,1): continue
            h,e=dac_trung(cat_roi(a,s['poly']),mode); X.append(h); E.append(e); rows.append(dict(frame=r['id'],y=s['y'],slot=s['id']))
        if (i+1)%20==0: print(f'  {mode}: {i+1}/{len(frames)} anh',flush=True)
    if not X: raise ValueError('Khong co mau co nhan')
    return np.asarray(X),np.asarray(E),rows

def rank(m): return (m['macro_f1'],m['accuracy'],m['recall'])

def threshold_search(model,X,E,rows):
    sc=scores(model,X,E); best=None
    thresholds=np.unique(np.r_[np.quantile(sc,np.linspace(0,1,41)),0,sc.min()-1e-5,sc.max()+1e-5])
    for t in thresholds:
        pred=(sc>=t).astype(int); met=chi_so([dict(r,pred=int(p)) for r,p in zip(rows,pred)])
        if best is None or rank(met)>rank(best[1]): best=(float(t),met)
    return best

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--nhan',type=Path,default=ROOT/'du_lieu'/'pklot'/'nhan.json'); ap.add_argument('--out',type=Path); args=ap.parse_args(); mf=args.nhan.resolve(); data=doc_json(mf); kiem_tra_manifest(data)
    out=args.out or ROOT/'mo_hinh'/data['kind']; out.mkdir(parents=True,exist_ok=True)
    train=[r for r in data['frames'] if r['split']=='train']; val=[r for r in data['frames'] if r['split']=='validation']; candidates=[]; summaries=[]
    for mode in ('goc','clahe','gaussian'):
        print('Trich dac trung:',mode,flush=True); X,E,tr=trich(mf,train,mode,known_only=True); V,F,vr=trich(mf,val,mode); y=np.array([r['y'] for r in tr]); vy={r['y'] for r in vr if r['y'] in (0,1)}
        if len(set(y))!=2 or len(vy)!=2: raise ValueError('Train/Validation can ca hai lop')
        models=[dict(kind='opencv',mode=mode,sign=sg,name=f'OpenCV {mode} sign={sg}') for sg in (1,-1)]
        for c in (.01,.1,1.): models.append(dict(kind='hog_svm',mode=mode,estimator=fit_svm(X,y,c),name=f'HOG SVM {mode} C={c}',C=c))
        for m in models:
            t,met=threshold_search(m,V,F,vr); m['threshold']=t; candidates.append((m,met)); summaries.append(dict(name=m['name'],threshold=t,**met)); print(m['name'],round(met['accuracy']*100,2),'%',flush=True)
    # Freeze one OpenCV baseline and one HOG/SVM candidate; choose main by Macro F1.
    selected={}
    for kind in ('opencv','hog_svm'):
        m,met=max((p for p in candidates if p[0]['kind']==kind),key=lambda p:rank(p[1])); joblib.dump(m,out/f'{kind}.joblib',compress=3); selected[kind]=dict(name=m['name'],metrics=met,sha256=ma_hash(out/f'{kind}.joblib'))
    main_kind=max(selected,key=lambda k:rank(selected[k]['metrics'])); config=dict(version=1,dataset_kind=data['kind'],manifest_sha256=ma_hash(mf),sklearn_version=sklearn.__version__,main=main_kind,models=selected,n_train=len(train),n_validation=len(val))
    luu_json(out/'cau_hinh.json',config); pd.DataFrame(summaries).to_csv(out/'so_sanh_validation.csv',index=False,encoding='utf-8-sig'); print('VALIDATION:',json.dumps(selected,ensure_ascii=False)); print('Da khoa cau hinh. Chua phai ket qua Test.',out)
if __name__=='__main__': main()
