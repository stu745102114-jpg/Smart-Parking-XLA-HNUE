"""Các mô hình nhẹ chạy CPU; chọn tham số bằng Validation, không dùng Test."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from .xu_ly_anh import cat_roi,dac_trung

def fit_svm(x,y,c):
    m=make_pipeline(StandardScaler(),LinearSVC(C=c,class_weight='balanced',dual='auto',max_iter=5000,random_state=42)); m.fit(x,y); return m

def scores(model,x,edge):
    return np.asarray(edge)*model.get('sign',1) if model['kind']=='opencv' else model['estimator'].decision_function(x)

def du_doan(anh,slots,model,margin=0.):
    X=[]; E=[]
    for s in slots:
        h,e=dac_trung(cat_roi(anh,s['poly']),model['mode']); X.append(h); E.append(e)
    if not X: raise ValueError('Không có ô đỗ')
    sc=scores(model,np.asarray(X),E); d=sc-model['threshold']; pred=np.where(d>=0,1,0); pred[np.abs(d)<margin]=-1
    return [dict(id=s['id'],poly=s['poly'],pred=int(p),score=float(v),distance=float(t)) for s,p,v,t in zip(slots,pred,sc,d)]
