"""Chỉ số theo ô và theo ảnh; từ chối dự đoán vẫn tính là chưa đúng."""
import numpy as np
from collections import defaultdict

def chi_so(rows):
    known=[r for r in rows if r.get('y') in (0,1)]
    if not known: raise ValueError('Không có nhãn chuẩn')
    y=np.array([r['y'] for r in known]); p=np.array([r['pred'] for r in known]); n=len(y)
    def div(a,b): return float(a/b) if b else 0.
    tp=int(np.sum((y==1)&(p==1))); tn=int(np.sum((y==0)&(p==0))); fp=int(np.sum((y==0)&(p==1))); fn=int(np.sum((y==1)&(p==0))); u1=int(np.sum((y==1)&(p==-1))); u0=int(np.sum((y==0)&(p==-1)))
    pr=div(tp,tp+fp); re=div(tp,tp+fn+u1); f1=div(2*pr*re,pr+re)
    pr0=div(tn,tn+fn); re0=div(tn,tn+fp+u0); f0=div(2*pr0*re0,pr0+re0)
    frames=defaultdict(list)
    for r in rows: frames[r['frame']].append(r)
    # Không đánh giá 'đúng cả bãi' nếu ảnh còn ô không có nhãn.
    complete=[a for a in frames.values() if all(r.get('y') in (0,1) for r in a)]
    errors=[abs(sum(r['y']==0 for r in a)-sum(r['pred']==0 for r in a)) for a in complete]
    exact=[all(r['pred']==r['y'] for r in a) for a in complete]
    return dict(n_slots=n,n_frames=len(frames),n_frames_complete=len(complete),accuracy=div(tp+tn,n),precision=pr,recall=re,f1=f1,macro_f1=(f1+f0)/2,recall_trong=re0,coverage=div(n-u0-u1,n),false_free_rate=div(fn,tp+fn+u1),tp=tp,tn=tn,fp=fp,fn=fn,unknown_busy=u1,unknown_free=u0,mae_free=float(np.mean(errors)) if errors else None,exact_count=div(sum(e==0 for e in errors),len(errors)) if errors else None,exact_slots=div(sum(exact),len(exact)) if exact else None)
