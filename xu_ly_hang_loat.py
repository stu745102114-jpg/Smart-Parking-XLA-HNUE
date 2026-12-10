"""Kiểm thử hàng loạt: dùng nguyên thuật toán và chỉ số dự án gốc."""
import time
import json
import io
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from ma_nguon.du_lieu import doc_anh,duong_dan_anh
from ma_nguon.mo_hinh import du_doan
from ma_nguon.danh_gia import chi_so
from ma_nguon.xu_ly_anh import ve_ket_qua


def chay_hang_loat(mf, frames, models, progress=None):
    """Không huấn luyện/đổi ngưỡng. Nhãn chỉ dùng sau khi dự đoán."""
    if not frames or not models:
        raise ValueError('Cần chọn ảnh và phương pháp.')
    details, per_image, summary = [], [], []
    total = len(frames)*len(models)
    done = 0
    for method, model in models.items():
        rows, times = [], []
        for f in frames:
            a = doc_anh(duong_dan_anh(mf,f))
            if a.shape[:2] != (f['height'],f['width']):
                raise ValueError(f'Kích thước ảnh không khớp nhãn: {f["id"]}')
            t = time.perf_counter()
            rr = du_doan(a,f['slots'],model,margin=0.)
            ms = (time.perf_counter()-t)*1000
            truth = {s['id']:s.get('y') for s in f['slots']}
            one = [dict(frame=f['id'],camera=f['camera'],date=f['date'],weather=f['weather'],y=truth[x['id']],**x) for x in rr]
            rows.extend(one); times.append(ms)
            known = [x for x in one if x['y'] in (0,1)]
            err = sum(x['pred']!=x['y'] for x in known)
            per_image.append(dict(method=method,frame=f['id'],date=f['date'],weather=f['weather'],n_slots=len(one),known=len(known),free=sum(x['pred']==0 for x in one),busy=sum(x['pred']==1 for x in one),unknown=sum(x['pred']==-1 for x in one),errors=err,accuracy=(len(known)-err)/len(known) if known else None,complete=len(known)==len(one),ms=ms))
            done+=1
            if progress: progress(done,total,method,f['id'])
        met=chi_so(rows)
        summary.append(dict(method=method,model=model['name'],mean_ms=float(np.mean(times)),**met))
        details.extend(dict(method=method,**x) for x in rows)
    return dict(summary=summary,details=details,per_image=per_image)


def anh_doi_chieu(mf, frame, rows):
    a=doc_anh(duong_dan_anh(mf,frame))
    gt=[dict(x,pred=x['y'] if x['y'] in (0,1) else -1) for x in rows]
    return a,ve_ket_qua(a,gt),ve_ket_qua(a,rows)


def csv_bytes(rows):
    return pd.DataFrame(rows).drop(columns=['poly'],errors='ignore').to_csv(index=False).encode('utf-8-sig')


def zip_ket_qua(result, context, cfg, mf, frames, max_examples=8):
    """Xuất số liệu toàn lượt và tối đa 8 ảnh lỗi/phương pháp; không chứa mô hình."""
    buf=io.BytesIO(); fmap={f['id']:f for f in frames}
    by_frame={}
    for r in result['details']:
        by_frame.setdefault((r['method'],r['frame']),[]).append(r)
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for name,key in [('tong_hop.csv','summary'),('chi_tiet.csv','details'),('theo_anh.csv','per_image')]:
            z.writestr(name,csv_bytes(result[key]))
        z.writestr('tong_hop.json',json.dumps(dict(context,results=result['summary']),ensure_ascii=False,indent=2))
        z.writestr('cau_hinh_da_dung.json',json.dumps(cfg,ensure_ascii=False,indent=2))
        chart=Figure(figsize=(9,4),layout='constrained'); ax=chart.subplots()
        table=pd.DataFrame(result['summary']).set_index('method')
        (table[['accuracy','macro_f1','recall','exact_slots']]*100).T.plot.bar(ax=ax,rot=0)
        ax.set_ylim(0,100); ax.set_ylabel('%'); ax.set_title('So sanh ket qua kiem thu'); ax.legend()
        image=io.BytesIO(); chart.savefig(image,format='png',dpi=140); z.writestr('bieu_do.png',image.getvalue())
        # Lưu danh sách ảnh để tái lập chính xác lượt đánh giá.
        z.writestr('danh_sach_anh.json',json.dumps([dict(id=f['id'],date=f['date'],image=f['image']) for f in frames],ensure_ascii=False,indent=2))
        for m in {x['method'] for x in result['summary']}:
            errs=sorted((x for x in result['per_image'] if x['method']==m and x['errors']>0),key=lambda x:(-x['errors'],x['frame']))[:max_examples]
            for i,x in enumerate(errs,1):
                _,gt,pred=anh_doi_chieu(mf,fmap[x['frame']],by_frame[(m,x['frame'])])
                a=np.hstack([gt,pred]); cv2.putText(a,'GT | PRED',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
                ok,b=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,90]);
                if ok: z.writestr(f'anh_doi_chieu/{m}_{i:02}.jpg',b.tobytes())
    return buf.getvalue()
