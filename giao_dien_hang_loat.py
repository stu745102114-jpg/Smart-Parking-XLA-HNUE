"""Trang Streamlit kiểm thử hàng loạt, không sửa mô hình/dữ liệu."""
import hashlib
import json
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from ma_nguon.du_lieu import ma_hash,kiem_tra_manifest
from xu_ly_hang_loat import chay_hang_loat,anh_doi_chieu,csv_bytes,zip_ket_qua

NAMES={'opencv':'OpenCV truyền thống','hog_svm':'HOG + SVM'}
STATES={0:'Trống',1:'Có xe',-1:'Chưa xác định'}


def trang_hang_loat(mf,md,data,cfg,kind,load_model):
    st.header('Kiểm thử và thống kê hàng loạt')
    st.caption('Dùng mô hình đã khóa, biên không chắc chắn = 0 như kiểm thử CMD. Không huấn luyện lại.')
    kiem_tra_manifest(data)
    split=st.radio('Tập đánh giá',['test','validation','train'],horizontal=True,format_func=lambda s:{'test':'Test – kiểm thử','validation':'Validation – hiệu chỉnh','train':'Train – huấn luyện'}[s])
    if split!='test': st.warning('Kết quả này không phải kết quả Test độc lập.')
    all_frames=[f for f in data['frames'] if f['split']==split]
    if not all_frames: st.warning('Tập ảnh rỗng.'); return
    opts=sorted(set([n for n in (10,20,50,100) if n<len(all_frames)]+[len(all_frames)]))
    n=st.selectbox('Số ảnh cần chạy',opts,index=len(opts)-1,format_func=lambda n:f'Toàn bộ ({n} ảnh)' if n==len(all_frames) else f'{n} ảnh')
    methods=st.multiselect('Thuật toán',list(cfg['models']),default=list(cfg['models']),format_func=lambda s:NAMES.get(s,s))
    frames=all_frames[:n]
    if n<len(all_frames): st.info('Chạy các ảnh đầu tiên theo thứ tự manifest, không chọn theo kết quả. Số liệu chỉ đại diện lượt này.')
    context=dict(dataset=kind,split=split,n_frames=n,total_frames=len(all_frames),margin=0,methods=methods,manifest_sha256=ma_hash(mf),models={k:cfg['models'][k]['sha256'] for k in methods})
    sig=json.dumps(context,sort_keys=True)
    a,b,c=st.columns(3); a.metric('Ảnh được chọn',n); b.metric('Lượt ROI / thuật toán',sum(len(f['slots']) for f in frames)); c.metric('Thuật toán',len(methods))
    if st.button('Chạy kiểm thử hàng loạt',type='primary',disabled=not methods):
        st.session_state.pop('batch_result',None); st.session_state.pop('batch_zip',None)
        bar=st.progress(0.); msg=st.empty()
        def report(done,total,m,fid):
            bar.progress(done/total); msg.caption(f'{NAMES.get(m,m)} • {done}/{total} lượt ảnh • {fid}')
        models={}
        for k in methods:
            p=md/f'{k}.joblib'; h=ma_hash(p)
            if h!=cfg['models'][k]['sha256']: raise ValueError(f'Mô hình {k} không khớp SHA-256 đã khóa.')
            models[k]=load_model(str(p),h)
        result=chay_hang_loat(mf,frames,models,report)
        st.session_state['batch_result']=(sig,result)
        st.success(f'Đã xử lý {n}/{n} ảnh cho mỗi thuật toán.')
    saved=st.session_state.get('batch_result')
    if not saved or saved[0]!=sig: return
    result=saved[1]; summary=pd.DataFrame(result['summary']); per=pd.DataFrame(result['per_image']); details=pd.DataFrame(result['details'])
    st.subheader('Kết quả thực nghiệm')
    main='hog_svm' if 'hog_svm' in methods else methods[0]
    m=summary[summary.method==main].iloc[0]
    def pct(v): return f'{v:.2%}' if pd.notna(v) else 'Không có'
    st.caption(f'{NAMES.get(main,main)} | {split.upper()} | {n} ảnh')
    cols=st.columns(4)
    for col,label,v in zip(cols,['Accuracy','Macro F1','Đúng toàn bộ bãi','MAE chỗ trống'],[pct(m.accuracy),pct(m.macro_f1),pct(m.exact_slots),f'{m.mae_free:.3f} ô' if pd.notna(m.mae_free) else 'Không có']): col.metric(label,v)
    st.caption(f'{int(m.n_slots):,} lượt ô có nhãn • {int(m.tp+m.tn):,} đúng • {int(m.n_slots-m.tp-m.tn):,} sai • {int(m.n_frames_complete)}/{n} ảnh đủ nhãn. Thời gian trung bình {m.mean_ms:.2f} ms/ảnh (không tính đọc ảnh/mô hình).')
    st.info('Accuracy tính trên các ô có nhãn 0/1. Đếm đúng và đúng toàn bộ bãi chỉ tính trên ảnh đủ nhãn. Không suy rộng kết quả sang camera khác.')
    fields={'accuracy':'Accuracy','precision':'Precision','recall':'Recall có xe','recall_trong':'Recall trống','f1':'F1','macro_f1':'Macro F1','exact_count':'Đếm đúng','exact_slots':'Đúng toàn bãi','mae_free':'MAE (ô)','mean_ms':'ms/ảnh'}
    tab=summary.set_index('method')[list(fields)].rename(columns=fields)
    tab.index=[NAMES.get(x,x) for x in tab.index]
    pcols=list(fields.values())[:8]
    display=tab.copy()
    for k in pcols: display[k]=display[k].map(pct)
    for k in list(fields.values())[8:]: display[k]=display[k].map(lambda v:f'{v:.3f}' if pd.notna(v) else 'Không có')
    st.dataframe(display,use_container_width=True)
    # Vẽ cột song song, không cộng dồn tỷ lệ giữa các thuật toán.
    fig, ax = plt.subplots(figsize=(12, 5))
    (tab[pcols].T * 100).plot(kind='bar', stacked=False, ax=ax, width=0.75)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Tỷ lệ (%)')
    ax.set_xlabel('')
    ax.tick_params(axis='x', labelrotation=20)
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Ma trận nhầm lẫn')
    method=st.selectbox('Phương pháp phân tích chi tiết',methods,index=methods.index(main),format_func=lambda x:NAMES.get(x,x))
    v=summary[summary.method==method].iloc[0]
    mat=pd.DataFrame([[int(v.tn),int(v.fp),int(v.unknown_free)],[int(v.fn),int(v.tp),int(v.unknown_busy)]],index=['Thực tế: Trống','Thực tế: Có xe'],columns=['Dự đoán: Trống','Dự đoán: Có xe','Dự đoán: Chưa rõ'])
    st.dataframe(mat,use_container_width=True)
    st.caption('Nhãn thực tế chưa rõ không đưa vào ma trận.')
    sub=per[per.method==method].copy(); valid=details[(details.method==method)&details.y.isin([0,1])].copy(); valid['correct']=valid.y==valid.pred
    st.subheader('Độ chính xác theo thời tiết và vị trí lỗi')
    weather=valid.groupby('weather').correct.agg(['size','sum','mean']).rename(columns={'size':'Ô đủ nhãn','sum':'Ô đúng','mean':'Accuracy'})
    weather['Accuracy']=weather['Accuracy'].map(pct); st.dataframe(weather,use_container_width=True)
    by_slot=valid[~valid.correct].groupby('id').size().sort_values(ascending=False).rename('Số lỗi')
    if len(by_slot): st.bar_chart(by_slot)
    else: st.caption('Không có ô sai trong lượt này.')
    st.subheader('Xem từng ảnh và trường hợp sai')
    filter_err=st.checkbox('Chỉ xem ảnh có ô sai',value=True)
    view=sub[sub.errors>0] if filter_err else sub
    view=view.sort_values(['errors','frame'],ascending=[False,True])
    st.dataframe(view.drop(columns=['method']),use_container_width=True,hide_index=True)
    if not view.empty:
        fids=view.frame.tolist(); selected=st.selectbox('Chọn ảnh đối chiếu',fids,format_func=lambda f:f'{f} | sai {int(view.loc[view.frame==f,"errors"].iloc[0])} ô')
        frame=next(f for f in frames if f['id']==selected)
        rows=[r for r in result['details'] if r['method']==method and r['frame']==selected]
        images=anh_doi_chieu(mf,frame,rows)
        for col,img,cap in zip(st.columns(3),images,['Ảnh gốc','Nhãn chuẩn','Dự đoán']): col.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption=cap,use_container_width=True)
        df=pd.DataFrame([{'ID':r['id'],'Nhãn chuẩn':STATES.get(r['y'],'Không có nhãn'),'Dự đoán':STATES[r['pred']],'Đánh giá':('Không chấm' if r['y'] not in (0,1) else 'Đúng' if r['y']==r['pred'] else 'Sai'),'Điểm quyết định':r['score']} for r in rows]); st.dataframe(df,hide_index=True,use_container_width=True)
    st.subheader('Xuất kết quả lượt kiểm thử')
    a,b,c=st.columns(3)
    a.download_button('Tải tổng hợp CSV',csv_bytes(result['summary']),'tong_hop.csv','text/csv')
    b.download_button('Tải chi tiết từng ô',csv_bytes(result['details']),'chi_tiet.csv','text/csv')
    c.download_button('Tải thống kê từng ảnh',csv_bytes(result['per_image']),'theo_anh.csv','text/csv')
    if st.button('Tạo ZIP kết quả và ảnh lỗi'):
        with st.spinner('Đang tạo ZIP...'):
            st.session_state['batch_zip']=(sig,zip_ket_qua(result,context,cfg,mf,frames))
    z=st.session_state.get('batch_zip')
    if z and z[0]==sig: st.download_button('Tải ZIP kết quả',z[1],f'{kind}_{split}_{n}_anh.zip','application/zip')
