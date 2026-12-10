"""Giao diện tiếng Việt. Chỉ phân loại trạng thái ô, không nhận dạng biển số hay người."""
import json, time, io, zipfile
import cv2, numpy as np, pandas as pd, joblib, streamlit as st
from ma_nguon.du_lieu import ROOT,doc_json,doc_anh,duong_dan_anh,hop_le,ma_hash
from ma_nguon.xu_ly_anh import ve_ket_qua,cat_roi,tien_xu_ly
from ma_nguon.mo_hinh import du_doan
from ma_nguon.danh_gia import chi_so
from giao_dien_hang_loat import trang_hang_loat
from trang_bao_cao import gioi_thieu,minh_hoa,ket_qua_luu,huong_dan

st.set_page_config(page_title='Smart Parking | V1.0',page_icon='🅿️',layout='wide')
st.title('🅿️ Quản lý chỗ đỗ xe thông minh')
st.caption('Xử lí ảnh số • Camera cố định • OpenCV / HOG + SVM')
st.info('Xanh: trống | Đỏ: có xe | Vàng: chưa chắc chắn. Chỉ phản ánh thời điểm chụp. Cần đúng camera và sơ đồ ô đỗ.')

def show(a,caption=''): st.image(cv2.cvtColor(a,cv2.COLOR_BGR2RGB),caption=caption,use_container_width=True)

@st.cache_resource
def load_model(path,signature): return joblib.load(path)

task=st.sidebar.radio('Chức năng',['Giới thiệu dự án','Phân tích một ảnh','Kiểm thử hàng loạt','Minh họa thuật toán','Kết quả thực nghiệm đã lưu','Hướng dẫn sử dụng'])
if task=='Giới thiệu dự án':
    gioi_thieu(); st.stop()
if task=='Kết quả thực nghiệm đã lưu':
    ket_qua_luu(); st.stop()
if task=='Hướng dẫn sử dụng':
    huong_dan(); st.stop()

labels={'pklot_1000':'PKLot – 1.000 ảnh','pklot':'PKLot – 190 ảnh','mo_phong':'Mô phỏng – kiểm tra chức năng'}
options=list(labels)
ready=[k for k in options if (ROOT/'du_lieu'/k/'nhan.json').is_file() and (ROOT/'mo_hinh'/k/'cau_hinh.json').is_file()]
kind=st.sidebar.radio('Bộ dữ liệu / mô hình',options,format_func=lambda k:labels[k],index=options.index(ready[0]) if ready else 0)
mf=ROOT/'du_lieu'/kind/'nhan.json'; md=ROOT/'mo_hinh'/kind
if kind=='mo_phong': st.warning('Chế độ mô phỏng: không dùng kết quả này làm độ chính xác trên ảnh thật.')
if not mf.is_file() or not (md/'cau_hinh.json').is_file():
    st.error('Thiếu dữ liệu hoặc mô hình tương ứng. Kiểm tra '+str(mf)+' và '+str(md)); st.stop()
try:
    data=doc_json(mf); cfg=doc_json(md/'cau_hinh.json')
    if cfg['manifest_sha256']!=ma_hash(mf): raise ValueError('Manifest không khớp mô hình đã khóa. Không tự huấn luyện hay ghi đè.')
    counts={sp:sum(f['split']==sp for f in data['frames']) for sp in ('train','validation','test')}
    st.sidebar.caption(f"Train {counts['train']} | Validation {counts['validation']} | Test {counts['test']}")
    if task=='Minh họa thuật toán':
        minh_hoa(mf,md,data,cfg,kind,load_model); st.stop()
    if task=='Kiểm thử hàng loạt':
        trang_hang_loat(mf,md,data,cfg,kind,load_model)
        st.stop()
    names=list(cfg['models']); method=st.sidebar.selectbox('Phương pháp',names,index=names.index(cfg['main']),format_func=lambda k:'HOG + SVM' if k=='hog_svm' else 'OpenCV truyền thống')
    model_path=md/f'{method}.joblib'; sign=ma_hash(model_path)
    if sign!=cfg['models'][method]['sha256']: raise ValueError('Mô hình không khớp cấu hình đã khóa.')
    m=load_model(str(model_path),sign)
except Exception as e: st.error(str(e)); st.stop()

st.sidebar.caption(f'Cấu hình: {m["name"]}')
margin=st.sidebar.number_input('Biên không chắc chắn (0 = tắt)',min_value=0.,max_value=5.,value=0.,step=.01,help='Khoảng cách tới ngưỡng quyết định, không phải xác suất. Không so sánh trực tiếp giữa hai phương pháp.')
source=st.radio('Nguồn ảnh',['Ảnh có sẵn trong dự án','Ảnh tải từ máy'],horizontal=True)
try:
    frames=data['frames']; f=None
    if source.startswith('Ảnh có'):
        split=st.selectbox('Tập ảnh',['train','validation','test'],index=1)
        fs=[r for r in frames if r['split']==split]; f=fs[st.selectbox('Chọn ảnh',range(len(fs)),format_func=lambda i:f'{fs[i]["date"]} | {fs[i]["camera"]} | {fs[i]["id"]}')]
        a=doc_anh(duong_dan_anh(mf,f)); slots=f['slots']; layout=dict(width=f['width'],height=f['height'],camera=f['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in slots])
    else:
        if kind=='mo_phong': st.warning('Mô hình mô phỏng chỉ thích hợp với ảnh hình học mô phỏng.')
        uploaded=st.file_uploader('Ảnh JPG/PNG/BMP',type=['jpg','jpeg','png','bmp']);
        if not uploaded: st.stop()
        a=cv2.imdecode(np.frombuffer(uploaded.getvalue(),np.uint8),cv2.IMREAD_COLOR)
        if a is None: raise ValueError('Ảnh không hợp lệ')
        h,w=a.shape[:2]; ref=frames[0]; template=dict(width=ref['width'],height=ref['height'],camera=ref['camera'],slots=[{k:s[k] for k in ('id','poly')} for s in ref['slots']])
        st.download_button('Tải sơ đồ JSON mẫu để chỉnh sửa',json.dumps(template,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json')
        mode=st.radio('Sơ đồ ô đỗ',['Dùng sơ đồ camera mẫu','Nạp JSON riêng','Nhập tọa độ 4 góc'],horizontal=True)
        if mode=='Dùng sơ đồ camera mẫu': layout=template; show(doc_anh(duong_dan_anh(mf,ref)),'Ảnh tham chiếu góc camera')
        elif mode=='Nạp JSON riêng':
            j=st.file_uploader('Sơ đồ JSON',type=['json']);
            if not j: st.stop()
            layout=json.loads(j.getvalue().decode('utf-8-sig'))
        else:
            st.caption('Mỗi dòng: ID,x1,y1,x2,y2,x3,y3,x4,y4. Tọa độ pixel từ góc trên trái. Ví dụ: A01,10,20,100,20,100,150,10,150')
            text=st.text_area('Các ô đỗ'); slots=[]
            for line in text.splitlines():
                if not line.strip(): continue
                v=line.split(',');
                if len(v)!=9: raise ValueError('Mỗi dòng cần ID và 8 tọa độ')
                pts=list(map(float,v[1:])); slots.append(dict(id=v[0].strip(),poly=[pts[i:i+2] for i in range(0,8,2)]))
            if not slots: st.stop()
            layout=dict(width=w,height=h,camera='tu_khai_bao',slots=slots)
        if (layout['height'],layout['width'])!=(h,w): raise ValueError('Kích thước ảnh khác sơ đồ. Không tự co giãn ROI vì có thể sai góc camera.')
        slots=layout['slots'];
        if not slots or len({s['id'] for s in slots})!=len(slots) or any(not hop_le(s['poly'],w,h) for s in slots): raise ValueError('Sơ đồ có ROI không hợp lệ hoặc ID trùng')
        st.warning('Chỉ sử dụng nếu camera và sơ đồ khớp. Camera mới cần kiểm thử riêng.')
        if not st.checkbox('Tôi đã kiểm tra ảnh đúng sơ đồ và góc camera'): st.stop()
    preview=ve_ket_qua(a,[dict(id=s['id'],poly=s['poly'],pred=-1) for s in slots]); c1,c2=st.columns(2)
    with c1: show(a,'Ảnh đầu vào')
    with c2: show(preview,'Sơ đồ ô đỗ – chưa phân loại')
    st.download_button('Lưu sơ đồ hiện tại (không chứa nhãn thật)',json.dumps(layout,ensure_ascii=False,indent=2),'so_do_o_do.json','application/json')
    if st.button('Phân tích bãi đỗ',type='primary'):
        with st.spinner('Đang phân tích từng ô đỗ...'):
            t=time.perf_counter(); rr=du_doan(a,slots,m,margin); ms=(time.perf_counter()-t)*1000
        st.session_state['parking_result']=(rr,ms,method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True))
    res=st.session_state.get('parking_result')
    if res and res[2:]==(method,kind,margin,hash(a.tobytes()),sign,json.dumps(layout,sort_keys=True)):
        rr,ms=res[:2]; counts={k:sum(x['pred']==k for x in rr) for k in (-1,0,1)}; out=ve_ket_qua(a,rr)
        st.subheader('Kết quả'); cols=st.columns(4)
        for col,label,value in zip(cols,['Tổng ô','Còn trống','Đã có xe','Chưa chắc chắn'],[len(rr),counts[0],counts[1],counts[-1]]): col.metric(label,value)
        st.caption(f'Thời gian xử lý: {ms:.1f} ms (không tính nạp ảnh/mô hình). Tỷ lệ có xe xác nhận: {counts[1]/len(rr):.1%}.')
        show(out,'Ảnh kết quả – ID từng ô')
        df=pd.DataFrame([{'ID':r['id'],'Trạng thái':{0:'Trống',1:'Có xe',-1:'Chưa chắc chắn'}[r['pred']],'Điểm quyết định':round(r['score'],4),'Khoảng cách tới ngưỡng':round(r['distance'],4)} for r in rr]); st.dataframe(df,use_container_width=True,hide_index=True)
        st.bar_chart(pd.DataFrame({'Số ô':[counts[0],counts[1],counts[-1]]},index=['Trống','Có xe','Chưa chắc chắn']))
        if f is not None:
            gt={s['id']:s['y'] for s in slots}; met=chi_so([dict(x,frame=f['id'],y=gt[x['id']]) for x in rr]) if any(v in (0,1) for v in gt.values()) else None; st.caption(f'Đối chiếu nhãn của ảnh đang xem: Accuracy {met["accuracy"]:.1%}. Không phải đánh giá toàn tập.' if met else 'Ảnh không có nhãn trạng thái hợp lệ để đánh giá.')
        with st.expander('Xem ROI và ảnh tiền xử lý'):
            i=st.selectbox('Ô cần xem',range(len(slots)),format_func=lambda i:slots[i]['id']); roi=cat_roi(a,slots[i]['poly']); cols=st.columns(2)
            with cols[0]: show(roi,'ROI chuẩn hóa 128 × 128')
            with cols[1]: st.image(tien_xu_ly(roi,m['mode']),caption='Ảnh xám/tiền xử lý')
        csv=df.to_csv(index=False).encode('utf-8-sig'); png=cv2.imencode('.png',out)[1].tobytes(); buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z: z.writestr('ket_qua.png',png); z.writestr('thong_ke.csv',csv); z.writestr('so_do.json',json.dumps(layout,ensure_ascii=False)); z.writestr('thong_tin.json',json.dumps(dict(dataset=kind,method=m['name'],margin=margin,ms=ms)))
        c1,c2,c3=st.columns(3); c1.download_button('Tải ảnh PNG',png,'ket_qua.png','image/png'); c2.download_button('Tải CSV',csv,'thong_ke.csv','text/csv'); c3.download_button('Tải ZIP kết quả',buf.getvalue(),'ket_qua.zip','application/zip')
except Exception as e: st.error(f'Không xử lý được: {e}')
