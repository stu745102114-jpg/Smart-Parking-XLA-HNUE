"""Tải PKLot chọn lọc từ bản sao Voxel51, hoặc nhập ảnh/XML gốc đã giải nén."""
import argparse, re, json, shutil, time, hashlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
from ma_nguon.du_lieu import ROOT,doc_anh,doc_xml,luu_json,hop_le,tach_ngay,chon_anh,kiem_tra_manifest

BASE='https://huggingface.co/datasets/Voxel51/PKLot/resolve/main/'
OFFICIAL='https://web.inf.ufpr.br/vri/databases/parking-lot-database/'

def tai(url,dest,attempts=3):
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size>0: return
    tmp=dest.with_suffix(dest.suffix+'.part')
    for i in range(attempts):
        try:
            with requests.get(url,stream=True,timeout=(20,90)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for b in r.iter_content(1024*1024): f.write(b)
            if tmp.stat().st_size==0: raise IOError('Tệp rỗng')
            tmp.replace(dest); return
        except (requests.RequestException,OSError) as e:
            tmp.unlink(missing_ok=True)
            if i==attempts-1: raise RuntimeError(f'Tải thất bại {url}: {e}') from e
            time.sleep(2**i)

def text_field(v):
    if isinstance(v,dict): return str(v.get('label',v.get('$date','')))
    return str(v or '')

def hf_metadata(path,camera,report=None):
    # FiftyOne export: samples[].filepath, source, weather, date, parking_spaces.polylines.
    import ijson
    rec=[]; rejected=[]; total=0
    with Path(path).open('rb') as f:
        for s in ijson.items(f,'samples.item'):
            fp=str(s.get('filepath','')).replace('\\','/')
            src=text_field(s.get('source')).lower()
            if not src: src=next((c.lower() for c in ('PUCPR','UFPR04','UFPR05') if c.lower() in fp.lower()),'')
            if src!=camera.lower(): continue
            total+=1
            date=re.search(r'20\d{2}[-_]\d{2}[-_]\d{2}',text_field(s.get('date'))+' '+text_field(s.get('parking_timestamp'))+' '+fp)
            if not date:
                rejected.append(dict(key=fp,reason='thieu_ngay')); continue
            polys=s.get('parking_spaces') or {}; polys=polys.get('polylines',[]) if isinstance(polys,dict) else polys
            if not polys:
                rejected.append(dict(key=fp,reason='thieu_polylines')); continue
            p=PurePosixPath(fp); parts=p.parts
            # Hub export stores images under data/data_N/...
            if 'data' in parts: rel='/'.join(parts[max(i for i,x in enumerate(parts) if x=='data'):])
            elif any(x.startswith('data_') for x in parts): rel='data/'+'/'.join(parts[next(i for i,x in enumerate(parts) if x.startswith('data_')):])
            else: rel='data/'+fp.lstrip('/')
            if '..' in PurePosixPath(rel).parts: continue
            # Kiểm tra tính sử dụng được của nhãn TRƯỚC khi chia ngày/chọn ảnh.
            # Kích thước PKLot chuẩn 1280x720, ưu tiên metadata của từng ảnh.
            md=s.get('metadata') or {}
            w=int(md.get('width') or 1280); h=int(md.get('height') or 720)
            try:
                slots=hf_slots(polys,w,h)
            except (ValueError,TypeError,OverflowError) as e:
                rejected.append(dict(key=rel,reason='loi_nhan',detail=str(e))); continue
            valid=[t for t in slots if hop_le(t['poly'],w,h)]
            known=sum(t['y'] in (0,1) for t in valid)
            if not known:
                rejected.append(dict(key=rel,reason='khong_co_roi_co_nhan',total_roi=len(slots),valid_roi=len(valid),known_roi=known,
                    statuses=sorted({text_field(t.get('occupancy_status')) for t in polys if isinstance(t,dict)}))); continue
            if len({t['id'] for t in valid})!=len(valid):
                rejected.append(dict(key=rel,reason='trung_id')); continue
            rec.append(dict(key=rel,date=date.group().replace('_','-'),weather=text_field(s.get('weather')).lower(),camera=camera,polys=polys))
    summary=dict(camera=camera,scanned=total,eligible=len(rec),excluded=len(rejected),excluded_frames=rejected)
    if report is not None: luu_json(report,summary)
    print(f'Metadata {camera}: {total} ảnh; {len(rec)} ảnh có nhãn sử dụng được; {len(rejected)} ảnh loại trước khi chọn.',flush=True)
    if not rec: raise ValueError('Không có ảnh với ROI và nhãn hợp lệ. Gửi file kiem_tra_metadata.json để kiểm tra; có thể dùng --thu-muc với PKLot gốc.')
    return rec

def original_metadata(folder,camera):
    rec=[]
    for p in Path(folder).rglob('*.xml'):
        parts=[x.lower() for x in p.parts];
        if camera.lower() not in parts: continue
        d=re.search(r'20\d{2}-\d{2}-\d{2}',p.name)
        if not d: continue
        img=next((p.with_suffix(ext) for ext in ('.jpg','.jpeg','.png','.JPG') if p.with_suffix(ext).is_file()),None)
        if img is None: continue
        weather=next((x for x in parts if x in ('sunny','cloudy','rainy')),'unknown')
        rec.append(dict(key=str(img.resolve()),date=d.group(),weather=weather,camera=camera,xml=str(p)))
    if not rec: raise ValueError('Không tìm thấy cặp ảnh/XML PKLot cho camera '+camera)
    return rec

def hf_slots(polys,w,h):
    # FiftyOne stores a polygon as [[x,y],...] or [[[x,y],...]].
    # Some spaces have no geometry (e.g. [[]]). Preserve their invalid
    # geometry as [] so main counts/excludes them, never invent a label.
    def vertices(shape):
        if not isinstance(shape,(list,tuple)) or len(shape)<3:
            return None
        try:
            if any(not isinstance(pt,(list,tuple)) or len(pt)!=2 for pt in shape):
                return None
            pts=[[float(pt[0])*w,float(pt[1])*h] for pt in shape]
            return pts if hop_le(pts,w,h) else None
        except (TypeError,ValueError,OverflowError):
            return None

    slots=[]
    for p in polys:
        if not isinstance(p,dict):
            continue
        raw=p.get('points') or []
        pts=vertices(raw)
        if pts is None and isinstance(raw,(list,tuple)):
            candidates=[v for shape in raw if (v:=vertices(shape)) is not None]
            # A parking space must have one unambiguous polygon.
            if len(candidates)==1: pts=candidates[0]
        attrs=p.get('attributes') or {}
        if not isinstance(attrs,dict): attrs={}
        status=text_field(p.get('occupancy_status',attrs.get('occupancy_status'))).strip().lower()
        y={'occupied':1,'not occupied':0,'vacant':0,'free':0,'0':0,'1':1}.get(status)
        sid=p.get('space_id',attrs.get('space_id',p.get('index')))
        if sid is None or str(sid).strip()=='':
            sid=p.get('index')
        if sid is None or str(sid).strip()=='':
            raise ValueError('Nhãn PKLot thiếu ID ô đỗ; không thể gán ID tùy ý.')
        slots.append(dict(id=str(sid),poly=pts if pts is not None else [],y=y))
    return slots

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--camera',default='UFPR04',choices=['UFPR04','UFPR05','PUCPR']); ap.add_argument('--thu-muc',type=Path,help='Thư mục PKLot gốc chứa ảnh và XML'); ap.add_argument('--train',type=int,default=100); ap.add_argument('--val',type=int,default=40); ap.add_argument('--test',type=int,default=50); ap.add_argument('--out',type=Path,default=ROOT/'du_lieu'/'pklot'); args=ap.parse_args()
    out=args.out.resolve(); mf=out/'nhan.json';
    if mf.exists(): print('Manifest đã có. Không ghi đè. Muốn bộ mới, chọn --out khác.'); return
    if min(args.train,args.val,args.test)<1: raise ValueError('Số ảnh mỗi tập phải dương')
    if args.thu_muc: records=original_metadata(args.thu_muc,args.camera); source=OFFICIAL+' (XML goc)'
    else:
        cache=ROOT/'du_lieu'/'cache'/'samples.json'
        print('Dùng lại metadata PKLot đã tải.' if cache.is_file() and cache.stat().st_size>0 else 'Tải metadata Voxel51 PKLot (khoảng 267 MB)...',flush=True)
        tai(BASE+'samples.json',cache)
        records=hf_metadata(cache,args.camera,out/'kiem_tra_metadata.json'); source=BASE+'samples.json'
    chosen=chon_anh(tach_ngay(records),(args.train,args.val,args.test)); frames=[]
    requested=dict(train=args.train,validation=args.val,test=args.test)
    counts={sp:sum(r['split']==sp for r in chosen) for sp in requested}
    print('Số ảnh được chọn:',counts,flush=True)
    if counts!=requested:
        raise ValueError(f'Không đủ ảnh hợp lệ theo ngày: {counts}; yêu cầu {requested}. Không tạo manifest thiếu ảnh.')
    # Freeze selection before download; retry same selection, never replace difficult frames.
    out.mkdir(parents=True,exist_ok=True)
    selection=[{k:r[k] for k in ('key','date','weather','camera','split')} for r in chosen]
    old=out/'danh_sach_chon.json'; backup=out/'danh_sach_chon_truoc_sua.json'
    if old.exists() and not backup.exists():
        shutil.copyfile(old,backup)
    luu_json(old,selection)
    def one(r):
        uid=hashlib.sha256(r['key'].encode()).hexdigest()[:16]; dest=out/'anh'/f'{uid}.jpg'; dest.parent.mkdir(parents=True,exist_ok=True)
        if args.thu_muc:
            if not dest.exists(): shutil.copyfile(r['key'],dest)
        else: tai(BASE+quote(r['key'],safe='/'),dest)
        a=doc_anh(dest); h,w=a.shape[:2]
        slots=doc_xml(r['xml']) if args.thu_muc else hf_slots(r['polys'],w,h)
        invalid=sum(not hop_le(s['poly'],w,h) for s in slots); slots=[s for s in slots if hop_le(s['poly'],w,h)]
        if not slots or not any(s['y'] in (0,1) for s in slots): raise ValueError(f'Không có nhãn hợp lệ khi đối chiếu ảnh thật: {r["key"]}; kích thước {w}x{h}. Gửi kiem_tra_metadata.json để kiểm tra.')
        return dict(id=uid,image=f'anh/{uid}.jpg',width=w,height=h,slots=slots,invalid_roi=invalid,source_key=r['key'],**{k:r[k] for k in ('date','camera','weather','split')})
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i,r in enumerate(ex.map(one,chosen),1): frames.append(r); print(f'{i}/{len(chosen)} {r["split"]} {len(r["slots"])} o',flush=True)
    data=dict(version=1,kind='pklot',source=source,frames=frames); kiem_tra_manifest(data); luu_json(mf,data)
    print('HOAN THANH',mf); print({sp:sum(r['split']==sp for r in frames) for sp in ('train','validation','test')}); print('Tổng ROI không hợp lệ đã loại:',sum(r['invalid_roi'] for r in frames)); print('Nhãn không rõ được giữ riêng, không biến thành ô trống.')
if __name__=='__main__': main()
