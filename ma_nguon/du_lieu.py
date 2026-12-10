"""Đọc ảnh và sơ đồ ô đỗ. Nhãn 0=trống, 1=có xe, None=không biết."""
import json, re, hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def doc_anh(path):
    a = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None: raise ValueError(f'Không đọc được ảnh: {path}')
    return a

def ghi_anh(path, a):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    ok, buf=cv2.imencode(path.suffix or '.png',a)
    if not ok: raise ValueError('Không mã hóa được ảnh')
    buf.tofile(str(path))

def luu_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)

def doc_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def ma_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def hop_le(poly,w,h):
    a=np.asarray(poly,dtype=np.float32)
    if a.ndim!=2 or a.shape[1]!=2 or len(a)<3 or not np.isfinite(a).all(): return False
    if np.any(a<0) or np.any(a[:,0]>w) or np.any(a[:,1]>h): return False
    return cv2.contourArea(cv2.convexHull(a))>=64

def doc_xml(path):
    out=[]; seen=set()
    for s in ET.parse(path).getroot().findall('.//space'):
        sid=str(s.get('id','')); label=s.get('occupied')
        if not sid or sid in seen: raise ValueError('ID ô thiếu hoặc trùng')
        seen.add(sid)
        pts=[[float(p.get('x')),float(p.get('y'))] for p in s.findall('./contour/point')]
        if len(pts)<3:
            r=s.find('rotatedRect')
            if r is None: continue
            c,z,a=r.find('center'),r.find('size'),r.find('angle')
            pts=cv2.boxPoints(((float(c.get('x')),float(c.get('y'))),(float(z.get('w')),float(z.get('h'))),float(a.get('d')))).tolist()
        out.append({'id':sid,'poly':pts,'y':int(label) if label in ('0','1') else None})
    return out

def tach_ngay(records, seed=42):
    """Một ngày chỉ nằm trong một tập, kể cả khác thời tiết/camera."""
    dates=sorted({r['date'] for r in records}); rng=np.random.default_rng(seed); rng.shuffle(dates)
    if len(dates)<5: raise ValueError('Cần ít nhất 5 ngày khác nhau để chia tập.')
    n=len(dates); nv=max(1,round(n*.2)); nt=max(1,round(n*.2)); dmap={d:('test' if i<nt else 'validation' if i<nt+nv else 'train') for i,d in enumerate(dates)}
    return [dict(r,split=dmap[r['date']]) for r in records]

def chon_anh(records, limits=(100,40,50), seed=42):
    """Chọn theo ngày và thời tiết, không dùng dự đoán hay trạng thái ô."""
    rng=np.random.default_rng(seed); out=[]
    for sp,limit in zip(('train','validation','test'),limits):
        groups={}
        for r in sorted(records,key=lambda x:x['key']):
            if r['split']==sp: groups.setdefault((r['date'],r.get('weather','')),[]).append(r)
        keys=sorted(groups); rng.shuffle(keys)
        for g in groups.values(): rng.shuffle(g)
        chosen=[]
        while keys and len(chosen)<limit:
            new=[]
            for k in keys:
                if len(chosen)>=limit: break
                chosen.append(groups[k].pop());
                if groups[k]: new.append(k)
            keys=new
        if not chosen: raise ValueError('Không có ảnh cho '+sp)
        out+=chosen
    return out

def kiem_tra_manifest(data):
    days={}; ids=set()
    for r in data['frames']:
        if r['id'] in ids: raise ValueError('Ảnh trùng')
        ids.add(r['id']); sp=r['split']; d=r['date']
        if sp not in ('train','validation','test'): raise ValueError('Tập không hợp lệ')
        if d in days and days[d]!=sp: raise ValueError('Rò rỉ ngày giữa các tập')
        days[d]=sp
        if not r['slots']: raise ValueError('Ảnh không có ô')
        if len({s['id'] for s in r['slots']})!=len(r['slots']): raise ValueError('Trùng ID ô')
        if any(not hop_le(s['poly'],r['width'],r['height']) or s.get('y') not in (0,1,None) for s in r['slots']): raise ValueError('Nhãn/ROI không hợp lệ')
    if set(days.values())!={'train','validation','test'}: raise ValueError('Thiếu tập dữ liệu')
    return True

def duong_dan_anh(manifest,r): return Path(manifest).parent/r['image']
