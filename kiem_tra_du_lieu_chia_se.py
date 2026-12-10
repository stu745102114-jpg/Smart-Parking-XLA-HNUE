"""Kiểm tra bộ dữ liệu khớp mô hình, không sửa bất kỳ nhãn nào."""
from pathlib import Path
from collections import Counter
import json, hashlib
ROOT=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check(folder):
    folder=Path(folder).resolve()
    mf=folder/'nhan.json'
    cfg=json.loads((ROOT/'mo_hinh/pklot_1000/cau_hinh.json').read_text(encoding='utf-8-sig'))
    if not mf.is_file(): raise ValueError('Thiếu nhan.json. Cần sao chép bộ pklot_1000 từ máy nhóm trưởng.')
    if sha(mf)!=cfg['manifest_sha256']: raise ValueError('SHA-256 nhan.json không khớp mô hình đã khóa. Hãy dùng bản gốc từ máy nhóm trưởng, không sửa hash.')
    for k,v in cfg['models'].items():
        if sha(ROOT/'mo_hinh/pklot_1000'/f'{k}.joblib')!=v['sha256']: raise ValueError('Mô hình không khớp: '+k)
    frames=json.loads(mf.read_text(encoding='utf-8-sig'))['frames']
    counts=Counter(f['split'] for f in frames)
    if counts!=dict(train=600,validation=200,test=200): raise ValueError(f'Số ảnh không đúng: {counts}')
    paths=[]; days={}
    for f in frames:
        if f['camera']!='UFPR04' or len(f['slots'])!=28: raise ValueError('Sai camera hoặc số ROI: '+f['id'])
        if f['date'] in days and days[f['date']]!=f['split']: raise ValueError('Trùng ngày giữa các tập')
        days[f['date']]=f['split']
        path=(folder/f['image']).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or path.stat().st_size==0: raise ValueError('Ảnh thiếu hoặc không hợp lệ: '+str(path))
        paths.append(path)
    if len(set(paths))!=1000: raise ValueError('Đường dẫn ảnh trùng')
    print('OK: 1000 ảnh hiện diện; manifest và hai mô hình khớp SHA-256; 600/200/200; 28 ROI/ảnh.')
    print('Kiểm tra này không xác minh hash từng ảnh (không có hash ảnh gốc).')
    return [mf]+paths

if __name__=='__main__':
    try: check(ROOT/'du_lieu/pklot_1000')
    except Exception as e: print('LOI:',e); raise SystemExit(1)
