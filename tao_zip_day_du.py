"""Tạo ZIP có đúng 1.000 ảnh từ bản gốc trên máy nhóm trưởng."""
from pathlib import Path
import zipfile
from kiem_tra_du_lieu_chia_se import ROOT, check

def main():
    print('Dán đường dẫn thư mục pklot_1000 gốc (chứa nhan.json và anh).')
    print('Nếu đã có dữ liệu trong gói này, nhấn Enter để dùng luôn.')
    raw=input('Duong dan: ').strip().strip('"')
    folder=Path(raw).resolve() if raw else ROOT/'du_lieu/pklot_1000'
    paths=check(folder)
    out=ROOT.parent/'DU_AN_BAI_DO_XE_1000_DAY_DU.zip'
    if out.exists(): raise ValueError('ZIP đích đã tồn tại. Đổi tên hoặc di chuyển ZIP cũ trước.')
    tmp=out.with_suffix('.zip.part')
    try:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for p in sorted(ROOT.rglob('*')):
                if not p.is_file(): continue
                rel=p.relative_to(ROOT)
                if any(x in ('.venv','__pycache__','cache','.git') for x in rel.parts): continue
                if rel.parts[:2] in (('du_lieu','pklot'),('du_lieu','pklot_1000')): continue
                if p.suffix in ('.pyc','.part','.zip'): continue
                z.write(p,Path(ROOT.name)/rel)
            for i,p in enumerate(paths):
                z.write(p,Path(ROOT.name)/'du_lieu/pklot_1000'/p.relative_to(folder))
                if i%100==0: print(f'Đóng gói dữ liệu: {i}/{len(paths)-1} ảnh',flush=True)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None: raise ValueError('ZIP không qua kiểm tra CRC')
        tmp.replace(out)
        print('HOAN THANH:',out, f'({out.stat().st_size/1024**2:.1f} MB)')
    finally:
        if tmp.exists(): tmp.unlink()
if __name__=='__main__':
    try: main()
    except Exception as e: print('LOI:',e); raise SystemExit(1)
