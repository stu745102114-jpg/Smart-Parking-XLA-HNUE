"""Dữ liệu hình học tự tạo, CHỈ kiểm tra chức năng, không dùng báo cáo độ chính xác thực tế."""
import cv2, numpy as np
from ma_nguon.du_lieu import ROOT,ghi_anh,luu_json,kiem_tra_manifest

def main():
    out=ROOT/'du_lieu'/'mo_phong'; rng=np.random.default_rng(2026); frames=[]
    for day in range(9):
        split='train' if day<5 else 'validation' if day<7 else 'test'
        for j in range(4):
            a=np.full((440,720,3),95,dtype=np.uint8); slots=[]
            a=np.clip(a.astype(float)+rng.normal(0,3,a.shape),0,255).astype(np.uint8)
            for i in range(12):
                x=30+(i%6)*112; y=25+(i//6)*250; p=[[x,y],[x+96,y],[x+96,y+140],[x,y+140]]; occupied=int(rng.random()<.55)
                cv2.polylines(a,[np.array(p)],True,(230,230,230),2)
                if occupied:
                    color=tuple(int(z) for z in rng.integers(115,240,3)); dx=int(rng.integers(-4,5)); dy=int(rng.integers(-6,7)); xx=x+18+dx; yy=y+15+dy
                    cv2.rectangle(a,(xx,yy),(xx+60,yy+108),color,-1); cv2.rectangle(a,(xx+5,yy+15),(xx+55,yy+35),(38,45,55),-1); cv2.rectangle(a,(xx+7,yy+78),(xx+53,yy+93),(50,50,55),-1); cv2.rectangle(a,(xx+12,yy+39),(xx+48,yy+74),color,-1)
                slots.append(dict(id=f'A{i+1:02}',poly=p,y=occupied))
            # Biến thiên độ sáng theo ngày, không trùng khung giữa tập.
            a=np.clip(a.astype(float)*(.70+day*.06)+rng.normal(0,2,a.shape),0,255).astype(np.uint8)
            cv2.putText(a,'MO PHONG - KHONG PHAI ANH THAT',(25,224),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            uid=f'd{day:02}_{j:02}'; ghi_anh(out/'anh'/f'{uid}.jpg',a)
            frames.append(dict(id=uid,image=f'anh/{uid}.jpg',width=720,height=440,date=f'2026-01-{day+1:02}',camera='MO_PHONG',weather='synthetic',split=split,slots=slots))
    data=dict(version=1,kind='mo_phong',source='Hinh hoc tu tao - khong phai anh that',frames=frames); kiem_tra_manifest(data); luu_json(out/'nhan.json',data); print('Da tao',len(frames),'anh mo phong')
if __name__=='__main__': main()
