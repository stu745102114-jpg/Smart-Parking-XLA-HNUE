"""ROI, hiệu chỉnh hình học, lọc, HOG và thống kê đặc trưng."""
import cv2
import numpy as np
from .du_lieu import hop_le

HOG=cv2.HOGDescriptor((128,128),(16,16),(8,8),(8,8),9)

def cat_roi(anh,poly):
    h,w=anh.shape[:2]
    if not hop_le(poly,w,h): raise ValueError('ROI ngoài ảnh hoặc quá nhỏ')
    pts=cv2.convexHull(np.asarray(poly,np.float32)).reshape(-1,2)
    if len(pts)!=4: pts=cv2.boxPoints(cv2.minAreaRect(pts))
    # Sắp xếp tuần hoàn; bắt đầu tại góc gần trên trái; chiều rộng cạnh đầu.
    c=pts.mean(0); pts=pts[np.argsort(np.arctan2(pts[:,1]-c[1],pts[:,0]-c[0]))]
    pts=np.roll(pts,-int(np.argmin(pts.sum(1))),axis=0)
    # Chuẩn hóa hướng cạnh dài theo chiều dọc, giảm khác biệt góc nhìn.
    if np.linalg.norm(pts[1]-pts[0])>np.linalg.norm(pts[2]-pts[1]): pts=np.roll(pts,-1,axis=0)
    dst=np.float32([[0,0],[127,0],[127,127],[0,127]])
    return cv2.warpPerspective(anh,cv2.getPerspectiveTransform(pts.astype(np.float32),dst),(128,128),borderMode=cv2.BORDER_REPLICATE)

def tien_xu_ly(roi,mode='goc'):
    g=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    if mode=='clahe': g=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(g)
    elif mode=='gaussian': g=cv2.GaussianBlur(g,(3,3),0)
    elif mode!='goc': raise ValueError('Phương pháp không hợp lệ')
    return g

def dac_trung(roi,mode='goc'):
    g=tien_xu_ly(roi,mode)
    hog=HOG.compute(g).ravel()
    # OpenCV thuần: bỏ rìa dễ chứa vạch kẻ; mật độ biên + độ biến thiên cường độ.
    mid=cv2.GaussianBlur(g[12:-12,12:-12],(3,3),0)
    edge=cv2.Canny(mid,50,150); edge=cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    score=float(np.mean(edge>0)+np.std(mid)/255.)
    return hog.astype(np.float32),score

def ve_ket_qua(anh, rows):
    colors={0:(70,190,40),1:(40,45,230),-1:(0,190,255)}; out=anh.copy(); layer=anh.copy()
    for r in rows: cv2.fillPoly(layer,[np.rint(r['poly']).astype(np.int32)],colors[r['pred']])
    out=cv2.addWeighted(layer,.22,out,.78,0)
    for r in rows:
        p=np.rint(r['poly']).astype(np.int32); color=colors[r['pred']]; cv2.polylines(out,[p],True,color,2,cv2.LINE_AA)
        x,y=p.mean(axis=0).astype(int); text=str(r['id']); cv2.putText(out,text,(max(0,x-10),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA); cv2.putText(out,text,(max(0,x-10),max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    return out
