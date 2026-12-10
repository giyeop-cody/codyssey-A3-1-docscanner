import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import estimate_background, fill_edges, separate_fills, fill_layer, _odd, STROKE, TONE_MIN, FILL_EDGE
h,w=1400,1000
img=np.full((h,w,3),245,np.uint8)
img[560:640,80:920]=(235,210,185); img[760:960,80:400]=(205,205,205)
for y in list(range(120,520,40))+[610,820,880,940]+list(range(1040,1300,40)):
    cv2.putText(img,"scan text line",(100,y),cv2.FONT_HERSHEY_SIMPLEX,0.9,(20,20,20),2,cv2.LINE_AA)
yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
gain=1-0.5/(1+np.exp(-(xx+0.6*yy-1100)/40))
d=(img.astype(np.float32)*gain[...,None]).clip(0,255).astype(np.uint8)
sm=cv2.resize(d,(250,350),interpolation=cv2.INTER_AREA)
k=_odd(STROKE*max(sm.shape[:2])*1.5)
fine=cv2.medianBlur(cv2.morphologyEx(sm,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))),3)
vx,vy=fill_edges(fine)
kb=_odd(0.025*max(sm.shape[:2]))
bg=cv2.medianBlur(cv2.morphologyEx(sm,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kb,kb))),_odd(kb//2))
shade,_=separate_fills(bg,fine,kb)
t=np.clip(bg.astype(np.float32)/np.maximum(shade,1.0),0,1)
print("t header:",t[145:150,125:225].reshape(-1,3).mean(0).round(3))
cand_t=((1-t.min(axis=2))>TONE_MIN).astype(np.uint8)
print("cand_t frac:",cand_t.mean(),"header:",cand_t[145:150,125:225].mean())
n,cc,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(cand_t,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),8)
print("comps:",n-1)
for i in range(1,min(n,8)):
    x,y,ww,hh,a=st[i]; print("  comp",i,"area",a,"box",x,y,ww,hh)
    comp=(cc==i).astype(np.uint8)
    ring=(comp-cv2.erode(comp,np.ones((3,3),np.uint8)))>0
    near=cv2.dilate(vx|vy,np.ones((5,5),np.uint8))>0
    print("    ring near frac:",round(float(near[ring].mean()),3))
