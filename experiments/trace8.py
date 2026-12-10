import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import enhance, estimate_background, border_background, border_objects
h,w=1400,1000
img=np.full((h,w,3),245,np.uint8)
img[560:640,80:920]=(235,210,185); img[760:960,80:400]=(205,205,205)
for y in list(range(120,520,40))+[610,820,880,940]+list(range(1040,1300,40)):
    cv2.putText(img,"scan text line",(100,y),cv2.FONT_HERSHEY_SIMPLEX,0.9,(20,20,20),2,cv2.LINE_AA)
yy,xx=np.mgrid[0:h,0:w].astype(np.float32)
gain=1-0.5/(1+np.exp(-(xx+0.6*yy-1100)/40))
d=(img.astype(np.float32)*gain[...,None]).clip(0,255).astype(np.uint8)
bg,shade,tone=estimate_background(d,fills=True)
print("tone header:", tone[575:600,500:900].reshape(-1,3).mean(0).round(3))
print("tone gray  :", tone[790:930,120:380].reshape(-1,3).mean(0).round(3))
b1=border_background(bg); r=d.astype(np.float32)/np.maximum(shade,1.0); obj=border_objects(d,r,paper=None)
print("border:",b1.mean(),"obj:",obj.mean(),"header border:",b1[575:600,500:900].mean())
clean,binary,info=enhance(d,crop=False)
print("clean header:",clean[575:600,500:900].reshape(-1,3).mean(0).round(1),"notes",info.notes,"fill",round(info.fill_frac,3))
