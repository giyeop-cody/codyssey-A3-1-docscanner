import cv2, numpy as np, sys
sys.path.insert(0,'.')
import docscan.cells as C
img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
h,w = img.shape[:2]
sm = cv2.resize(img,(int(w*0.5),int(h*0.5)),interpolation=cv2.INTER_AREA)
sh,sw = sm.shape[:2]; L=max(sh,sw)
g = cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY).astype(np.float32)
k=int(0.03*L)|1
ink=(g<0.88*cv2.blur(g,(k,k))).astype(np.uint8)
n=max(9,int(0.05*L))
hl=cv2.morphologyEx(cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,max(3,int(0.012*L))|1),np.uint8)),cv2.MORPH_OPEN,np.ones((1,n),np.uint8))
vl=cv2.morphologyEx(cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((max(3,int(0.012*L))|1,1),np.uint8)),cv2.MORPH_OPEN,np.ones((n,1),np.uint8))
lines=cv2.dilate(hl|vl,np.ones((3,3),np.uint8))
nreg,lab=cv2.connectedComponents((lines==0).astype(np.uint8),connectivity=4)
areas=np.bincount(lab.ravel(),minlength=nreg); areas[0]=0
print("regions:",nreg-1,"areas:",sorted(areas[1:])[-5:])
lg=np.log(cv2.morphologyEx(sm,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,int(0.012*L))|1,)*2)).astype(np.float32)+1)
for r in range(1,nreg):
    if areas[r]>1000: print(" reg",r,"area%",round(areas[r]/(sh*sw),3),"med",round(float(np.median(lg[lab==r].mean(axis=1))),3))
