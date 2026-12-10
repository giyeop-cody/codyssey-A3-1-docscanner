import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import estimate_background, separate_fills, fill_layer, fill_edges, _odd, STROKE
from docscan import enhance as E

img = np.full((900,1100,3),250,np.uint8)
img[100:700,100:1000] = 180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
bg, shade, tone = estimate_background(img, fills=True)
sm = cv2.resize(img,(275,225),interpolation=cv2.INTER_AREA)
print("bg   mean in table:", bg[300:400,300:400].reshape(-1,3).mean(0))
print("shade mean in table:", shade[300:400,300:400].reshape(-1,3).mean(0))
print("tone  mean in table:", tone[300:400,300:400].reshape(-1,3).mean(0), "min:", tone[300:400,300:400].min())
# edges
small = sm
k=_odd(STROKE*max(small.shape[:2])*1.5)
fine = cv2.medianBlur(cv2.morphologyEx(small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))),3)
vx,vy = fill_edges(fine)
print("edges: vx",int(vx.sum()),"vy",int(vy.sum()))
bgsm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.025*max(sm.shape[:2])),)*2))
S,_ = separate_fills(bgsm, fine, _odd(0.025*max(small.shape[:2])))
print("S mean in table:", cv2.resize(S,(1100,900))[300:400,300:400].reshape(-1,3).mean(0))
