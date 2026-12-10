import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import estimate_background, fill_regions, fill_edges, separate_fills, _odd, STROKE

def trace(name, img):
    h,w = img.shape[:2]
    small = cv2.resize(img,(max(8,int(w*0.25)),max(8,int(h*0.25))),interpolation=cv2.INTER_AREA)
    k=_odd(STROKE*max(small.shape[:2])*1.5)
    fine = cv2.medianBlur(cv2.morphologyEx(small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))),3)
    vx,vy = fill_edges(fine)
    ins = fill_regions(vx,vy)
    bg,shade,tone = estimate_background(img, fills=True)
    print(f"{name}: edges vx={int(vx.sum())} vy={int(vy.sum())} inside={ins.mean():.1%} tone_min={tone.min():.3f} tone_mean={tone.mean():.3f}")
    return ins

img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
trace("E table", img)

img2 = np.full((900,1100,3),250,np.uint8)
for y in range(150,750): img2[y,150:750] = 250 - int(100*(y-150)/600)
trace("A gradient", img2)

img3 = np.full((900,1100,3),250,np.uint8)
cv2.rectangle(img3,(150,150),(700,500),(200,200,200),-1)
trace("B cell", img3)
