import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import separate_fills, fill_edges, fill_regions, _odd, STROKE, BG_KERNEL
img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
small = cv2.resize(img,(275,225),interpolation=cv2.INTER_AREA)
k=_odd(STROKE*max(small.shape[:2])*1.5)
fine = cv2.medianBlur(cv2.morphologyEx(small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))),3)
kb=_odd(BG_KERNEL*max(small.shape[:2]))
bg = cv2.medianBlur(cv2.morphologyEx(small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kb,kb))),_odd(kb//2))
vx,vy = fill_edges(fine)
print("inside", fill_regions(vx,vy).mean())
S,_ = separate_fills(bg, fine, kb)
print("bg in table", bg[50:60,50:60].reshape(-1,3).mean(0), "S in table", S[50:60,50:60].reshape(-1,3).mean(0))
print("bg corner", bg[2:6,2:6].reshape(-1,3).mean(0), "S corner", S[2:6,2:6].reshape(-1,3).mean(0))
print("S row 100:", S[100, ::40].mean(axis=1).round(1))
print("S col 100:", S[::20, 100].mean(axis=1).round(1))
print("bg row 100:", bg[100, ::40].mean(axis=1).round(1))
