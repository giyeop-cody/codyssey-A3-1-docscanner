import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import estimate_background, border_background
img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
bg,shade,tone = estimate_background(img, fills=True)
print("tone in table:", tone[300:400,300:400].reshape(-1,3).mean(0).round(3), "min", tone.min().round(3))
print("tone frac<1:", float((tone.min(axis=2)<1).mean()))
b = border_background(bg)
print("border frac:", b.mean(), "border in table:", b[300:400,300:400].mean())
is_fill = (tone.min(axis=2) < 1-0.03/2) & (b==0)
print("is_fill frac:", is_fill.mean())
