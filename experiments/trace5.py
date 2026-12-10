import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.enhance import estimate_background, border_background, border_objects
img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
bg,shade,tone = estimate_background(img, fills=True)
r = img.astype(np.float32)/np.maximum(shade,1.0)
b1 = border_background(bg)
obj = border_objects(img, r, paper=None)
print("border_background:", b1.mean(), "objects:", obj.mean(), "border total:", (b1|obj).mean())
print("obj in table:", obj[300:400,300:400].mean())
