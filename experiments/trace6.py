import cv2, numpy as np, sys
sys.path.insert(0,'.')
from docscan.cells import table_cells
img = np.full((900,1100,3),250,np.uint8); img[100:700,100:1000]=180
for r in range(4):
    y=170+r*140; cv2.line(img,(100,y),(1000,y),(60,60,60),2)
cl, ccol, info = table_cells(img)
print("cells:", info, "n=", len(ccol))
for i,c in enumerate(ccol[:6],1): print(" cell",i,"color",np.round(c,3),"px",int((cl==i).sum()))
