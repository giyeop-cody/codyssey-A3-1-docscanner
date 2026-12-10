import cv2, numpy as np, sys
sys.path.insert(0, '.')
from docscan.enhance import enhance

def page(h=900, w=1100, v=250):
    return np.full((h, w, 3), v, np.uint8)

def run(img):
    return enhance(img, crop=False)

# A) 강한 세로 그라데이션 250 -> 150
img = page()
for y in range(150, 750):
    img[y, 150:750] = 250 - int(100 * (y - 150) / 600)
out, b, i = run(img)
col = cv2.cvtColor(out[150:750, 400:500], cv2.COLOR_BGR2GRAY).mean(axis=1)
print(f"A strong gradient : top={col[:20].mean():6.1f} bottom={col[-20:].mean():6.1f} range={col[:20].mean()-col[-20:].mean():5.1f} (want ~100)")

# B) 짙은 회색 칸 170 + 검은 글자
img = page()
cv2.rectangle(img, (150, 150), (700, 500), (170, 170, 170), -1)
cv2.putText(img, "Dark gray cell", (190, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
out, b, i = run(img)
lum = cv2.cvtColor(out[160:490, 160:690], cv2.COLOR_BGR2GRAY)
print(f"B dark gray cell : p50={np.percentile(lum,50):6.1f} (want ~170) p95={np.percentile(lum,95):6.1f}")

# C) 옅은 색 바탕 + 어두운 글자 (파란 머리글)
img = page()
cv2.rectangle(img, (100, 120), (1000, 260), (230, 200, 170), -1)  # BGR pale blue
cv2.putText(img, "BLUE HEADER TEXT", (130, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 2, cv2.LINE_AA)
out, b, i = run(img)
reg = out[125:255, 105:995].reshape(-1,3).astype(np.int16)
print(f"C pale blue hdr  : chroma max={int((reg.max(1)-reg.min(1)).max())} (want >40) mean chroma={float((reg.max(1)-reg.min(1)).mean()):5.1f}")

# D) 칸 안 그라데이션 (표 셀 안 음영)
img = page()
cv2.rectangle(img, (150, 150), (700, 500), (200, 200, 200), -1)
for y in range(150, 500):
    img[y, 150:700] = 240 - int(60 * (y - 150) / 350)
out, b, i = run(img)
col = cv2.cvtColor(out[150:500, 400:500], cv2.COLOR_BGR2GRAY).mean(axis=1)
print(f"D cell gradient  : top={col[:15].mean():6.1f} bottom={col[-15:].mean():6.1f} range={col[:15].mean()-col[-15:].mean():5.1f} (want ~60)")

# E) 회색 글자 + 회색 칸 혼합 (실제 표)
img = page()
cv2.rectangle(img, (100, 100), (1000, 700), (180, 180, 180), -1)
for r in range(4):
    y = 170 + r * 140
    cv2.line(img, (100, y), (1000, y), (60, 60, 60), 2)
    cv2.putText(img, f"row {r} value {r*37}", (140, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (90, 90, 90), 2, cv2.LINE_AA)
out, b, i = run(img)
lum = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
print(f"E table          : bg p50={np.percentile(lum,50):6.1f} (want ~180) min={lum.min():5.1f}  binary ink={(b==0).mean():.1%}")

# F) 사진 영역 (그라데이션+색) 이 흰 화면으로 바뀌는지
img = page()
for y in range(150, 650):
    for x in range(150, 650):
        img[y, x] = (int(120 + 80*np.sin(y/60)), int(80 + 60*np.cos(x/70)), int(200 - 40*np.sin((x+y)/90)))
out, b, i = run(img)
reg = out[150:650, 150:650]
print(f"F photo          : std={reg.reshape(-1,3).std(axis=0).mean():6.1f} (want >20) mean={reg.reshape(-1,3).mean():6.1f} notes={i.notes}")
