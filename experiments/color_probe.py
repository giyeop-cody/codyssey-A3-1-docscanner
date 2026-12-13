"""색 손실 프로브: 회색 면·그라데이션·옅은 색 인쇄물이 하얗게 날아가는지 잰다."""
import cv2, numpy as np, sys
sys.path.insert(0, '.')
from docscan.enhance import enhance

def page(h=900, w=1100, v=250):
    return np.full((h, w, 3), v, np.uint8)

def run(name, img):
    out, binary, info = enhance(img, crop=False)
    return out, binary, info

# 1) 회색 표 칸 + 검은 글자
img = page()
cv2.rectangle(img, (150, 150), (700, 500), (200, 200, 200), -1)
cv2.putText(img, "Cell A1 123", (190, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
cv2.putText(img, "Cell B2 456", (190, 350), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
out, b, info = run("gray_cell", img)
inner = out[160:490, 160:690]
lum = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
non_text = lum > 120
print(f"1 gray_cell    : fill mean={lum[non_text].mean():6.1f} (want ~200)  paper={cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[50:100,50:100].mean():5.1f}  notes={info.notes}")

# 2) 세로 그라데이션 (흰 → 연회색)
img = page()
for y in range(150, 750):
    v = 250 - int(70 * (y - 150) / 600)
    img[y, 150:750] = v
out, b, info = run("gradient", img)
col = cv2.cvtColor(out[150:750, 400:500], cv2.COLOR_BGR2GRAY).mean(axis=1)
print(f"2 gradient     : top={col[:20].mean():6.1f} bottom={col[-20:].mean():6.1f} range={col[:20].mean()-col[-20:].mean():5.1f} (want range ~70)  notes={info.notes}")

# 3) 옅은 색 글자
img = page()
cv2.putText(img, "PALE RED 0123", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (170, 170, 235), 3, cv2.LINE_AA)  # BGR pale red
out, b, info = run("pale_text", img)
reg = out[200:330, 110:800]
chroma = (reg.max(axis=2).astype(np.int16) - reg.min(axis=2).astype(np.int16))
print(f"3 pale_text    : max chroma={chroma.max()} mean chroma={chroma.mean():5.1f}  min lum={cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).min():5.1f}  notes={info.notes}")

# 4) 회색 본문 글자
img = page()
cv2.putText(img, "Gray body text 0123456789", (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (185, 185, 185), 3, cv2.LINE_AA)
out, b, info = run("gray_text", img)
reg = cv2.cvtColor(out[220:330, 70:900], cv2.COLOR_BGR2GRAY)
print(f"4 gray_text    : min lum={reg.min():5.1f} p5={np.percentile(reg,5):6.1f} mean={reg.mean():6.1f}  notes={info.notes}")

# 5) 회색 상자 + 흰 글자
img = page()
cv2.rectangle(img, (150, 150), (700, 400), (200, 200, 200), -1)
cv2.putText(img, "WHITE ON GRAY", (180, 290), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
out, b, info = run("box_white_text", img)
lum = cv2.cvtColor(out[150:400, 150:700], cv2.COLOR_BGR2GRAY)
print(f"5 box_white    : box p50={np.percentile(lum,50):6.1f} (want ~200) white text p99={np.percentile(lum,99):6.1f} (want ~255)  notes={info.notes}")

# 6) 색 그라데이션 (파랑 → 흰)
img = page()
for y in range(150, 750):
    t = (y - 150) / 600
    img[y, 150:750] = (int(250 * t + 40 * (1 - t)), int(250 * t + 120 * (1 - t)), int(250 * t + 240 * (1 - t)))
out, b, info = run("color_gradient", img)
reg = out[150:750, 400:500].reshape(-1, 3).astype(np.int16)
print(f"6 color_grad   : chroma range={int((reg.max(1)-reg.min(1)).max())} (want >60)  mean lum={cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean():6.1f}  notes={info.notes}")

# 7) 옅은 회색 패널 (측면 음영)
img = page()
img[100:800, 800:1000] = (215, 215, 215)
cv2.putText(img, "Panel text", (820, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
out, b, info = run("panel", img)
lum = cv2.cvtColor(out[100:800, 800:1000], cv2.COLOR_BGR2GRAY)
print(f"7 panel        : panel p50={np.percentile(lum,50):6.1f} (want ~215)  notes={info.notes}")
