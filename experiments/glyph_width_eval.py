"""(31차) 글자 가로폭으로 가로 눌림을 고칠 수 있나: 넣지 않음 (README 6.10).

    .venv/bin/python experiments/glyph_width_eval.py          # DocUNet 60장 (pitch_eval 과 같은 대상·지표): 정방향/반대/뒤집기
    .venv/bin/python experiments/glyph_width_eval.py synth    # 합성 휜 쪽 24장: 잉크 IoU

생각: 가로로 눌리면 글자 높이는 그대로, 폭만 준다. 줄 띠 안의 글자 크기 성분의 폭/높이 비를 x 의 1차 추세로 맞추고,
비가 작은 쪽을 (중앙/추세)**0.5 만큼 가로로 늘린다. 높이로 나누므로 글꼴 크기 차이는 상쇄된다.
결과: DocUNet 6.96 -> 7.50 (반대 7.14, 뒤집기 7.19), 합성 0.571 -> 0.563 (반대 0.589). 신호가 없거나 거꾸로다.
"""
import sys,os,cv2,numpy as np,pickle
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT,'experiments'), os.path.join(ROOT,'scripts')): sys.path.insert(0,p)
import pitch_eval as PE, docunet_gt_eval as G
from docscan.dewarp import _line_rows, _robust_line, stretch_map
from docscan.preprocess import scan_binarize

def glyph_profile(binary, strength=0.5, max_spread=0.25):
    """줄 띠 안의 글자 성분 폭/높이 비를 x 의 1차 추세로 맞춘다. 비가 작은 쪽(눌린 쪽)을 가로로 늘린다."""
    h,w=binary.shape
    rows=_line_rows(binary)
    if len(rows)<4: return None,{'reason':'few_lines'}
    t0=np.median([r[3] for r in rows])
    ink=(binary<128).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(ink,8)
    band=np.zeros(h,bool)
    for y,x0,x1,th in rows: band[max(0,int(y-th)):int(y+th)+1]=True
    bw,bh=st[:,2],st[:,3]
    ok=(np.arange(n)>0)&band[np.clip(cen[:,1].astype(int),0,h-1)]&(bh>0.5*t0)&(bh<1.3*t0)&(bw>0.3*bh)&(bw<2.5*bh)
    if ok.sum()<40: return None,{'reason':'few_glyphs','n':int(ok.sum())}
    x=2*cen[ok,0]/w-1; r=bw[ok]/bh[ok]
    c,keep=_robust_line(x,r)
    r0=np.polyval(c,0.0); res=r[keep]-np.polyval(c,x[keep])
    spread=float(1.4826*np.median(np.abs(res))/r0)
    info={'n':int(ok.sum()),'slope':round(float(c[0]/r0),4),'spread':round(spread,3)}
    xx=np.clip(np.linspace(-1,1,w),x.min(),x.max()); prof=np.polyval(c,xx)
    if np.any(prof<=0): return None,{**info,'reason':'bad_fit'}
    s=np.clip(np.median(prof)/prof,0.7,1.4)**strength
    info['ratio']=round(float(s.max()/s.min()),3)
    return s,info

def apply_x(im,s):
    h,w=im.shape[:2]; mx,my=np.meshgrid(stretch_map(s,w),np.arange(h,dtype=np.float32))
    return cv2.remap(im,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def docunet():
    out = {}
    for pid, im, gt in PE._items():
        g = lambda x: G.affine_residual(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), gt)[0]  # noqa: E731
        s, info = glyph_profile(scan_binarize(im))
        o = {"base": g(im)}
        if s is not None:
            o.update(fwd=g(apply_x(im, s)), inv=g(apply_x(im, 1 / s)), flip=g(apply_x(im, s[::-1])))
        out[pid] = o
        print(pid, o, info, flush=True)
    ap = [v for v in out.values() if None not in (v["base"], v.get("fwd"), v.get("inv"), v.get("flip"))]
    print(len(ap), "장:", {k: round(float(np.mean([v[k] for v in ap])), 3) for k in ("base", "fwd", "inv", "flip")})


def synth():
    import layout_dewarp_eval as L
    import make_synth_bookwarp as B
    import eval_dewarp as E
    import docscan.dewarp as D
    from docscan.geometry import order_points, warp
    R = []
    for i in range(24):
        page, meta = L.render(i)
        rng = np.random.default_rng(100 + i)
        amp, amp_y = float(rng.uniform(18, 46)), float(rng.uniform(10, 40))
        photo, q = B.compose(B.curl(page, amp, amp_y), seed=i)
        gt = E.normalize(E.ink(page))
        wr = warp(photo, order_points(np.asarray(q, np.float64)), size=(page.shape[1], page.shape[0]))[0]
        out, _ = D.dewarp_surface(wr)
        iou = lambda x: E.ink_iou(E.normalize(E.ink(x)), gt)  # noqa: E731
        s, info = glyph_profile(scan_binarize(out))
        if s is None:
            continue
        R.append(dict(base=iou(out), fwd=iou(apply_x(out, s)), inv=iou(apply_x(out, 1 / s))))
        print(i, R[-1], info, flush=True)
    print(len(R), "장:", {k: round(float(np.mean([r[k] for r in R])), 4) for k in ("base", "fwd", "inv")})


if __name__ == "__main__":
    synth() if sys.argv[1:] == ["synth"] else docunet()
