"""(32차) 가로 눌림의 남은 가능성: 한글 음절 주기, 3차 곡면(호 길이). 둘 다 넣지 않음 (README 6.10).

    .venv/bin/python experiments/xstretch_eval.py cubic        # DocUNet 60장: 지금 / 3차 곡면 강제(한도 풂) / 3차 곡면만
    .venv/bin/python experiments/xstretch_eval.py ko_pages     # 과제 cv19 를 Level 4 로 편 결과(줄 간격 고르기 끔)를 '정답 쪽'으로 저장
    .venv/bin/python experiments/xstretch_eval.py ko_cache     # 정답 쪽 x 시드 3개: 합성 휨 -> 정답 사각형 원근 보정 -> 곡면 펴기
    .venv/bin/python experiments/xstretch_eval.py ko_sweep     # 음절 주기 단서 설정별 잉크 IoU (정방향 / 반대 대조)

음절 주기: 줄 띠의 열 잉크 단면을 창(줄 두께의 6~10배)마다 자기상관해 첫 봉우리(줄 두께의 0.5~1.8배)를 글자 간격으로 본다.
줄 두께로 나눠 글꼴 크기를 상쇄하고 x 의 1차 추세로 맞춘 뒤, 간격이 좁은 쪽을 (중앙/추세)**0.5 만큼 늘린다.
합성 휨(make_synth_bookwarp.curl)은 평면 안에서 화소를 미는 것이라 실제 3D 굽힘이 아니다. 그래서 3차 곡면은 DocUNet 에서만 잰다.
결과: results/xstretch_cubic.csv, results/xstretch_korean.csv
"""
import csv
import glob
import itertools
import os
import pickle
import signal
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "scripts")):
    sys.path.insert(0, _p)
SCR = os.path.join(ROOT, "output", "xstretch")
from docscan.dewarp import _line_rows, _robust_line, stretch_map  # noqa: E402
from docscan.preprocess import scan_binarize  # noqa: E402
# ---- 단서 (xcue) ----
def _fit(x, z, w, strength=0.5, max_spread=None):
    c,keep=_robust_line(x,z); z0=np.polyval(c,0.0)
    spread=float(1.4826*np.median(np.abs(z[keep]-np.polyval(c,x[keep])))/z0)
    info={'n':len(z),'slope':round(float(c[0]/z0),4),'spread':round(spread,3)}
    if max_spread is not None and spread>max_spread: return None,{**info,'reason':'spread'}
    xx=np.clip(np.linspace(-1,1,w),x.min(),x.max()); prof=np.polyval(c,xx)
    if np.any(prof<=0): return None,{**info,'reason':'bad'}
    s=np.clip(np.median(prof)/prof,0.7,1.4)**strength; info['ratio']=round(float(s.max()/s.min()),3)
    return s,info

def syllable_cue(binary, close=0.15, max_spread=None):
    """자모를 가로로 조금 이어 음절 성분을 만들고 폭/높이 비."""
    h,w=binary.shape; rows=_line_rows(binary)
    if len(rows)<4: return None,{'reason':'few_lines'}
    t0=np.median([r[3] for r in rows]); ink=(binary<128).astype(np.uint8)
    k=max(1,int(close*t0)); ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(k,1)))
    n,lab,st,cen=cv2.connectedComponentsWithStats(ink,8)
    band=np.zeros(h,bool)
    for y,x0,x1,th in rows: band[max(0,int(y-th)):int(y+th)+1]=True
    bw,bh=st[:,2],st[:,3]
    ok=(np.arange(n)>0)&band[np.clip(cen[:,1].astype(int),0,h-1)]&(bh>0.6*t0)&(bh<1.3*t0)&(bw>0.5*bh)&(bw<1.6*bh)
    if ok.sum()<40: return None,{'reason':'few','n':int(ok.sum())}
    return _fit(2*cen[ok,0]/w-1,bw[ok]/bh[ok],w,max_spread=max_spread)

def apply_x(im,s):
    h,w=im.shape[:2]; mx,my=np.meshgrid(stretch_map(s,w),np.arange(h,dtype=np.float32))
    return cv2.remap(im,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)

def period_cue(binary, win_f=6, thr=0.3, lo_f=0.5, hi_f=1.8, max_spread=None, min_n=30):
    h,w=binary.shape; ink=(binary<128).astype(np.float32); X,Z=[],[]
    for y,x0,x1,th in _line_rows(binary):
        th=max(th,3); a,b=int(y-th/2),int(y+th/2)+1
        p=ink[max(0,a):b,int(x0):int(x1)].mean(0)
        win=int(win_f*th); stp=max(1,int(win/2))
        for s0 in range(0,max(1,len(p)-win),stp):
            q=p[s0:s0+win]-p[s0:s0+win].mean()
            if len(q)<win or q.std()<1e-3: continue
            ac=np.correlate(q,q,'full')[win-1:]; ac/=ac[0]
            lo,hi=int(lo_f*th),min(int(hi_f*th),win-2)
            if hi<=lo+1: continue
            k=lo+int(np.argmax(ac[lo:hi]))
            if ac[k]<thr or k in (lo,hi-1): continue
            d=(ac[k-1]-ac[k+1])/(2*(ac[k-1]-2*ac[k]+ac[k+1])+1e-9)
            X.append(2*(x0+s0+win/2)/w-1); Z.append((k+d)/th)
    if len(Z)<min_n: return None,{'reason':'few','n':len(Z)}
    return _fit(np.array(X),np.array(Z),w,max_spread=max_spread)



def cubic():
    """DocUNet 60장(stage_eval v30 의 pre_dewarp 결과, 정답 방향으로 돌림)에서 곡면 펴기를 세 가지로."""
    import docunet_gt_eval as G
    import pitch_eval as PE
    import docscan.dewarp as D
    import docscan.cubic_sheet as CS

    class TO(Exception):
        pass

    def _alarm(*a):
        raise TO()
    signal.signal(signal.SIGALRM, _alarm)
    pk = os.path.join(SCR, "cubic.pkl")
    os.makedirs(SCR, exist_ok=True)
    res = pickle.load(open(pk, "rb")) if os.path.exists(pk) else {}

    def xy(g, gt):
        f = PE._flow(g, gt)
        m = ~np.isnan(f[..., 0])
        return float(np.abs(f[..., 0][m]).mean()), float(np.abs(f[..., 1][m]).mean())
    for r in sorted(csv.DictReader(open(os.path.join(G.RESULTS, "stage_eval_v30.csv"))), key=lambda r: r["id"]):
        pid = r["id"]
        if pid in res:
            continue
        im = cv2.imread(os.path.join(G.OUT, "stage_v30", f"{pid}_pre_dewarp.jpg"))
        gt = cv2.cvtColor(cv2.imread(os.path.join(G.PAIRS, "scan", pid.split("_")[0] + ".png")), cv2.COLOR_BGR2GRAY)
        rot, _ = G.best_rotation(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), gt)
        if rot:
            im = np.ascontiguousarray(np.rot90(im, k=-rot // 90))
        o = {}

        def ev(name, img):
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            try:
                o[name] = (G.affine_residual(g, gt)[0],) + xy(g, gt)
            except Exception:
                o[name] = None
        signal.alarm(300)   # 한도를 풀면 한 장에서 오래 걸리는 일이 있다 (16_1)
        try:
            ev("pre", im)
            out, info = D.dewarp_surface(im)
            ev("default", out)
            o.update(default_method=info.get("method"), cubic_info=info.get("cubic"))
            keep = D.CUBIC_PREFER, D.CUBIC_TILT_MAX, D.CUBIC_LOSS
            D.CUBIC_PREFER, D.CUBIC_TILT_MAX, D.CUBIC_LOSS = 1e9, 9.0, 1.0
            try:
                out2, info2 = D.dewarp_surface(im)
            finally:
                D.CUBIC_PREFER, D.CUBIC_TILT_MAX, D.CUBIC_LOSS = keep
            ev("forced", out2)
            o["forced_method"] = info2.get("method")
            th = (info2.get("cubic") or {}).get("theta")
            if th is not None:
                mx, my = CS.sheet_maps(np.array(th), im.shape)
                ev("cubic_only", cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
        except TO:
            o["timeout"] = True
        signal.alarm(0)
        res[pid] = o
        pickle.dump(res, open(pk, "wb"))
        print(pid, {k: v for k, v in o.items() if k != "cubic_info"}, flush=True)
    keys = ("pre", "default", "forced", "cubic_only")
    ok = [v for v in res.values() if all(v.get(k) is not None and v[k][0] is not None for k in keys)]
    for k in keys:
        print(k, "res %.2f |x| %.2f |y| %.2f" % tuple(np.mean([v[k] for v in ok], 0)))


def ko_pages():
    import docscan.pipeline as P
    P.PITCH_EVEN = False
    os.makedirs(os.path.join(SCR, "pages"), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "images", "cv19_*.png"))):
        r = P.scan(cv2.imread(f), enhance_output=False)
        cv2.imwrite(os.path.join(SCR, "pages", os.path.basename(f)), r.warped)
        print(f, flush=True)


def ko_cache():
    import make_synth_bookwarp as B
    import docscan.dewarp as D
    from docscan.geometry import order_points, warp
    C = os.path.join(SCR, "cache_ko")
    os.makedirs(C, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(SCR, "pages", "cv19_*.png"))):
        name = os.path.basename(f)[:7]
        page = cv2.resize(cv2.imread(f), (B.W, B.H), interpolation=cv2.INTER_AREA)
        for sd in (0, 1, 2):
            key = f"{name}_{sd}"
            if os.path.exists(f"{C}/{key}_out.png"):
                continue
            rng = np.random.default_rng(300 + sd + sum(map(ord, name)))
            amp = float(rng.uniform(18, 46) * rng.choice([-1, 1]))
            amp_y = float(rng.uniform(10, 40))
            photo, q = B.compose(B.curl(page, amp, amp_y), seed=sd + 7)
            wr = warp(photo, order_points(np.asarray(q, np.float64)), size=(page.shape[1], page.shape[0]))[0]
            out, _ = D.dewarp_surface(wr)
            cv2.imwrite(f"{C}/{key}_page.png", page)
            cv2.imwrite(f"{C}/{key}_out.png", out)
            print(key, amp, flush=True)


def ko_sweep():
    import eval_dewarp as E
    C = os.path.join(SCR, "cache_ko")
    keys = sorted({os.path.basename(f)[:-8] for f in glob.glob(C + "/*_out.png")})
    data = []
    for k in keys:
        page, out = cv2.imread(f"{C}/{k}_page.png"), cv2.imread(f"{C}/{k}_out.png")
        gt = E.normalize(E.ink(page))
        data.append((k, out, scan_binarize(out), lambda x, gt=gt: E.ink_iou(E.normalize(E.ink(x)), gt)))
    base = {k: iou(out) for k, out, b, iou in data}
    for w, t, lo in itertools.product((6, 10), (0.15, 0.3), (0.5, 0.7)):
        r = []
        for k, out, b, iou in data:
            s, info = period_cue(b, win_f=w, thr=t, lo_f=lo)
            if s is not None:
                r.append((base[k], iou(apply_x(out, s)), iou(apply_x(out, 1 / s))))
        if r:
            a = np.array(r)
            d = a[:, 1] - a[:, 0]
            print(f"창 {w} 문턱 {t} 하한 {lo}: 적용 {len(r)}/{len(data)}  그대로 %.4f 정방향 %.4f 반대 %.4f  나아짐 %d 나빠짐 %d"
                  % (*a.mean(0), (d > 0.005).sum(), (d < -0.005).sum()), flush=True)


if __name__ == "__main__":
    {"cubic": cubic, "ko_pages": ko_pages, "ko_cache": ko_cache, "ko_sweep": ko_sweep}[sys.argv[1]]()
