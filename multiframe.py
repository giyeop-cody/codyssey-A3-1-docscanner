"""(12차) Level 4 스캔: 동영상 또는 프레임 폴더에서 여러 장의 시차로 휜 종이를 편다.

    python multiframe.py clip.mp4 [--ref 15] [--n 9] [--step 2] [--focal 3000] [--out output/app]
    python multiframe.py output/webcam/frames_20261210_101500

동영상이면 기준 프레임(기본: 가운데 부근에서 가장 선명한 것) 앞뒤로 step 간격의 n 장을 쓴다.
폴더면 이름 순서대로 읽고, 이름에 _ref 가 붙은 파일을 기준으로 한다 (webcam.py 가 저장한 형식).
휴대폰으로 문서를 찍으며 1~2 초 동안 손을 조금 움직인 동영상이면 된다. 회전만 하지 말고 옆으로 조금 옮겨야 시차가 생긴다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2

from docscan.pipeline import scan_multiview, sharpest


def load_frames(src, ref, n, step):
    if os.path.isdir(src):
        files = sorted(glob.glob(os.path.join(src, "*.jpg")) + glob.glob(os.path.join(src, "*.png")))
        frames = [cv2.imread(f) for f in files]
        r = next((i for i, f in enumerate(files) if "_ref" in os.path.basename(f)), None)
        return frames, (ref if ref is not None else r)
    cap = cv2.VideoCapture(src)
    allf = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        allf.append(f)
    if not allf:
        raise SystemExit(f"프레임을 읽지 못했습니다: {src}")
    if ref is None:
        mid = len(allf) // 2
        lo, hi = max(0, mid - len(allf) // 4), min(len(allf), mid + len(allf) // 4 + 1)
        ref = lo + sharpest(allf[lo:hi]) if hi - lo > 2 else mid
    idx = [ref + step * k for k in range(-(n // 2), n - n // 2) if 0 <= ref + step * k < len(allf)]
    return [allf[i] for i in idx], idx.index(ref)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="동영상 파일 또는 프레임 폴더")
    ap.add_argument("--ref", type=int, default=None, help="기준 프레임 번호 (동영상: 전체 프레임 번호)")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--focal", type=float, default=None, help="초점거리 (px). 모르면 1.2 × 긴 변")
    ap.add_argument("--out", default="output/app")
    args = ap.parse_args(argv)
    frames, ref = load_frames(args.src, args.ref, args.n, args.step)
    res = scan_multiview(frames, ref=ref, focal=args.focal)
    mv = res.dewarp_info.get("multiview", {})
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(os.path.normpath(args.src)))[0] + "_L4"
    if res.warped is not None:
        cv2.imwrite(os.path.join(args.out, f"{stem}_warped.jpg"), res.warped)
        if res.clean is not None:
            cv2.imwrite(os.path.join(args.out, f"{stem}_clean.jpg"), res.clean)
        cv2.imwrite(os.path.join(args.out, f"{stem}_scan.png"), res.scan)
    print(json.dumps({k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in mv.items()},
                     ensure_ascii=False, indent=1))
    print("결과:", "Level 4 (시차 깊이)" if mv.get("accepted") else "Level 3 (한 장)", "->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
