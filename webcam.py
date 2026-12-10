"""웹캠 보드 (선택 과제).

    python webcam.py [--camera 0] [--level 0] [--save-level 4] [--window 9]

실시간 프레임에서 문서를 검출해 윤곽선을 표시한다.
    s       현재 프레임을 캡처해 변환 결과를 output/webcam/ 에 저장
    q, ESC  종료

실시간성을 위해 기본은 Level 0 (Canny + 윤곽선)이고, 저장할 때는 --save-level (기본 4) 로 한 번 더 처리한다.
(12차) 미리보기 동안 최근 프레임을 항상 window 장 들고 있다가(링 버퍼), s 를 누르면 뒤로 window/2 장을 더 받아
누른 순간의 프레임을 기준으로 앞뒤 프레임의 시차로 종이의 3차원 모양을 재서 편다 (Level 4).
카메라가 거의 안 움직였으면 시차가 없어 Level 3 결과를 쓴다. 프레임은 frames_<시각>/ 에도 저장해 다시 돌려 볼 수 있다
(python multiframe.py output/webcam/frames_<시각>).
macOS 는 터미널 앱에 카메라 권한을 허용해야 할 수 있다.
"""
from __future__ import annotations

import argparse
import os
import time
from collections import deque

import cv2

from docscan.pipeline import detect_quad, draw_quad, scan, scan_multiview
from docscan.preprocess import resize_max


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--level", type=int, default=0, choices=[0, 1])
    ap.add_argument("--save-level", type=int, default=4, choices=[1, 2, 3, 4])
    ap.add_argument("--window", type=int, default=9, help="(Level 4) 링 버퍼 프레임 수: 누르기 전 절반 + 후 절반")
    ap.add_argument("--out", default="output/webcam")
    args = ap.parse_args(argv)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다. 권한 또는 장치 번호를 확인하세요.")
        return 1
    os.makedirs(args.out, exist_ok=True)
    print("s: 캡처 및 저장, q: 종료")
    ring = deque(maxlen=max(2, args.window))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ring.append(frame)
        small, s = resize_max(frame, 640)
        quad, stage, _, valid, _, _, _ = detect_quad(small, level=args.level)
        vis = draw_quad(small, quad, (0, 255, 0) if valid else (0, 165, 255), 2)
        cv2.putText(vis, f"{stage}  [s]ave  [q]uit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("Webcam Document Scanner", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            ts = time.strftime("%Y%m%d_%H%M%S")
            if args.save_level == 4:
                # 누른 뒤 window/2 장을 더 받는다 (기준 = 누른 순간의 프레임)
                frames = list(ring)
                ref = len(frames) - 1
                for _ in range(args.window // 2):
                    ok2, f2 = cap.read()
                    if not ok2:
                        break
                    frames.append(f2)
                    cv2.imshow("Webcam Document Scanner", cv2.putText(resize_max(f2, 640)[0], "hold...", (10, 50),
                                                                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2))
                    cv2.waitKey(1)
                fdir = os.path.join(args.out, f"frames_{ts}")
                os.makedirs(fdir, exist_ok=True)
                for i, f2 in enumerate(frames):
                    cv2.imwrite(os.path.join(fdir, f"{i:03d}{'_ref' if i == ref else ''}.jpg"), f2)
                res = scan_multiview(frames, ref=ref)
                mv = res.dewarp_info.get("multiview", {})
                print("Level 4:", "accepted" if mv.get("accepted") else f"Level 3 사용 ({mv.get('reason')})",
                      {k: mv.get(k) for k in ("tracks", "parallax", "ba_rms")})
            else:
                res = scan(frame, level=args.save_level)
            cv2.imwrite(os.path.join(args.out, f"frame_{ts}.jpg"), frame)
            if res.scan is not None:
                cv2.imwrite(os.path.join(args.out, f"scanned_{ts}.png"), res.scan)
                cv2.imwrite(os.path.join(args.out, f"warped_{ts}.jpg"), res.warped)
                if res.clean is not None:
                    cv2.imwrite(os.path.join(args.out, f"clean_{ts}.jpg"), res.clean)
                print("saved:", ts, res.stage)
            else:
                print("문서를 찾지 못했습니다:", res.reason)
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
