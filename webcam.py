"""웹캠 보드 (선택 과제).

    python webcam.py [--camera 0] [--level 0]

실시간 프레임에서 문서를 검출해 윤곽선을 표시한다.
    s       현재 프레임을 캡처해 변환 결과를 output/webcam/ 에 저장
    q, ESC  종료

실시간성을 위해 기본은 Level 0 (Canny + 윤곽선)이고, 저장할 때는 Level 1 로 한 번 더 처리한다.
macOS 는 터미널 앱에 카메라 권한을 허용해야 할 수 있다.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2

from docscan.pipeline import detect_quad, draw_quad, scan
from docscan.preprocess import resize_max


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--level", type=int, default=0, choices=[0, 1])
    ap.add_argument("--out", default="output/webcam")
    args = ap.parse_args(argv)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다. 권한 또는 장치 번호를 확인하세요.")
        return 1
    os.makedirs(args.out, exist_ok=True)
    print("s: 캡처 및 저장, q: 종료")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small, s = resize_max(frame, 640)
        quad, stage, _, valid, _, _, _ = detect_quad(small, level=args.level)
        vis = draw_quad(small, quad, (0, 255, 0) if valid else (0, 165, 255), 2)
        cv2.putText(vis, f"{stage}  [s]ave  [q]uit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("Webcam Document Scanner", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            res = scan(frame, level=1)
            ts = time.strftime("%Y%m%d_%H%M%S")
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
