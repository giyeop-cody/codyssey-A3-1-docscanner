"""문서 스캐너 애플리케이션.

사용 예:
    python scanner.py data/images/cv19_08.png              # GUI: 단계별 창 5개 + 트랙바
    python scanner.py photo.jpg --no-gui --out output/demo  # GUI 없는 환경(Colab 등): 파일로 저장
    python scanner.py photo.jpg --level 3 --pdf             # 곡률 보정까지 + PDF 내보내기

GUI 조작:
    트랙바  Blur Kernel / Canny Low / Canny High / Level 을 바꾸면 즉시 다시 처리한다.
    s       현재 결과를 저장 (scanned_*.png, warped_*.jpg, clean_*.jpg, steps_*.jpg)
    p       현재 결과를 PDF 로 저장
    q, ESC  종료
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2

from docscan.pdf_export import save_pdf
from docscan.pipeline import scan
from docscan.preprocess import odd, resize_max
from docscan.visualize import STEP_NAMES, montage, step_images

PANEL = "Trackbar Panel"


def save_outputs(image, res, out_dir: str, stem: str, pdf: bool = False) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    steps = step_images(image, res)
    p = os.path.join(out_dir, f"steps_{stem}.jpg")
    cv2.imwrite(p, montage(steps), [cv2.IMWRITE_JPEG_QUALITY, 90])
    paths.append(p)
    if res.scan is not None:
        p1 = os.path.join(out_dir, f"scanned_{stem}.png")
        p2 = os.path.join(out_dir, f"warped_{stem}.jpg")
        cv2.imwrite(p1, res.scan)
        cv2.imwrite(p2, res.warped, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths += [p1, p2]
        if res.clean is not None:  # (7차) 그림자·배경·구김·노이즈 제거, 선명화, 여백 자르기
            p3 = os.path.join(out_dir, f"clean_{stem}.jpg")
            cv2.imwrite(p3, res.clean, [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(p3)
        if pdf:
            paths.append(save_pdf([res.scan], os.path.join(out_dir, f"scanned_{stem}.pdf")))
    return paths


def run_gui(image, stem: str, out_dir: str, level: int, blur: int, low: int, high: int) -> None:
    disp_h = 480
    cv2.namedWindow(PANEL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PANEL, 520, 200)
    cv2.createTrackbar("Blur Kernel", PANEL, blur, 31, lambda v: None)
    cv2.createTrackbar("Canny Low", PANEL, low, 255, lambda v: None)
    cv2.createTrackbar("Canny High", PANEL, high, 255, lambda v: None)
    cv2.createTrackbar("Level", PANEL, level, 4, lambda v: None)
    for i, name in enumerate(STEP_NAMES):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(name, 40 + (i % 3) * 420, 40 + (i // 3) * 520)
    last, res = None, None
    while True:
        k = odd(max(1, cv2.getTrackbarPos("Blur Kernel", PANEL)))
        lo = cv2.getTrackbarPos("Canny Low", PANEL)
        hi = max(cv2.getTrackbarPos("Canny High", PANEL), lo + 1)
        lv = cv2.getTrackbarPos("Level", PANEL)
        params = (k, lo, hi, lv)
        if params != last:
            res = scan(image, level=lv, blur_k=k, low=lo, high=hi)
            for name, img in step_images(image, res).items():
                small, _ = resize_max(img, 1000)
                h, w = small.shape[:2]
                cv2.imshow(name, cv2.resize(small, (int(w * disp_h / h), disp_h)))
                cv2.resizeWindow(name, int(w * disp_h / h), disp_h)
            print(f"blur={k} low={lo} high={hi} level={lv} -> {res.stage} ({res.reason})")
            last = params
        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            for p in save_outputs(image, res, out_dir, stem):
                print("saved:", p)
        if key == ord("p") and res.scan is not None:
            print("saved:", save_pdf([res.scan], os.path.join(out_dir, f"scanned_{stem}.pdf")))
    cv2.destroyAllWindows()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="OpenCV 문서 스캐너")
    ap.add_argument("image", nargs="?", help="입력 이미지 경로 (생략하면 입력을 묻는다)")
    ap.add_argument("--level", type=int, default=4, choices=[0, 1, 2, 3, 4],
                    help="0=윤곽선, 1=+평탄화·폴백·GrabCut·정밀화, 2=+종이 위아래 외곽 곡률, "
                         "3=+외곽선 경계 보정(Coons), 4=+글줄 곡면 (여러 장 시차는 multiframe.py)")
    ap.add_argument("--blur", type=int, default=5, help="가우시안 커널 크기 (홀수)")
    ap.add_argument("--low", type=int, default=50, help="Canny low threshold")
    ap.add_argument("--high", type=int, default=150, help="Canny high threshold")
    ap.add_argument("--aspect", default="auto", choices=["auto", "edges"],
                    help="출력 종횡비: auto=사영기하로 추정(보너스2), edges=변 길이")
    ap.add_argument("--out", default="output/app", help="결과 저장 폴더")
    ap.add_argument("--no-gui", action="store_true", help="창 없이 결과만 저장 (Colab 등)")
    ap.add_argument("--pdf", action="store_true", help="결과를 PDF 로도 저장 (보너스3)")
    ap.add_argument("--no-split", action="store_true",
                    help="(9차) 콜라주(여러 사진을 이어 붙인 영상)를 패널마다 나눠 스캔하지 않는다")
    ap.add_argument("--no-enhance", action="store_true",
                    help="후처리(그림자·배경·구김·노이즈 제거, 선명화, 여백 자르기)를 끄고 예전 이진화만 쓴다")
    args = ap.parse_args(argv)

    path = args.image or input("이미지 경로: ").strip().strip('"')
    image = cv2.imread(path)
    if image is None:
        print(f"이미지를 읽을 수 없습니다: {path}", file=sys.stderr)
        return 1
    stem = os.path.splitext(os.path.basename(path))[0]
    if args.no_gui and not args.no_split:
        from docscan.multi import split_panels
        boxes = split_panels(image)
        if len(boxes) > 1:   # (9차) 콜라주: 이음선으로 나눈 패널마다 따로 스캔한다
            print(f"collage: {len(boxes)} panels")
            ok = 0
            for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
                sub = image[y0:y1, x0:x1].copy()
                r = scan(sub, args.level, odd(args.blur), args.low, args.high, aspect_mode=args.aspect,
                         enhance_output=not args.no_enhance)
                print(f"panel {i} box=({x0},{y0},{x1},{y1}) stage={r.stage} valid={r.valid} reason={r.reason}")
                ok += r.scan is not None
                for p in save_outputs(sub, r, args.out, f"{stem}_p{i}", pdf=args.pdf):
                    print("saved:", p)
            return 0 if ok else 2
    if args.no_gui:
        res = scan(image, args.level, odd(args.blur), args.low, args.high, aspect_mode=args.aspect,
                   enhance_output=not args.no_enhance)
        print(f"stage={res.stage} valid={res.valid} reason={res.reason}")
        if res.quad is not None:
            print("corners (TL, TR, BR, BL):", res.quad.round(1).tolist())
        if res.enhance_info is not None:   # (8차) 자동 진단한 열화 유형과 조절한 규칙
            print("types:", ", ".join(res.enhance_info.types) or "-", res.enhance_info.notes or "")
        for p in save_outputs(image, res, args.out, stem, pdf=args.pdf):
            print("saved:", p)
        return 0 if res.scan is not None else 2
    run_gui(image, stem, args.out, args.level, args.blur, args.low, args.high)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
