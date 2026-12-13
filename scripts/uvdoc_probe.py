"""(질문 28) "3D doc" 계열 학습 모델(UVDoc) 을 우리 합성 장면에 돌려 보고 기존 파이프라인과 비교한다.

3D doc 계열(DewarpNet / DocUNet / UVDoc) 은 한 장에서 3D 형상 또는 2D 그리드를 **학습으로** 예측한다.
우리 L5 는 카메라가 움직여야만(프레임이 여러 장 있어야만) 깊이를 잴 수 있는 전통 CV 다. 두 접근의
차이를 같은 장면에서 숫자로 비교한다.

  PYTHONPATH=. .venv/bin/python scripts/uvdoc_probe.py [--uvdoc /tmp/UVDoc-main]
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from docscan.dewarp import straightness                     # noqa: E402
from docscan.preprocess import scan_binarize                # noqa: E402
from docscan.geometry import order_points, warp             # noqa: E402
from docscan.multiview import multiview_dewarp              # noqa: E402
from parallax_meter_probe import render                     # noqa: E402


def bow(img):
    s = straightness(scan_binarize(img))
    return s["bow"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uvdoc", default="/tmp/UVDoc-main")
    ap.add_argument("--amp", type=float, default=12.0)
    a = ap.parse_args()

    sys.path.insert(0, a.uvdoc)
    from utils import IMG_SIZE, bilinear_unwarping                 # noqa: E402
    from model import UVDocnet                                    # noqa: E402
    import torch                                                  # noqa: E402

    # ---- 장면: 철부가 볼록한 페이지 + 텍스처 배경 (GT 는 평평한 페이지)
    f0, q0 = render(a.amp, 0.0)
    f1, _ = render(a.amp, 8.0)
    f2, _ = render(a.amp, 16.0)
    out_dir = os.path.join(ROOT, ".tmp")
    os.makedirs(out_dir, exist_ok=True)

    res = {"amp_mm": a.amp}

    # ---- L1 / L5 / L5+L4
    l1, _ = warp(f0, order_points(q0.astype(np.float32)))
    res["bow_L1"] = bow(l1)
    mv, info, _ = multiview_dewarp([f0, f1, f2], 0, order_points(q0.astype(np.float32)), return_maps=True)
    res["bow_L5"] = bow(mv) if mv is not None else None
    res["L5_gate"] = bool(info.get("ok"))
    if mv is not None:
        from docscan.dewarp import dewarp_surface
        dw, dinfo, _ = dewarp_surface(mv, return_maps=True)
        res["bow_L5_L4"] = bow(dw)
        cv2.imwrite(os.path.join(out_dir, "uv_l5.png"), mv)
        cv2.imwrite(os.path.join(out_dir, "uv_l5_l4.png"), dw)

    # ---- UVDoc
    model = UVDocnet(num_filter=32, kernel_size=5)
    ckpt = torch.load(os.path.join(a.uvdoc, "model", "best_model.pkl"), map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    img = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    # demo.py 와 같은 순서: cv2.resize 의 dsize 는 (폭, 높이) = (488, 712) — 즉 입력 텐서는 (3, 712, 488)
    inp = torch.from_numpy(cv2.resize(img, tuple(IMG_SIZE)).transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        pts, _ = model(inp)
    size = img.shape[:2][::-1]
    un = bilinear_unwarping(warped_img=torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0),
                            point_positions=pts.unsqueeze(0) if pts.dim() == 3 else pts,
                            img_size=tuple(size))
    out = (un[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, "uv_uvdoc.png"), out)
    res["bow_UVDoc"] = bow(out)
    # 공정한 비교: UVDoc 출력은 배경까지 담고 있어 bow 가 부풀려진다. 우리 파이프라인과 같은 뒷처리
    # (출력에서 종이를 다시 찾아 잘라 내기 = "다시 갤러리에서 불러오기") 를 똑같이 해 준다.
    from docscan.pipeline import detect_quad
    qd = detect_quad(out, 0)[0] or detect_quad(out, 1)[0]
    if qd is not None:
        cropped, _ = warp(out, order_points(qd.astype(np.float32)))
        cv2.imwrite(os.path.join(out_dir, "uv_uvdoc_crop.png"), cropped)
        res["bow_UVDoc_crop"] = bow(cropped)
    else:
        res["bow_UVDoc_crop"] = None
    res["uvdoc_params_M"] = round(n_params / 1e6, 2)

    print("파라미터 %.1f M" % (n_params / 1e6))
    for k in ("bow_L1", "bow_L5", "bow_L5_L4", "bow_UVDoc", "bow_UVDoc_crop"):
        v = res.get(k)
        print(f"{k:12s} {v if v is None else round(v, 4)}")
    print("L5 관문 통과:", res["L5_gate"])

    # ---- ONNX 로 내보내 보기 (안드로이드에서 돌리려면 이 크기가 APK 에 붙는다)
    try:
        import torch.onnx
        dummy = torch.randn(1, 3, *IMG_SIZE)
        p = os.path.join(out_dir, "uvdoc.onnx")
        torch.onnx.export(model, dummy, p, input_names=["img"], output_names=["grid"],
                          opset_version=13, dynamo=False)
        print("ONNX 크기 %.1f MB" % (os.path.getsize(p) / 1e6))
        res["onnx_mb"] = round(os.path.getsize(p) / 1e6, 1)
    except Exception as e:
        print("ONNX 내보내기 실패:", repr(e)[:200])

    import json
    json.dump(res, open(os.path.join(out_dir, "uvdoc_probe.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
