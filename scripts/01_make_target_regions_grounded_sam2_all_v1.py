from pathlib import Path
import os
import json
import time
import traceback
import importlib.util

import numpy as np
from PIL import Image, ImageDraw


BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
MANIFEST = BASE / "batch_manifest_v1.jsonl"
LOG_DIR = BASE / "logs"
REPORT = LOG_DIR / "01_single_object_sam2_regions_report_v1.json"

# 仍然复用原基础脚本里的 SAM2 配置、checkpoint、build_sam2、SAM2ImagePredictor。
# 注意：本脚本不再加载 GroundingDINO，不再调用 GroundingDINO predict。
BASE_SCRIPT = BASE / "scripts/01_make_target_region_grounded_sam2_v1.py"

# 单物体输入模式。
REGION_ID = "region_0"
TARGET_REGION_SOURCE = "single_object_full_image_sam2"

# SAM2 开关。默认启用；如果 SAM2 失败，会自动 fallback 到全白 mask。
ENABLE_SAM2 = os.environ.get("ENABLE_SAM2", "1") == "1"

# SAM2 prompt 模式：
# full_box: 使用整图 box 作为提示。
# full_box_center_point: 使用整图 box + 图片中心正点作为提示。
SAM2_PROMPT_MODE = os.environ.get("SAM2_PROMPT_MODE", "full_box_center_point")

# 如果 SAM2 失败，是否用全白 mask 兜底。
FALLBACK_WHITE_MASK = os.environ.get("FALLBACK_WHITE_MASK", "1") == "1"


def read_manifest(path: Path):
    rows = []
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def load_base_module():
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(
            f"base script not found: {BASE_SCRIPT}\n"
            "请确认 scripts/01_make_target_region_grounded_sam2_v1.py 是否存在。"
        )

    spec = importlib.util.spec_from_file_location("sam2_base_v1", str(BASE_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_base_module_for_sam2(base):
    required_attrs = [
        "DEVICE",
        "SAM2_CONFIG",
        "SAM2_CHECKPOINT",
        "build_sam2",
        "SAM2ImagePredictor",
        "save_mask_png",
        "save_context_crop",
        "save_masked_crop",
    ]

    missing = [x for x in required_attrs if not hasattr(base, x)]
    if missing:
        raise AttributeError(
            "base script missing required SAM2 attributes/functions: "
            + ", ".join(missing)
            + f"\nbase script = {BASE_SCRIPT}"
        )


def sam_score_to_float(x):
    try:
        return float(np.asarray(x).reshape(-1)[0])
    except Exception:
        return None


def make_white_mask(h, w):
    return np.ones((h, w), dtype=bool)


def load_image_rgb(image_path: Path):
    image_rgb = Image.open(image_path).convert("RGB")
    image_source = np.array(image_rgb)
    h, w = image_source.shape[:2]
    return image_rgb, image_source, w, h


def make_single_object_box(w, h):
    # bbox 使用图像坐标闭开语义，兼容 PIL crop。
    return [0.0, 0.0, float(w), float(h)]


def run_sam2_single_object(predictor, image_source, w, h):
    """
    对单物体图片生成一个 SAM2 mask。
    如果 SAM2_PROMPT_MODE=full_box_center_point，则使用整图 box + 中心点。
    否则只使用整图 box。
    """
    full_box = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)

    predictor.set_image(image_source)

    if SAM2_PROMPT_MODE == "full_box_center_point":
        point_coords = np.array([[float(w) / 2.0, float(h) / 2.0]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)

        masks, scores, logits = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=full_box,
            multimask_output=True,
        )
    else:
        masks, scores, logits = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=full_box,
            multimask_output=True,
        )

    masks = np.asarray(masks)

    # 常见情况：
    # multimask_output=True 可能返回 [3, H, W]
    # 部分版本可能返回 [1, 3, H, W] 或 [1, H, W]
    if masks.ndim == 4:
        masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1])
    elif masks.ndim == 2:
        masks = masks[None, :, :]

    scores_arr = np.asarray(scores).reshape(-1) if scores is not None else np.array([])

    if masks.shape[0] == 0:
        raise RuntimeError("SAM2 returned no masks.")

    if scores_arr.size == masks.shape[0]:
        best_idx = int(np.argmax(scores_arr))
    else:
        # 没有 score 时，选面积最大的 mask。
        areas = [int(m.astype(bool).sum()) for m in masks]
        best_idx = int(np.argmax(areas))

    selected_mask = masks[best_idx].astype(bool)
    selected_score = float(scores_arr[best_idx]) if scores_arr.size > best_idx else None

    return selected_mask, selected_score, {
        "num_masks": int(masks.shape[0]),
        "best_mask_index": best_idx,
        "scores": [float(x) for x in scores_arr.tolist()] if scores_arr.size else [],
        "prompt_mode": SAM2_PROMPT_MODE,
    }


def save_visualization(image_rgb: Image.Image, box, mask, out_path: Path):
    """
    保存简单可视化：红框 + 半透明 mask。
    不依赖 cv2，避免额外环境问题。
    """
    vis = image_rgb.copy().convert("RGBA")
    overlay = Image.new("RGBA", vis.size, (0, 0, 0, 0))

    mask_uint8 = (mask.astype(np.uint8) * 120)
    mask_img = Image.fromarray(mask_uint8, mode="L")
    color_layer = Image.new("RGBA", vis.size, (255, 0, 0, 0))
    color_layer.putalpha(mask_img)
    overlay = Image.alpha_composite(overlay, color_layer)

    vis = Image.alpha_composite(vis, overlay)

    draw = ImageDraw.Draw(vis)
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 0, 0, 255), width=4)
    draw.text((max(0, x1 + 5), max(0, y1 + 5)), "single_object_full_image", fill=(255, 0, 0, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.convert("RGB").save(out_path, quality=95)


def write_single_object_raw_json(
    raw_json: Path,
    image_id,
    image_path,
    w,
    h,
    box,
    sam_score,
    sam_debug,
    sam_status,
):
    raw = {
        "image_id": image_id,
        "image_path": str(image_path),
        "target_region_source": TARGET_REGION_SOURCE,
        "detector_removed": True,
        "groundingdino_used": False,
        "sam2_used": ENABLE_SAM2,
        "sam2_status": sam_status,
        "sam2_prompt_mode": SAM2_PROMPT_MODE,
        "image_size": {
            "width": w,
            "height": h,
        },
        "num_detections": 1,
        "detections": [
            {
                "det_index": 0,
                "detection_phrase": "single_object_full_image",
                "phrase": "single_object_full_image",
                "score": 1.0,
                "sam_score": sam_score,
                "box_xyxy": [round(float(v), 2) for v in box],
                "bbox_width": round(float(box[2] - box[0]), 2),
                "bbox_height": round(float(box[3] - box[1]), 2),
                "bbox_area": round(float((box[2] - box[0]) * (box[3] - box[1])), 2),
                "bbox_area_ratio_in_image": 1.0,
            }
        ],
        "sam_debug": sam_debug,
        "note": (
            "GroundingDINO has been removed because upstream input is guaranteed "
            "to contain one single object. This stage creates exactly one full-image "
            "region per image and optionally uses SAM2 as foreground mask evidence."
        ),
    }

    raw_json.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(MANIFEST)

    base = load_base_module()
    check_base_module_for_sam2(base)

    print("========== 01 Single-Object SAM2 Regions V1 ==========")
    print(f"base_script={BASE_SCRIPT}")
    print(f"manifest={MANIFEST}")
    print(f"rows={len(rows)}")
    print(f"device={base.DEVICE}")
    print(f"enable_sam2={ENABLE_SAM2}")
    print(f"sam2_prompt_mode={SAM2_PROMPT_MODE}")
    print(f"fallback_white_mask={FALLBACK_WHITE_MASK}")
    print()

    predictor = None

    if ENABLE_SAM2:
        print("[1/2] loading SAM2 ...")
        sam2_model = base.build_sam2(
            config_file=base.SAM2_CONFIG,
            ckpt_path=str(base.SAM2_CHECKPOINT),
            device=base.DEVICE,
        )
        predictor = base.SAM2ImagePredictor(sam2_model)
    else:
        print("[1/2] SAM2 disabled, using white masks.")

    ok = 0
    failed = 0
    fallback_count = 0
    results = []

    print("[2/2] processing single-object images ...")

    for row_idx, row in enumerate(rows, start=1):
        image_id = row["image_id"]
        image_path = Path(row["image_path"])
        target_dir = Path(row["target_region_dir"])
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            image_rgb, image_source, w, h = load_image_rgb(image_path)

            selected_box = make_single_object_box(w, h)
            context_box = selected_box[:]
            bbox_w = float(w)
            bbox_h = float(h)
            bbox_area = float(w * h)
            bbox_aspect_ratio = float(bbox_w / max(1.0, bbox_h))

            sam_score = None
            sam_status = "disabled"
            sam_debug = {}

            if ENABLE_SAM2 and predictor is not None:
                try:
                    selected_mask, sam_score, sam_debug = run_sam2_single_object(
                        predictor=predictor,
                        image_source=image_source,
                        w=w,
                        h=h,
                    )
                    sam_status = "ok"
                except Exception as e:
                    if not FALLBACK_WHITE_MASK:
                        raise
                    selected_mask = make_white_mask(h, w)
                    sam_status = "failed_fallback_white_mask"
                    fallback_count += 1
                    sam_debug = {
                        "error": repr(e),
                        "traceback": traceback.format_exc(),
                    }
            else:
                selected_mask = make_white_mask(h, w)

            mask_area_pixels = int(selected_mask.sum())

            mask_path = target_dir / "mask_0.png"
            context_crop_path = target_dir / "context_crop_0.png"
            masked_crop_path = target_dir / "masked_crop_0.png"
            vis_path = target_dir / "single_object_sam2_region_vis.jpg"
            raw_json = target_dir / "single_object_region_raw.json"

            base.save_mask_png(selected_mask, mask_path)
            base.save_context_crop(image_rgb, context_box, context_crop_path)
            base.save_masked_crop(image_rgb, selected_mask, selected_box, masked_crop_path)
            save_visualization(image_rgb, selected_box, selected_mask, vis_path)

            write_single_object_raw_json(
                raw_json=raw_json,
                image_id=image_id,
                image_path=image_path,
                w=w,
                h=h,
                box=selected_box,
                sam_score=sam_score,
                sam_debug=sam_debug,
                sam_status=sam_status,
            )

            region = {
                "region_id": REGION_ID,
                "source_det_index": 0,

                # 兼容旧字段：02/03/06 后续仍然能读。
                "detection_phrase": "single_object_full_image",
                "score": 1.0,
                "sam_score": sam_score,
                "bbox_xyxy": [round(float(v), 2) for v in selected_box],
                "context_bbox_xyxy": [round(float(v), 2) for v in context_box],
                "bbox_width": round(bbox_w, 2),
                "bbox_height": round(bbox_h, 2),
                "bbox_area": round(bbox_area, 2),
                "bbox_aspect_ratio": round(bbox_aspect_ratio, 6),
                "mask_area_pixels": mask_area_pixels,
                "mask_area_ratio_in_image": round(mask_area_pixels / max(1, w * h), 8),
                "mask_area_ratio_in_bbox": round(mask_area_pixels / max(1.0, bbox_area), 8),
                "mask_path": str(mask_path),
                "context_crop_path": str(context_crop_path),
                "masked_crop_path": str(masked_crop_path),

                # 新字段：明确记录新策略。
                "region_source": TARGET_REGION_SOURCE,
                "single_object_assumption": True,
                "groundingdino_used": False,
                "sam2_used": ENABLE_SAM2,
                "sam2_status": sam_status,
                "sam2_prompt_mode": SAM2_PROMPT_MODE,
                "note": (
                    "This region is generated under the single-object-image assumption. "
                    "GroundingDINO is not used. The full image is treated as the target asset region; "
                    "SAM2 mask is retained as visual evidence for downstream VLM."
                ),
            }

            target_manifest = {
                "image_id": image_id,
                "image_path": str(image_path),
                "status": "ok",
                "target_region_source": TARGET_REGION_SOURCE,
                "single_object_assumption": True,
                "groundingdino_used": False,
                "sam2_used": ENABLE_SAM2,
                "sam2_status": sam_status,
                "sam2_prompt_mode": SAM2_PROMPT_MODE,
                "device": str(base.DEVICE),
                "image_size": {
                    "width": w,
                    "height": h,
                },

                # 兼容旧字段。
                "num_raw_detections": 1,
                "num_regions": 1,
                "selection_policy": (
                    "single-object input: exactly one full-image region is forwarded; "
                    "GroundingDINO detection is removed."
                ),
                "regions": [region],
                "raw_detections_json": str(raw_json),
                "visualization_path": str(vis_path),

                "note": (
                    "01 has been changed from GroundingDINO+SAM2 multi-region proposal "
                    "to single-object full-image region generation with optional SAM2 mask."
                ),
            }

            target_manifest_path = target_dir / "target_region_manifest.json"
            target_manifest_path.write_text(
                json.dumps(target_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            ok += 1

            results.append({
                "image_id": image_id,
                "status": "ok",
                "num_regions": 1,
                "target_region_manifest": str(target_manifest_path),
                "visualization_path": str(vis_path),
                "sam2_status": sam_status,
                "sam_score": sam_score,
            })

            print(
                f"[{row_idx}/{len(rows)}] {image_id} "
                f"status=ok regions=1 sam2_status={sam_status}"
            )

        except Exception as e:
            failed += 1

            err_json = target_dir / "target_region_error_v1.json"
            err_json.write_text(
                json.dumps({
                    "image_id": image_id,
                    "image_path": str(image_path),
                    "status": "failed",
                    "target_region_source": TARGET_REGION_SOURCE,
                    "groundingdino_used": False,
                    "error": repr(e),
                    "traceback": traceback.format_exc(),
                }, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )

            results.append({
                "image_id": image_id,
                "status": "failed",
                "error": repr(e),
                "error_json": str(err_json),
            })

            print(f"[{row_idx}/{len(rows)}] {image_id} status=failed error={repr(e)}")
            continue

    elapsed = time.time() - start

    report = {
        "stage": "01_make_target_regions_grounded_sam2_all_v1",
        "stage_mode": TARGET_REGION_SOURCE,
        "base_script": str(BASE_SCRIPT),
        "manifest": str(MANIFEST),
        "single_object_assumption": True,
        "groundingdino_used": False,
        "sam2_used": ENABLE_SAM2,
        "sam2_prompt_mode": SAM2_PROMPT_MODE,
        "fallback_white_mask": FALLBACK_WHITE_MASK,
        "counts": {
            "rows": len(rows),
            "ok": ok,
            "failed": failed,
            "sam2_fallback_white_mask": fallback_count,
        },
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
        "note": (
            "GroundingDINO is removed. Each input image is assumed to contain exactly one object, "
            "so the full image is forwarded as region_0. SAM2 is kept only as mask/mark evidence."
        ),
    }

    REPORT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # 兼容你之前习惯看的 report 文件名，也额外写一份旧名。
    legacy_report = LOG_DIR / "01_grounded_sam2_all_regions_report_v1.json"
    legacy_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print()
    print("done")
    print(f"ok={ok} failed={failed} sam2_fallback_white_mask={fallback_count}")
    print(f"report={REPORT}")
    print(f"legacy_report={legacy_report}")


if __name__ == "__main__":
    main()
