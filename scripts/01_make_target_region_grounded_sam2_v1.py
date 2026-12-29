from pathlib import Path
import os
import sys
import json
import time
import traceback

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import box_convert

# =========================
# 1. Path config
# =========================
BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
MANIFEST = BASE / "batch_manifest_v1.jsonl"
LOG_DIR = BASE / "logs"
REPORT = LOG_DIR / "01_grounded_sam2_target_region_report_v1.txt"

GS_ROOT = Path("/home/frontop/Grounded-SAM-2")
GDINO_CONFIG = GS_ROOT / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC_local_bert.py"
GDINO_CHECKPOINT = GS_ROOT / "gdino_checkpoints/groundingdino_swint_ogc.pth"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
SAM2_CHECKPOINT = GS_ROOT / "checkpoints/sam2.1_hiera_base_plus.pt"

# Keep same default prompt as existing module2 script.
TEXT_PROMPT = "tray . white block . cylinder object . robot gripper ."
BOX_THRESHOLD = 0.25
TEXT_THRESHOLD = 0.20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Make local repo imports robust.
sys.path.insert(0, str(GS_ROOT))
sys.path.insert(0, str(GS_ROOT / "grounding_dino"))
os.chdir(str(GS_ROOT))

from grounding_dino.groundingdino.util.inference import load_model, load_image, predict
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# =========================
# 2. Helpers
# =========================
def ensure_exists(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"missing path: {path}")


def read_manifest(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def clip_box_xyxy(box, w, h):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return [x1, y1, x2, y2]


def expand_box_xyxy(box, w, h, ratio=0.20):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * ratio
    pad_y = bh * ratio
    return clip_box_xyxy([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], w, h)


def save_mask_png(mask: np.ndarray, out_path: Path):
    mask_u8 = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_u8, mode="L").save(out_path)


def save_context_crop(image_rgb: Image.Image, box_xyxy, out_path: Path):
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    crop = image_rgb.crop((x1, y1, x2, y2))
    crop.save(out_path)


def save_masked_crop(image_rgb: Image.Image, mask: np.ndarray, box_xyxy, out_path: Path):
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    img_np = np.array(image_rgb).astype(np.uint8)
    mask_bool = mask.astype(bool)

    target_np = np.zeros_like(img_np)
    target_np[mask_bool] = img_np[mask_bool]

    crop = Image.fromarray(target_np).crop((x1, y1, x2, y2))
    crop.save(out_path)


def save_visualization(image_rgb: Image.Image, detections, selected_idx, masks, out_path: Path):
    img = image_rgb.copy()
    overlay = np.array(img).astype(np.float32)

    colors = [
        (255, 0, 0),
        (0, 180, 0),
        (0, 120, 255),
        (255, 140, 0),
        (180, 0, 180),
        (0, 180, 180),
    ]

    if masks is not None:
        for i, m in enumerate(masks):
            color = np.array(colors[i % len(colors)], dtype=np.float32)
            m_bool = m.astype(bool)
            overlay[m_bool] = overlay[m_bool] * 0.65 + color * 0.35

    img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    font = get_font(18)

    for i, det in enumerate(detections):
        color = colors[i % len(colors)]
        x1, y1, x2, y2 = det["box_xyxy"]
        width = 5 if i == selected_idx else 3
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

        prefix = "SELECTED " if i == selected_idx else ""
        label = f'{prefix}{det["phrase"]} | {det["score"]:.3f}'
        tb = draw.textbbox((0, 0), label, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        label_y = max(0, y1 - th - 8)
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=color)
        draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255), font=font)

    img.save(out_path, quality=95)


def detect_and_make_region(row, grounding_model, predictor):
    image_path = Path(row["image_path"])
    target_dir = Path(row["target_region_dir"])
    target_dir.mkdir(parents=True, exist_ok=True)

    image_source, image = load_image(str(image_path))
    h, w, _ = image_source.shape
    image_rgb = Image.fromarray(image_source).convert("RGB")

    boxes, logits, phrases = predict(
        model=grounding_model,
        image=image,
        caption=TEXT_PROMPT,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD,
        device=DEVICE,
    )

    raw_dets = []
    masks = None
    sam_scores = []

    if len(boxes) > 0:
        boxes_xyxy = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")
        scale = torch.tensor([w, h, w, h], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
        boxes_xyxy = boxes_xyxy * scale
        boxes_np = boxes_xyxy.detach().cpu().numpy().astype(np.float32)

        predictor.set_image(image_source)
        masks, sam_scores, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=boxes_np,
            multimask_output=False,
        )

        if masks.ndim == 4:
            masks = masks[:, 0, :, :]

        for i in range(len(boxes_np)):
            score = float(logits[i].item()) if hasattr(logits[i], "item") else float(logits[i])
            raw_dets.append({
                "det_index": i,
                "phrase": str(phrases[i]),
                "score": score,
                "sam_score": float(sam_scores[i]) if len(sam_scores) > i else None,
                "box_xyxy": [round(float(v), 2) for v in clip_box_xyxy(boxes_np[i], w, h)],
            })

    raw_json = target_dir / "grounded_sam2_raw_detections.json"
    raw_json.write_text(json.dumps({
        "image_id": row["image_id"],
        "image_path": str(image_path),
        "text_prompt": TEXT_PROMPT,
        "box_threshold": BOX_THRESHOLD,
        "text_threshold": TEXT_THRESHOLD,
        "device": DEVICE,
        "image_size": {"width": w, "height": h},
        "num_detections": len(raw_dets),
        "detections": raw_dets,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if len(raw_dets) == 0:
        manifest = {
            "image_id": row["image_id"],
            "image_path": str(image_path),
            "status": "no_detections",
            "target_region_source": "groundingdino_sam2",
            "text_prompt": TEXT_PROMPT,
            "num_regions": 0,
            "regions": [],
            "raw_detections_json": str(raw_json),
        }
        out_manifest = target_dir / "target_region_manifest.json"
        out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest

    # Select top score detection for V1 single-target chain.
    selected_idx = int(np.argmax([d["score"] for d in raw_dets]))
    selected = raw_dets[selected_idx]
    selected_box = selected["box_xyxy"]
    context_box = expand_box_xyxy(selected_box, w, h, ratio=0.20)
    selected_mask = masks[selected_idx].astype(bool)

    mask_area_pixels = int(selected_mask.sum())
    bbox_w = float(selected_box[2] - selected_box[0])
    bbox_h = float(selected_box[3] - selected_box[1])
    bbox_area = float(bbox_w * bbox_h)
    mask_area_ratio_in_image = float(mask_area_pixels / max(1, w * h))
    mask_area_ratio_in_bbox = float(mask_area_pixels / max(1.0, bbox_area))
    bbox_aspect_ratio = float(bbox_w / max(1.0, bbox_h))

    mask_path = target_dir / "mask_0.png"
    context_crop_path = target_dir / "context_crop_0.png"
    masked_crop_path = target_dir / "masked_crop_0.png"
    vis_path = target_dir / "grounded_sam2_vis_0.jpg"

    save_mask_png(selected_mask, mask_path)
    save_context_crop(image_rgb, context_box, context_crop_path)
    save_masked_crop(image_rgb, selected_mask, selected_box, masked_crop_path)
    save_visualization(image_rgb, raw_dets, selected_idx, masks, vis_path)

    manifest = {
        "image_id": row["image_id"],
        "image_path": str(image_path),
        "status": "ok",
        "target_region_source": "groundingdino_sam2",
        "text_prompt": TEXT_PROMPT,
        "box_threshold": BOX_THRESHOLD,
        "text_threshold": TEXT_THRESHOLD,
        "device": DEVICE,
        "image_size": {"width": w, "height": h},
        "num_raw_detections": len(raw_dets),
        "selected_det_index": selected_idx,
        "num_regions": 1,
        "regions": [
            {
                "region_id": "region_0",
                "phrase": selected["phrase"],
                "score": round(float(selected["score"]), 6),
                "sam_score": selected["sam_score"],
                "bbox_xyxy": [round(float(v), 2) for v in selected_box],
                "context_bbox_xyxy": [round(float(v), 2) for v in context_box],
                "bbox_width": round(bbox_w, 2),
                "bbox_height": round(bbox_h, 2),
                "bbox_aspect_ratio": round(bbox_aspect_ratio, 6),
                "mask_area_pixels": mask_area_pixels,
                "mask_area_ratio_in_image": round(mask_area_ratio_in_image, 8),
                "mask_area_ratio_in_bbox": round(mask_area_ratio_in_bbox, 8),
                "mask_path": str(mask_path),
                "context_crop_path": str(context_crop_path),
                "masked_crop_path": str(masked_crop_path),
                "visualization_path": str(vis_path),
            }
        ],
        "raw_detections_json": str(raw_json),
    }

    out_manifest = target_dir / "target_region_manifest.json"
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    ensure_exists(MANIFEST)
    ensure_exists(GS_ROOT)
    ensure_exists(GDINO_CONFIG)
    ensure_exists(GDINO_CHECKPOINT)
    ensure_exists(SAM2_CHECKPOINT)

    rows = read_manifest(MANIFEST)

    print("========== 01 Grounded-SAM2 target region V1 ==========")
    print(f"rows={len(rows)}")
    print(f"device={DEVICE}")
    print(f"text_prompt={TEXT_PROMPT}")
    print(f"gdino_config={GDINO_CONFIG}")
    print(f"gdino_checkpoint={GDINO_CHECKPOINT}")
    print(f"sam2_config={SAM2_CONFIG}")
    print(f"sam2_checkpoint={SAM2_CHECKPOINT}")
    print()

    print("[1/3] loading GroundingDINO ...")
    grounding_model = load_model(
        model_config_path=str(GDINO_CONFIG),
        model_checkpoint_path=str(GDINO_CHECKPOINT),
        device=DEVICE,
    )

    print("[2/3] loading SAM2 ...")
    sam2_model = build_sam2(
        config_file=SAM2_CONFIG,
        ckpt_path=str(SAM2_CHECKPOINT),
        device=DEVICE,
    )
    predictor = SAM2ImagePredictor(sam2_model)

    ok = 0
    no_det = 0
    failed = 0
    results = []

    print("[3/3] processing images ...")
    for idx, row in enumerate(rows, start=1):
        try:
            manifest = detect_and_make_region(row, grounding_model, predictor)
            status = manifest.get("status")
            if status == "ok":
                ok += 1
            elif status == "no_detections":
                no_det += 1
            else:
                failed += 1

            results.append({
                "image_id": row["image_id"],
                "status": status,
                "target_region_manifest": str(Path(row["target_region_dir"]) / "target_region_manifest.json"),
            })
            print(f"[{idx}/{len(rows)}] {row['image_id']} status={status}")

        except Exception as e:
            failed += 1
            err = {
                "image_id": row.get("image_id"),
                "status": "failed",
                "error": repr(e),
                "traceback": traceback.format_exc(),
            }
            results.append(err)
            print(f"[{idx}/{len(rows)}] {row.get('image_id')} status=failed error={repr(e)}")

    elapsed = time.time() - start
    report = {
        "stage": "01_make_target_region_grounded_sam2_v1",
        "manifest": str(MANIFEST),
        "text_prompt": TEXT_PROMPT,
        "box_threshold": BOX_THRESHOLD,
        "text_threshold": TEXT_THRESHOLD,
        "device": DEVICE,
        "counts": {
            "rows": len(rows),
            "ok": ok,
            "no_detections": no_det,
            "failed": failed,
        },
        "elapsed_seconds": round(elapsed, 2),
        "results": results,
    }

    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print("done")
    print(f"ok={ok} no_detections={no_det} failed={failed}")
    print(f"report={REPORT}")


if __name__ == "__main__":
    main()
