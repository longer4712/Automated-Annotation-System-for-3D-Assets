from pathlib import Path
import json
import hashlib
from datetime import datetime
from PIL import Image

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
INPUT_DIR = BASE / "input_images"
OUTPUT_DIR = BASE / "outputs"
MANIFEST = BASE / "batch_manifest_v1.jsonl"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def safe_id(path: Path) -> str:
    raw = str(path.resolve()).encode("utf-8")
    h = hashlib.sha1(raw).hexdigest()[:10]
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in path.stem)
    return f"{stem}_{h}"

def main():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted([p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    rows = []

    for p in images:
        image_id = safe_id(p)
        out_dir = OUTPUT_DIR / image_id
        target_dir = out_dir / "target_region"
        vlm_dir = out_dir / "vlm_outputs"
        review_dir = out_dir / "review_gate"
        embedding_dir = out_dir / "embedding"
        dedup_dir = out_dir / "dedup_decision"

        for d in [out_dir, target_dir, vlm_dir, review_dir, embedding_dir, dedup_dir]:
            d.mkdir(parents=True, exist_ok=True)

        with Image.open(p) as im:
            w, h = im.size

        rows.append({
            "image_id": image_id,
            "image_path": str(p.resolve()),
            "image_width": w,
            "image_height": h,
            "output_dir": str(out_dir),
            "target_region_dir": str(target_dir),
            "vlm_output_dir": str(vlm_dir),
            "review_gate_dir": str(review_dir),
            "embedding_dir": str(embedding_dir),
            "dedup_decision_dir": str(dedup_dir),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": "prepared"
        })

    with MANIFEST.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"prepared_images={len(rows)}")
    print(f"manifest={MANIFEST}")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
