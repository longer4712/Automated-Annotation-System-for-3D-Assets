from pathlib import Path
import json
import os

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
MODEL_DIR = BASE / "input_models"
OUTPUT_SOURCE = BASE / "source_manifest_v1.jsonl"

MODEL_SUFFIXES = {".glb", ".gltf", ".usd", ".usda", ".usdc", ".urdf", ".obj", ".ply", ".fbx", ".stl"}

def sanitize(stem: str) -> str:
    """与 00_prepare_batch_manifest_v1.py 的 safe_id 保持一致。"""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)

def load_manifest(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def build_name_map():
    """sanitized_stem -> 真实目录名（优先精确匹配）"""
    m = {}
    for d in MODEL_DIR.iterdir():
        if d.is_dir() or (d.is_symlink() and d.is_dir()):
            s = sanitize(d.name)
            # 多个原名 sanitize 成同一个时保留第一个，后面用真实名兜底
            m.setdefault(s, d.name)
            m[d.name] = d.name   # 原名也能直接命中
    return m

def find_model(stem, name_map):
    # 先用原名/映射名解析
    real = name_map.get(stem, stem)
    # 优先找 ply（usd 已由 usd2ply_batch.py 预转，trimesh 可直接读）
    p = MODEL_DIR / f"{real}.ply"
    if p.is_file() and p.stat().st_size > 100:
        return p
    for s in MODEL_SUFFIXES:
        p = MODEL_DIR / f"{real}{s}"
        if p.is_file():
            return p
    folder = MODEL_DIR / real
    if folder.is_dir():
        p = folder / f"{real}.ply"
        if p.is_file() and p.stat().st_size > 100:
            return p
        for s in MODEL_SUFFIXES:
            p = folder / "simready_usd" / f"sm_{real}_01{s}"
            if p.is_file():
                return p
        for p in folder.rglob("*"):
            if p.is_file() and p.stem == real and p.suffix.lower() in MODEL_SUFFIXES:
                return p
        cands = [p for p in folder.rglob("*.usd") if p.is_file()]
        if cands:
            cands.sort(key=lambda p: (0 if p.stem == real else 1, len(str(p))))
            return cands[0]
    return None

def main():
    batch = load_manifest(BATCH_MANIFEST)
    name_map = build_name_map()
    entries = []
    missing = []
    for row in batch:
        image_id = row["image_id"]
        parts = image_id.rsplit("_", 1)
        stem = parts[0] if len(parts) == 2 and len(parts[1]) == 10 else image_id
        model_path = find_model(stem, name_map)
        if model_path is None:
            missing.append(stem)
        entries.append({
            "image_id": image_id,
            "glb_path": str(model_path.resolve()) if model_path else None
        })

    with OUTPUT_SOURCE.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Generated {len(entries)} entries -> {OUTPUT_SOURCE}")
    print(f"  命中模型 {len(entries)-len(missing)}，缺 {len(missing)}")
    if missing:
        print(f"  缺的样例: {missing[:5]}")

if __name__ == "__main__":
    main()
