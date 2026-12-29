from pathlib import Path
import argparse
import json
import os
import time
import traceback

import numpy as np

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
LOG_DIR = BASE / "logs"
REPORT = LOG_DIR / "01b_geometry_report_v1.json"

MODEL_FILE_KEYS = [
    "glb_path", "model_path", "model_file_path", "model_file",
    "urdf_path", "usd_path", "usda_path", "usdc_path",
    "asset_path", "obj_path", "ply_path", "fbx_path",
]
MODEL_SUFFIXES = {".glb", ".gltf", ".usd", ".usda", ".usdc", ".urdf", ".obj", ".ply", ".fbx", ".stl"}

AUTO_SCALE_THRESHOLD = float(os.environ.get("GEOMETRY_AUTO_SCALE_THRESHOLD", "10.0"))
MANUAL_SCALE_FACTOR = os.environ.get("GEOMETRY_MANUAL_SCALE")

def detect_and_apply_scale(length_x, length_y, length_z):
    if MANUAL_SCALE_FACTOR is not None:
        try:
            s = float(MANUAL_SCALE_FACTOR)
            return s, "manual_env"
        except ValueError:
            pass

    if max(length_x, length_y, length_z) > AUTO_SCALE_THRESHOLD:
        return 0.01, "auto_detected_cm_to_m"

    return 1.0, "identity_meters_assumed"


def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def load_optional_source_manifest(path):
    rows = read_jsonl(Path(path)) if path else []
    by_image_id = {}
    for r in rows:
        if r.get("image_id"):
            by_image_id[str(r["image_id"])] = r
    return by_image_id


def choose_source_row(row, by_image_id):
    image_id = row.get("image_id")
    if image_id and image_id in by_image_id:
        return by_image_id[image_id]
    return {}


def resolve_model_path(source_row):
    for key in MODEL_FILE_KEYS:
        p = source_row.get(key)
        if p:
            path = Path(str(p))
            if path.exists():
                return path
    external_model_id = source_row.get("external_model_id") or source_row.get("model_id") or source_row.get("asset_id")
    if external_model_id:
        p = Path(str(external_model_id))
        if p.exists():
            return p
    return None


def compute_geometry(model_path: Path):
    try:
        import trimesh
    except ImportError:
        raise RuntimeError("trimesh is required. Install with: pip install trimesh")

    scene_or_mesh = trimesh.load(str(model_path), force="mesh")

    if isinstance(scene_or_mesh, trimesh.Scene):
        meshes = []
        for g in scene_or_mesh.geometry.values():
            if hasattr(g, "vertices") and hasattr(g, "faces"):
                meshes.append(g)
        if not meshes:
            raise ValueError("Scene contains no mesh geometry")
        mesh = trimesh.util.concatenate(meshes)
    elif hasattr(scene_or_mesh, "vertices") and hasattr(scene_or_mesh, "faces"):
        mesh = scene_or_mesh
    else:
        raise ValueError(f"Unsupported Trimesh object type: {type(scene_or_mesh)}")

    bounds_min_raw = mesh.bounds[0].tolist()
    bounds_max_raw = mesh.bounds[1].tolist()
    extent_raw = mesh.extents.tolist() if hasattr(mesh, "extents") else [
        bounds_max_raw[0] - bounds_min_raw[0],
        bounds_max_raw[1] - bounds_min_raw[1],
        bounds_max_raw[2] - bounds_min_raw[2],
    ]

    raw_x = float(extent_raw[0])
    raw_y = float(extent_raw[1])
    raw_z = float(extent_raw[2])
    raw_vol = raw_x * raw_y * raw_z

    scale, scale_reason = detect_and_apply_scale(raw_x, raw_y, raw_z)

    length_x = round(raw_x * scale, 8)
    length_y = round(raw_y * scale, 8)
    length_z = round(raw_z * scale, 8)
    volume = round(raw_vol * (scale ** 3), 8)

    return {
        "status": "ok",
        "length_x": length_x,
        "length_y": length_y,
        "length_z": length_z,
        "volume": volume,
        "length_x_raw": round(raw_x, 8),
        "length_y_raw": round(raw_y, 8),
        "length_z_raw": round(raw_z, 8),
        "volume_raw": round(raw_vol, 8),
        "scale_factor": scale,
        "scale_reason": scale_reason,
        "unit": "meters",
        "bounds_min": [round(float(v) * scale, 8) for v in bounds_min_raw],
        "bounds_max": [round(float(v) * scale, 8) for v in bounds_max_raw],
        "num_vertices": int(len(mesh.vertices)) if hasattr(mesh, "vertices") else 0,
        "num_faces": int(len(mesh.faces)) if hasattr(mesh, "faces") else 0,
        "model_path": str(model_path),
    }


def main():
    parser = argparse.ArgumentParser(description="01b: Compute 3D model geometry via Trimesh")
    parser.add_argument("--source-manifest-jsonl", required=True, help="Source manifest JSONL with model file paths")
    args = parser.parse_args()

    start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(BATCH_MANIFEST)
    by_image_id = load_optional_source_manifest(args.source_manifest_jsonl)

    print("========== 01b Trimesh Geometry Computation V1 ==========")
    print(f"batch_manifest={BATCH_MANIFEST}")
    print(f"source_manifest_jsonl={args.source_manifest_jsonl}")
    print(f"source_rows={len(by_image_id)}")
    print(f"batch_rows={len(rows)}")
    print()

    ok = 0
    failed = 0
    missing = 0
    total = 0
    results = []

    for row in rows:
        image_id = row["image_id"]
        output_dir = Path(row["output_dir"])
        geometry_dir = output_dir / "geometry"
        geometry_dir.mkdir(parents=True, exist_ok=True)
        out_path = geometry_dir / "geometry_v1.json"
        total += 1

        source_row = choose_source_row(row, by_image_id)
        model_path = resolve_model_path(source_row)

        if model_path is None:
            missing += 1
            data = {
                "image_id": image_id,
                "status": "model_file_not_found",
                "model_path": None,
                "geometry": None,
                "searched_keys": MODEL_FILE_KEYS,
                "source_row_keys": list(source_row.keys()) if source_row else [],
                "note": "No valid 3D model file found among the configured keys.",
            }
            out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            results.append(data)
            print(f"[{total}/{len(rows)}] {image_id} status=model_file_not_found")
            continue

        try:
            geometry = compute_geometry(model_path)
            data = {
                "image_id": image_id,
                "status": "ok",
                "model_path": str(model_path),
                "geometry": geometry,
            }
            ok += 1
            print(
                f"[{total}/{len(rows)}] {image_id} status=ok "
                f"x={geometry['length_x']:.4f} y={geometry['length_y']:.4f} "
                f"z={geometry['length_z']:.4f} vol={geometry['volume']:.6f} "
                f"scale={geometry.get('scale_factor', 1.0)} reason={geometry.get('scale_reason', '?')}"
            )
        except Exception as e:
            failed += 1
            data = {
                "image_id": image_id,
                "status": "failed",
                "model_path": str(model_path),
                "geometry": None,
                "error": repr(e),
                "traceback": traceback.format_exc(),
            }
            print(f"[{total}/{len(rows)}] {image_id} status=failed error={repr(e)}")

        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(data)

    elapsed = time.time() - start
    report = {
        "stage": "01b_compute_geometry_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "source_manifest_jsonl": args.source_manifest_jsonl,
        "counts": {
            "total": total,
            "ok": ok,
            "failed": failed,
            "model_file_not_found": missing,
        },
        "elapsed_seconds": round(elapsed, 2),
        "results": [{"image_id": r["image_id"], "status": r["status"]} for r in results],
        "note": f"Trimesh-based bounding box geometry computation. Output unit is meters. Scale is auto-detected (any dim > {AUTO_SCALE_THRESHOLD} raw -> *0.01 cm->m) or set via GEOMETRY_MANUAL_SCALE env var.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("done")
    print(f"ok={ok} failed={failed} model_file_not_found={missing}")
    print(f"report={REPORT}")


if __name__ == "__main__":
    main()
