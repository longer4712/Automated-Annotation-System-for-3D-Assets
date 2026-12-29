from pathlib import Path
import sys
import json
import time

import numpy as np
import torch

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
REPORT = BASE / "logs" / "04_embedding_text_regions_report_v1.json"

EMB_CODE = Path("/home/frontop/Qwen3-VL-Embedding")
EMB_MODEL = Path("/home/frontop/models/Qwen3-VL-Embedding-8B")

sys.path.insert(0, str(EMB_CODE / "src"))

from models.qwen3_vl_embedding import Qwen3VLEmbedder

INSTRUCTION = "Represent the robotics object semantic description for retrieval."
BATCH_SIZE = 8

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def vector_norm(x):
    return float(np.linalg.norm(x))

def main():
    start = time.time()
    rows = read_jsonl(BATCH_MANIFEST)

    print("========== 04 Qwen3-VL-Embedding text regions V1 ==========")
    print(f"embedding_model={EMB_MODEL}")
    print(f"embedding_code={EMB_CODE}")
    print(f"rows={len(rows)}")
    print(f"batch_size={BATCH_SIZE}")
    print()

    print("[1/2] loading Qwen3-VL-Embedding ...")
    embedder = Qwen3VLEmbedder(
        model_name_or_path=str(EMB_MODEL),
        default_instruction=INSTRUCTION,
    )

    total_candidates = 0
    embedded = 0
    skipped = 0
    failed = 0
    image_summaries = []

    print("[2/2] embedding review candidates ...")
    for row in rows:
        image_id = row["image_id"]
        review_dir = Path(row["review_gate_dir"])
        embedding_dir = Path(row["embedding_dir"])
        embedding_dir.mkdir(parents=True, exist_ok=True)

        review_summary_path = review_dir / "review_gate_regions_summary_v1.json"
        review_summary = json.loads(review_summary_path.read_text(encoding="utf-8"))

        candidates = []
        for item in review_summary.get("region_reviews", []):
            if not item.get("is_embedding_candidate"):
                skipped += 1
                continue

            review_json = Path(item["review_json"])
            review = json.loads(review_json.read_text(encoding="utf-8"))
            aux_text = review.get("embedding_aux_text")

            if not aux_text:
                skipped += 1
                continue

            candidates.append({
                "region_id": item["region_id"],
                "review_json": str(review_json),
                "primary_label": review.get("primary_label"),
                "vlm_confidence": review.get("vlm_confidence"),
                "review_status": review.get("review_status"),
                "review_reasons": review.get("review_reasons", []),
                "embedding_aux_text": aux_text,
                "do_not_write_to_milvus_yet": True,
            })

        total_candidates += len(candidates)

        region_outputs = []

        for start_idx in range(0, len(candidates), BATCH_SIZE):
            batch = candidates[start_idx:start_idx + BATCH_SIZE]

            inputs = [
                {
                    "text": c["embedding_aux_text"],
                    "instruction": INSTRUCTION,
                }
                for c in batch
            ]

            try:
                with torch.inference_mode():
                    embeddings = embedder.process(inputs, normalize=True)

                if hasattr(embeddings, "detach"):
                    vectors = embeddings.detach().cpu().float().numpy()
                else:
                    vectors = np.asarray(embeddings, dtype=np.float32)

                for c, vec in zip(batch, vectors):
                    region_id = c["region_id"]
                    vector_path = embedding_dir / f"{region_id}_text_only_vector_v1.npy"
                    meta_path = embedding_dir / f"{region_id}_text_only_vector_v1_meta.json"

                    np.save(vector_path, vec.astype(np.float32))

                    meta = {
                        "image_id": image_id,
                        "region_id": region_id,
                        "source_review_gate": c["review_json"],
                        "model_path": str(EMB_MODEL),
                        "embedding_code": str(EMB_CODE),
                        "embedding_type": "text_only_aux_semantic_region_v1",
                        "instruction": INSTRUCTION,
                        "vector_path": str(vector_path),
                        "vector_dim": int(vec.shape[-1]),
                        "vector_norm": vector_norm(vec),
                        "normalized": True,
                        "review_status": c["review_status"],
                        "review_reasons": c["review_reasons"],
                        "primary_label": c["primary_label"],
                        "vlm_confidence": c["vlm_confidence"],
                        "do_not_write_to_milvus_yet": True,
                        "embedding_aux_text": c["embedding_aux_text"],
                        "first_10": [float(x) for x in vec[:10]],
                        "last_10": [float(x) for x in vec[-10:]],
                    }

                    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

                    region_outputs.append({
                        "region_id": region_id,
                        "primary_label": c["primary_label"],
                        "review_status": c["review_status"],
                        "vector_path": str(vector_path),
                        "meta_path": str(meta_path),
                        "vector_dim": int(vec.shape[-1]),
                        "vector_norm": vector_norm(vec),
                    })

                    embedded += 1
                    print(f"{image_id} {region_id} embedded label={c['primary_label']} dim={vec.shape[-1]} norm={vector_norm(vec):.6f}")

            except Exception as e:
                failed += len(batch)
                for c in batch:
                    err_path = embedding_dir / f"{c['region_id']}_text_only_vector_v1_error.json"
                    err_path.write_text(json.dumps({
                        "image_id": image_id,
                        "region_id": c["region_id"],
                        "status": "failed",
                        "error": repr(e),
                        "source_review_gate": c["review_json"],
                    }, ensure_ascii=False, indent=2), encoding="utf-8")

        image_summary = {
            "image_id": image_id,
            "source_review_summary": str(review_summary_path),
            "num_embedding_candidates": len(candidates),
            "num_embedded": len(region_outputs),
            "region_embeddings": region_outputs,
            "do_not_write_to_milvus_yet": True,
        }

        summary_path = embedding_dir / "embedding_text_regions_summary_v1.json"
        summary_path.write_text(json.dumps(image_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        image_summaries.append(image_summary)

    elapsed = time.time() - start
    report = {
        "stage": "04_embedding_text_regions_batch_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "embedding_model": str(EMB_MODEL),
        "embedding_code": str(EMB_CODE),
        "instruction": INSTRUCTION,
        "counts": {
            "total_candidates": total_candidates,
            "embedded": embedded,
            "skipped": skipped,
            "failed": failed,
        },
        "elapsed_seconds": round(elapsed, 2),
        "image_summaries": image_summaries,
        "do_not_write_to_milvus_yet": True,
    }

    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("done")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print(f"report={REPORT}")

if __name__ == "__main__":
    main()
