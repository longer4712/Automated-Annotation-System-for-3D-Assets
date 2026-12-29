from pathlib import Path
import argparse
import json
import shlex
import subprocess
from collections import Counter

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
ROOT = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
ASSET_DEDUP_SCRIPT = ROOT / "scripts" / "asset_dedup_decision_v1.py"
REPORT = BASE / "logs" / "05_dedup_decision_regions_report_v1.json"

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def region_sort_key(path_or_region_id):
    s = str(path_or_region_id)
    try:
        if "region_" in s:
            tail = s.split("region_", 1)[1]
            num = tail.split("_", 1)[0]
            return int(num)
    except Exception:
        pass
    return 10**9

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="tag_category_qwen3vl_8b_object_vector_v2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default="19530")
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--python-cmd", default="conda run -n milvus_env python")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    rows = read_jsonl(BATCH_MANIFEST)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    ok = 0
    failed = 0
    all_decisions = Counter()
    image_summaries = []

    print("========== 05 Dedup Decision regions batch V1 ==========")
    print(f"asset_dedup_script={ASSET_DEDUP_SCRIPT}")
    print(f"rows={len(rows)}")
    print(f"collection={args.collection}")
    print(f"python_cmd={args.python_cmd}")
    print()

    for row in rows:
        image_id = row["image_id"]
        review_dir = Path(row["review_gate_dir"])
        embedding_dir = Path(row["embedding_dir"])
        dedup_dir = Path(row.get("dedup_decision_dir") or (BASE / "outputs" / image_id / "dedup_decision"))
        dedup_dir.mkdir(parents=True, exist_ok=True)

        log_dir = BASE / "logs" / "dedup_region_logs_v1" / image_id
        log_dir.mkdir(parents=True, exist_ok=True)

        embedding_summary_path = embedding_dir / "embedding_text_regions_summary_v1.json"
        embedding_summary = load_json(embedding_summary_path)

        items = []
        region_embeddings = sorted(
            embedding_summary.get("region_embeddings", []),
            key=lambda x: region_sort_key(x.get("region_id", ""))
        )

        for emb in region_embeddings:
            total += 1
            region_id = emb["region_id"]

            review_json = review_dir / f"{region_id}_review_gate_v1.json"
            vector_npy = Path(emb["vector_path"])
            out_json = dedup_dir / f"{region_id}_dedup_decision_v1.json"
            log_path = log_dir / f"{region_id}_dedup_decision_v1.log"

            cmd = (
                shlex.split(args.python_cmd)
                + [
                    str(ASSET_DEDUP_SCRIPT),
                    "--review-json", str(review_json),
                    "--vector-npy", str(vector_npy),
                    "--collection", args.collection,
                    "--host", args.host,
                    "--port", args.port,
                    "--topk", str(args.topk),
                    "--out-json", str(out_json),
                ]
            )

            print(f"[{image_id} {region_id}] running...")
            print("CMD =", " ".join(shlex.quote(x) for x in cmd))
            proc = subprocess.run(
                cmd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            log_path.write_text(proc.stdout or "", encoding="utf-8")

            if proc.returncode != 0:
                failed += 1
                err_json = dedup_dir / f"{region_id}_dedup_decision_v1_error.json"
                err_json.write_text(json.dumps({
                    "image_id": image_id,
                    "region_id": region_id,
                    "status": "failed",
                    "returncode": proc.returncode,
                    "log_path": str(log_path),
                    "review_json": str(review_json),
                    "vector_npy": str(vector_npy),
                    "do_not_write_to_milvus_yet": True,
                }, ensure_ascii=False, indent=2), encoding="utf-8")

                print(f"[{image_id} {region_id}] FAILED, log={log_path}")
                if args.fail_fast:
                    raise RuntimeError(f"dedup failed at {image_id} {region_id}")
                continue

            data = load_json(out_json)
            decision = data.get("decision", {})
            hits = data.get("milvus_hits", [])
            top1 = hits[0] if hits else {}

            asset_decision = decision.get("asset_decision")
            all_decisions[asset_decision] += 1

            item = {
                "region_id": region_id,
                "primary_label": emb.get("primary_label"),
                "review_status": emb.get("review_status"),
                "asset_decision": asset_decision,
                "decision_reasons": decision.get("decision_reasons"),
                "top1_score": round(float(top1.get("score") or 0.0), 6),
                "top1_name_cn": top1.get("name_cn"),
                "top1_name_en": top1.get("name_en"),
                "top1_tag_id": top1.get("tag_id"),
                "dedup_json": str(out_json),
                "log_path": str(log_path),
            }
            items.append(item)
            ok += 1

            print(
                f"[{image_id} {region_id}] ok "
                f"decision={asset_decision} "
                f"top1={item['top1_name_cn']} / {item['top1_name_en']} "
                f"score={item['top1_score']}"
            )

        image_counts = Counter(x["asset_decision"] for x in items)

        image_summary = {
            "image_id": image_id,
            "source_embedding_summary": str(embedding_summary_path),
            "num_regions": len(items),
            "decision_counts": dict(image_counts),
            "items": items,
            "do_not_write_to_milvus_yet": True,
            "note": "This is staging-only dedup search output. No formal Milvus/internal database write is performed."
        }

        summary_path = dedup_dir / "dedup_decision_regions_summary_v1.json"
        summary_path.write_text(json.dumps(image_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        image_summaries.append(image_summary)

    report = {
        "stage": "05_dedup_decision_regions_batch_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "asset_dedup_script_reused": str(ASSET_DEDUP_SCRIPT),
        "collection": args.collection,
        "counts": {
            "total": total,
            "ok": ok,
            "failed": failed,
        },
        "decision_counts": dict(all_decisions),
        "image_summaries": image_summaries,
        "do_not_write_to_milvus_yet": True,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("done")
    print(json.dumps({
        "counts": report["counts"],
        "decision_counts": report["decision_counts"],
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
