from pathlib import Path
import json
from collections import Counter, defaultdict

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
REPORT = BASE / "logs" / "06_final_region_asset_summary_report_v1.json"

def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def safe_load_json(path):
    try:
        if path:
            return load_json(Path(path))
    except Exception:
        return None
    return None

def norm_label(x):
    return str(x or "").strip().lower()

def decide_group_action(rows):
    decisions = Counter(x.get("asset_decision") for x in rows)

    if decisions.get("auto_reuse_existing"):
        return "contains_auto_reuse_existing_check_before_write"
    if decisions.get("alias_mapping_candidate"):
        return "alias_mapping_candidate_requires_human_review"
    if decisions.get("needs_review_existing_candidate"):
        return "human_review_reuse_or_new_asset"
    if decisions.get("candidate_new_asset"):
        return "candidate_new_asset_group"
    return "unknown_or_failed"

def summarize_vlm_parsed(parsed):
    if not isinstance(parsed, dict):
        return {}
    return {
        "subject_type": parsed.get("subject_type"),
        "primary_object_name": parsed.get("primary_object_name"),
        "primary_label": parsed.get("primary_label"),
        "object_name_candidates": parsed.get("object_name_candidates", []),
        "candidate_object_names": parsed.get("candidate_object_names", []),
        "candidate_names_cn": parsed.get("candidate_names_cn", []),
        "candidate_names_en": parsed.get("candidate_names_en", []),
        "possible_scene_names": parsed.get("possible_scene_names", []),
        "object_taxonomy_hypothesis": parsed.get("object_taxonomy_hypothesis", {}),
        "object_taxonomy_database_hint": parsed.get("object_taxonomy_database_hint", {}),
        "database_attribute_tags": parsed.get("database_attribute_tags", []),
        "attribute_tag_id_set": parsed.get("attribute_tag_id_set", []),
        "discarded_freeform_attributes": parsed.get("discarded_freeform_attributes", []),
        "visual_description": parsed.get("visual_description"),
        "model_filename_evidence": parsed.get("model_filename_evidence"),
        "observed_attributes": parsed.get("observed_attributes", {}),
        "inferred_attributes": parsed.get("inferred_attributes", {}),
        "shape_attributes": parsed.get("shape_attributes", []),
        "color_attributes": parsed.get("color_attributes", []),
        "material_guess": parsed.get("material_guess", []),
        "robotic_affordance": parsed.get("robotic_affordance", []),
        "negative_labels": parsed.get("negative_labels", []),
        "confidence": parsed.get("confidence"),
        "quality_flags": parsed.get("quality_flags", []),
        "physical_properties": parsed.get("physical_properties"),
    }

def main():
    rows = read_jsonl(BATCH_MANIFEST)

    print("========== 06 Final Region Asset Summary V1 ==========")
    print(f"rows={len(rows)}")
    print()

    overall = []

    for row in rows:
        image_id = row["image_id"]
        out_dir = Path(row["output_dir"])

        target_manifest_path = Path(row["target_region_dir"]) / "target_region_manifest.json"
        vlm_summary_path = Path(row["vlm_output_dir"]) / "vlm_semantic_regions_summary_v1.json"
        review_summary_path = Path(row["review_gate_dir"]) / "review_gate_regions_summary_v1.json"
        embedding_summary_path = Path(row["embedding_dir"]) / "embedding_text_regions_summary_v1.json"
        dedup_summary_path = Path(row["dedup_decision_dir"]) / "dedup_decision_regions_summary_v1.json"

        target_manifest = load_json(target_manifest_path)
        vlm_summary = load_json(vlm_summary_path)
        review_summary = load_json(review_summary_path)
        embedding_summary = load_json(embedding_summary_path)
        dedup_summary = load_json(dedup_summary_path)

        target_by_region = {r["region_id"]: r for r in target_manifest.get("regions", [])}
        review_by_region = {r["region_id"]: r for r in review_summary.get("region_reviews", [])}
        dedup_by_region = {r["region_id"]: r for r in dedup_summary.get("items", [])}
        embedding_by_region = {r["region_id"]: r for r in embedding_summary.get("region_embeddings", [])}

        groups = defaultdict(list)
        flat_regions = []

        for item in vlm_summary.get("region_outputs", []):
            region_id = item["region_id"]
            label = norm_label(item.get("primary_label"))

            target = target_by_region.get(region_id, {})
            review = review_by_region.get(region_id, {})
            dedup = dedup_by_region.get(region_id, {})
            embedding = embedding_by_region.get(region_id, {})

            vlm_obj = safe_load_json(item.get("output_json")) or {}
            vlm_parsed = summarize_vlm_parsed(vlm_obj.get("parsed") or {})

            # Prefer richer Chinese object name for grouping if present.
            group_label = norm_label(vlm_parsed.get("primary_object_name") or item.get("primary_label"))
            if not group_label:
                group_label = label or "unknown"

            merged = {
                "region_id": region_id,

                # Enhanced visual understanding.
                "subject_type": vlm_parsed.get("subject_type") or item.get("subject_type"),
                "primary_object_name": vlm_parsed.get("primary_object_name") or item.get("primary_object_name"),
                "image_understanding": vlm_parsed,
                "vlm_parsed": vlm_parsed,

                # Legacy summary fields.
                "primary_label": item.get("primary_label"),
                "vlm_confidence": item.get("confidence"),
                "review_status": review.get("review_status"),
                "review_reasons": review.get("review_reasons"),
                "is_embedding_candidate": review.get("is_embedding_candidate"),
                "asset_decision": dedup.get("asset_decision"),
                "decision_reasons": dedup.get("decision_reasons"),
                "top1_score": dedup.get("top1_score"),
                "top1_name_cn": dedup.get("top1_name_cn"),
                "top1_name_en": dedup.get("top1_name_en"),
                "top1_tag_id": dedup.get("top1_tag_id"),
                "bbox_xyxy": target.get("bbox_xyxy"),
                "bbox_area": target.get("bbox_area"),
                "mask_area_pixels": target.get("mask_area_pixels"),
                "context_crop_path": target.get("context_crop_path"),
                "masked_crop_path": target.get("masked_crop_path"),

                # Paths for later 08/09 binding.
                "vlm_json": item.get("output_json"),
                "review_json": review.get("review_json"),
                "embedding_vector_path": embedding.get("vector_path"),
                "embedding_meta_path": embedding.get("meta_path"),
                "dedup_json": dedup.get("dedup_json"),
            }

            groups[group_label].append(merged)
            flat_regions.append(merged)

        asset_groups = []
        for label, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            review_counts = Counter(x.get("review_status") for x in items)
            decision_counts = Counter(x.get("asset_decision") for x in items)

            best_region = sorted(
                items,
                key=lambda x: (
                    float(x.get("vlm_confidence") or 0.0),
                    float(x.get("bbox_area") or 0.0),
                ),
                reverse=True
            )[0]

            asset_groups.append({
                "label": label,
                "region_count": len(items),
                "suggested_group_action": decide_group_action(items),
                "review_status_counts": dict(review_counts),
                "dedup_decision_counts": dict(decision_counts),
                "representative_region": {
                    "region_id": best_region.get("region_id"),
                    "subject_type": best_region.get("subject_type"),
                    "primary_object_name": best_region.get("primary_object_name"),
                    "primary_label": best_region.get("primary_label"),
                    "vlm_confidence": best_region.get("vlm_confidence"),
                    "bbox_area": best_region.get("bbox_area"),
                    "asset_decision": best_region.get("asset_decision"),
                    "top1_name_cn": best_region.get("top1_name_cn"),
                    "top1_name_en": best_region.get("top1_name_en"),
                    "top1_score": best_region.get("top1_score"),
                    "object_taxonomy_hypothesis": (best_region.get("image_understanding") or {}).get("object_taxonomy_hypothesis", {}),
                    "object_taxonomy_hint_status": ((best_region.get("image_understanding") or {}).get("object_taxonomy_database_hint") or {}).get("status") if isinstance((best_region.get("image_understanding") or {}).get("object_taxonomy_database_hint"), dict) else None,
                },
                "regions": items,
            })

        final_summary = {
            "image_id": image_id,
            "pipeline_status": "staging_only_completed",
            "input_image_path": row.get("image_path"),
            "stage_outputs": {
                "target_region_manifest": str(target_manifest_path),
                "vlm_summary": str(vlm_summary_path),
                "review_summary": str(review_summary_path),
                "embedding_summary": str(embedding_summary_path),
                "dedup_summary": str(dedup_summary_path),
            },
            "counts": {
                "num_regions": len(flat_regions),
                "unique_label_count": len(asset_groups),
                "review_status_counts": review_summary.get("status_counts"),
                "dedup_decision_counts": dedup_summary.get("decision_counts"),
                "embedding_count": embedding_summary.get("num_embedded"),
            },
            "asset_groups": asset_groups,
            "flat_regions": flat_regions,
            "do_not_write_to_milvus_yet": True,
            "interpretation": [
                "The full pipeline has completed from region proposal to VLM labeling, review, embedding, and Milvus dedup search.",
                "This file is a human-readable staging summary, not a formal database write.",
                "02A object_name_candidates are natural-language proposals only. 02C validates recalled legal OBJECT tags, and 08 selects the final tag then reconstructs its real database parent path.",
                "If Milvus matches are weak or irrelevant, treat them as evidence that the current internal library may lack this asset category."
            ],
        }

        final_path = out_dir / "final_region_asset_summary_v1.json"
        final_path.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        image_report = {
            "image_id": image_id,
            "final_summary": str(final_path),
            "num_regions": len(flat_regions),
            "unique_label_count": len(asset_groups),
            "dedup_decision_counts": dedup_summary.get("decision_counts"),
        }
        overall.append(image_report)

        print(json.dumps(image_report, ensure_ascii=False, indent=2))
        print()

    report = {
        "stage": "06_final_region_asset_summary_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "images": overall,
        "do_not_write_to_milvus_yet": True,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("done")
    print(f"report={REPORT}")

if __name__ == "__main__":
    main()
