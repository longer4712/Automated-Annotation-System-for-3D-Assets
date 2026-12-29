from pathlib import Path
import argparse
import json
import re
import time
from collections import Counter

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
DEFAULT_OUT_JSONL = BASE / "outputs" / "asset_metadata_for_backend_v1.jsonl"
REPORT = BASE / "logs" / "09_bind_asset_metadata_for_backend_report_v1.json"

MODEL_SUFFIXES = {".usd", ".usda", ".usdc", ".urdf", ".glb", ".gltf", ".obj", ".ply"}
BAD_FALLBACK_SUFFIX = ".model"


def read_jsonl(path: Path):
    rows = []
    if not path or not Path(path).exists():
        return rows
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_load_json(path):
    try:
        if path and Path(path).exists():
            return load_json(Path(path))
    except Exception:
        return None
    return None


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def unique_keep_order(xs):
    out = []
    seen = set()
    for x in xs:
        sx = str(x or "").strip()
        if sx and sx not in seen:
            seen.add(sx)
            out.append(sx)
    return out


def filename_only(path_or_name):
    if not path_or_name:
        return ""
    return Path(str(path_or_name)).name


def has_model_suffix(name_or_path):
    if not name_or_path:
        return False
    return Path(str(name_or_path)).suffix.lower() in MODEL_SUFFIXES


def infer_format(model_path):
    if not model_path:
        return None
    suffix = Path(str(model_path)).suffix.lower()
    if suffix in MODEL_SUFFIXES:
        return suffix.lstrip(".")
    return None


def normalize_model_filename(name_or_path, model_format=None):
    """
    Normalize model file name for Excel.

    Fixes cases like:
      sm_scotchtape_a01_01.usd.model -> sm_scotchtape_a01_01.usd
      Pallets_A3.usd.model           -> Pallets_A3.usd

    Also avoids appending ".model" when the id already contains a real 3D suffix.
    """
    if not name_or_path:
        return ""

    name = filename_only(name_or_path).strip()
    if not name:
        return ""

    lower = name.lower()

    # Fix historical wrong fallback: xxx.usd.model / xxx.glb.model / xxx.urdf.model
    for suf in MODEL_SUFFIXES:
        bad = suf + BAD_FALLBACK_SUFFIX
        if lower.endswith(bad):
            return name[: -len(BAD_FALLBACK_SUFFIX)]

    # If already has a valid model suffix, keep it.
    if Path(name).suffix.lower() in MODEL_SUFFIXES:
        return name

    # If model_format is known, append the real format instead of ".model".
    fmt = str(model_format or "").strip().lower().lstrip(".")
    if fmt and f".{fmt}" in MODEL_SUFFIXES:
        return f"{name}.{fmt}"

    # Last resort: keep original name, do not append ".model".
    return name


def compact_db_attribute_tag(x):
    if not isinstance(x, dict):
        return None
    tag_id = str(x.get("tag_id") or x.get("raw_id") or x.get("id") or "").strip()
    name_cn = str(x.get("name_cn") or x.get("name") or "").strip()
    name_en = str(x.get("name_en") or "").strip()
    if not tag_id:
        return None
    return {
        "tag_id": tag_id,
        "raw_id": str(x.get("raw_id") or tag_id),
        "name": x.get("name") or name_cn or name_en,
        "name_cn": name_cn,
        "name_en": name_en,
        "category_raw": x.get("category_raw"),
        "confidence": x.get("confidence"),
        "evidence": x.get("evidence"),
        "path_raw_ids": x.get("path_raw_ids", []),
        "path": x.get("path", []),
    }


def collect_attributes(vlm_understanding):
    """Collect database-backed attribute tags only.

    Free-form VLM attribute strings are intentionally ignored. 02 is responsible for resolving
    visual attribute evidence to existing OBJECT_ATTRIBUTE tags from tag_category.json.
    """
    tags = []
    seen = set()
    for x in as_list(vlm_understanding.get("database_attribute_tags")):
        item = compact_db_attribute_tag(x)
        if not item:
            continue
        tid = item["tag_id"]
        if tid not in seen:
            seen.add(tid)
            tags.append(item)

    if not tags:
        for tid in as_list(vlm_understanding.get("attribute_tag_id_set")):
            tid = str(tid or "").strip()
            if tid and tid not in seen:
                seen.add(tid)
                tags.append({
                    "tag_id": tid,
                    "raw_id": tid,
                    "name": None,
                    "name_cn": None,
                    "name_en": None,
                })

    return {
        "database_attribute_tags": tags,
        "attribute_tag_id_set": [x["tag_id"] for x in tags if x.get("tag_id")],
        "attribute_policy": "database_existing_only_no_new_attribute_tags",
    }


def collect_physical_properties(region, vlm):
    review_json = safe_load_json(region.get("review_json"))
    if isinstance(review_json, dict):
        phys = review_json.get("physical_properties")
        if isinstance(phys, dict) and any(v is not None for v in phys.values()):
            return phys

    if isinstance(vlm, dict):
        phys = vlm.get("physical_properties")
        if isinstance(phys, dict):
            return phys

    return {
        "mass_kg": None, "density_kg_m3": None, "static_friction": None,
        "dynamic_friction": None, "restitution": None,
        "collider_type": None, "rigidbody_enabled": None,
        "stiffness_n_m": None, "linear_damping": None, "angular_damping": None,
    }


def merge_attribute_sources(region, vlm_understanding):
    """Merge attribute ids/tags from all reliable upstream locations.

    06 may store only a compact understanding in flat_regions. To avoid losing
    OBJECT_ATTRIBUTE ids generated by 02, this function also reloads the original
    VLM JSON referenced by region["vlm_json"] and merges:
    - database_attribute_tags
    - attribute_tag_id_set

    It still does NOT invent free-form attributes. Only database-backed ids/tags are exported.
    """
    merged = {
        "database_attribute_tags": [],
        "attribute_tag_id_set": [],
    }

    def add_from(src):
        if not isinstance(src, dict):
            return

        if src.get("database_attribute_tags") is not None:
            merged["database_attribute_tags"].extend(as_list(src.get("database_attribute_tags")))

        if src.get("attribute_tag_id_set") is not None:
            merged["attribute_tag_id_set"].extend(as_list(src.get("attribute_tag_id_set")))

        for k in ["parsed", "image_understanding", "vlm_parsed", "attributes"]:
            sub = src.get(k)
            if isinstance(sub, dict):
                add_from(sub)

    # Stage 03 is the authoritative source for final attributes when its review JSON exists.
    # This prevents low-confidence raw attributes in the stage-02 VLM JSON from being merged
    # back into the final metadata after they were rejected by the confidence gate.
    review_json = safe_load_json(region.get("review_json"))
    if isinstance(review_json, dict) and review_json.get("attribute_review_applied"):
        add_from(review_json)
        reviewed = review_json.get("parsed_after_review")
        if isinstance(reviewed, dict):
            add_from(reviewed)
    else:
        add_from(vlm_understanding)
        add_from(region)
        vlm_json = safe_load_json(region.get("vlm_json"))
        add_from(vlm_json)

    dedup_tags = []
    seen_tags = set()
    for x in merged["database_attribute_tags"]:
        item = compact_db_attribute_tag(x)
        if not item:
            continue
        tid = str(item.get("tag_id") or "").strip()
        if tid and tid not in seen_tags:
            seen_tags.add(tid)
            dedup_tags.append(item)

    ids = []
    for tid in merged["attribute_tag_id_set"]:
        tid = str(tid or "").strip()
        if tid and tid not in seen_tags:
            ids.append(tid)

    return {
        "database_attribute_tags": dedup_tags,
        "attribute_tag_id_set": unique_keep_order([x.get("tag_id") for x in dedup_tags] + ids),
    }


def load_optional_source_manifest(path):
    rows = read_jsonl(path) if path else []
    by_image_id, by_image_path, by_thumbnail = {}, {}, {}
    for r in rows:
        if r.get("image_id"):
            by_image_id[str(r["image_id"])] = r
        for k in ["image_path", "thumbnail_path", "preview_image_path"]:
            if r.get(k):
                try:
                    by_image_path[str(Path(str(r[k])).resolve())] = r
                except Exception:
                    pass
                by_thumbnail[str(r[k])] = r
    return by_image_id, by_image_path, by_thumbnail


def choose_source_row(row, by_image_id, by_image_path, by_thumbnail):
    image_id = row.get("image_id")
    image_path = row.get("image_path")
    if image_id and image_id in by_image_id:
        return by_image_id[image_id]
    if image_path:
        try:
            resolved = str(Path(image_path).resolve())
            if resolved in by_image_path:
                return by_image_path[resolved]
        except Exception:
            pass
        if image_path in by_thumbnail:
            return by_thumbnail[image_path]
    return {}


def first_existing(source_row, keys):
    for k in keys:
        if source_row.get(k):
            return source_row.get(k)
    return None


def choose_model_file_ref(source_row, external_model_id, model_path, model_format):
    """
    Choose a clean model file name.

    Priority:
    1. model_file_ref / model_filename from source manifest
    2. model_path filename
    3. external_model_id if it already has .usd/.glb/etc.
    4. external_model_id + real model_format if known
    5. external_model_id as-is

    Never append ".model".
    """
    raw = source_row.get("model_file_ref") or source_row.get("model_filename")
    if raw:
        return normalize_model_filename(raw, model_format)

    if model_path:
        return normalize_model_filename(Path(str(model_path)).name, model_format)

    if external_model_id:
        external_model_id = str(external_model_id).strip()
        if has_model_suffix(external_model_id):
            return normalize_model_filename(external_model_id, model_format)
        return normalize_model_filename(external_model_id, model_format)

    return ""


def infer_model_fields(row, source_row):
    image_id = row.get("image_id")
    image_path = row.get("image_path")
    stem = Path(image_path).stem if image_path else image_id

    source_dataset = source_row.get("source_dataset") or source_row.get("dataset") or "unknown"
    external_model_id = (
        source_row.get("external_model_id")
        or source_row.get("3dmodel_id")
        or source_row.get("model_id")
        or source_row.get("asset_id")
        or stem
    )

    usd_path = first_existing(source_row, ["usd_path", "usda_path", "usdc_path"])
    urdf_path = source_row.get("urdf_path")
    glb_path = source_row.get("glb_path")
    model_path = (
        first_existing(source_row, ["model_path", "model_file_path", "model_file", "asset_path"])
        or usd_path
        or urdf_path
        or glb_path
    )

    model_format = (
        source_row.get("model_format")
        or infer_format(model_path)
        or infer_format(usd_path)
        or infer_format(urdf_path)
        or infer_format(glb_path)
        or infer_format(external_model_id)
    )

    model_file_ref = choose_model_file_ref(
        source_row=source_row,
        external_model_id=external_model_id,
        model_path=model_path,
        model_format=model_format,
    )

    thumbnail_path = (
        source_row.get("thumbnail_path")
        or source_row.get("preview_image_path")
        or source_row.get("image_path")
        or image_path
    )
    asset_id = source_row.get("asset_id") or f"{source_dataset}_{external_model_id}"

    return {
        "asset_id": str(asset_id),
        "source_dataset": str(source_dataset),
        "external_model_id": str(external_model_id),
        "model_file_ref": str(model_file_ref),
        "model_path": str(model_path) if model_path else None,
        "model_format": model_format,
        "usd_path": str(usd_path) if usd_path else None,
        "urdf_path": str(urdf_path) if urdf_path else None,
        "glb_path": str(glb_path) if glb_path else None,
        "thumbnail_path": str(thumbnail_path) if thumbnail_path else None,
        "include_model_binary": False,
    }


def get_region_mapping(mapping_summary, region_id):
    for item in mapping_summary.get("region_mappings", []):
        if item.get("region_id") == region_id:
            obj = safe_load_json(item.get("mapping_json"))
            if obj:
                return obj
    return {}


def get_dedup_payload(region):
    data = safe_load_json(region.get("dedup_json")) or {}
    decision = data.get("decision") if isinstance(data.get("decision"), dict) else {}
    hits = data.get("milvus_hits") if isinstance(data.get("milvus_hits"), list) else []
    top1 = hits[0] if hits else {}
    return {
        "decision": region.get("asset_decision") or decision.get("asset_decision"),
        "decision_reasons": region.get("decision_reasons") or decision.get("decision_reasons"),
        "top1_name": region.get("top1_name_cn") or region.get("top1_name_en") or top1.get("name_cn") or top1.get("name_en"),
        "top1_name_cn": region.get("top1_name_cn") or top1.get("name_cn"),
        "top1_name_en": region.get("top1_name_en") or top1.get("name_en"),
        "top1_tag_id": region.get("top1_tag_id") or top1.get("tag_id"),
        "top1_score": region.get("top1_score") if region.get("top1_score") is not None else top1.get("score"),
        "dedup_json": region.get("dedup_json"),
    }


def _node_raw_id(node):
    if not isinstance(node, dict):
        return None
    return str(node.get("raw_id") or node.get("tag_id") or node.get("id") or "").strip() or None


def _node_name_cn(node):
    if not isinstance(node, dict):
        return None
    return node.get("name_cn") or node.get("name")


def _node_name_en(node):
    if not isinstance(node, dict):
        return None
    return node.get("name_en")


def extract_existing_object_nodes(object_decision):
    if not isinstance(object_decision, dict):
        return []
    levels = object_decision.get("levels") if isinstance(object_decision.get("levels"), list) else []
    status = str(object_decision.get("status") or "")
    suggested_new_level = object_decision.get("suggested_new_level")
    try:
        suggested_new_level = int(suggested_new_level) if suggested_new_level is not None else None
    except Exception:
        suggested_new_level = None

    max_existing_level = None
    if status.startswith("new_level_") and suggested_new_level:
        max_existing_level = suggested_new_level - 1

    nodes = []
    for rec in levels:
        if not isinstance(rec, dict):
            continue
        lvl = rec.get("level")
        try:
            lvl = int(lvl)
        except Exception:
            lvl = None
        if max_existing_level is not None and lvl is not None and lvl > max_existing_level:
            continue
        node = rec.get("selected_existing_node")
        rid = _node_raw_id(node)
        if rid:
            nodes.append(node)

    if not nodes and isinstance(object_decision.get("suggested_parent_node"), dict):
        nodes.append(object_decision["suggested_parent_node"])
    return nodes


def extract_existing_object_raw_ids(object_decision):
    return unique_keep_order([_node_raw_id(n) for n in extract_existing_object_nodes(object_decision)])


def suggested_parent_path_raw_ids(object_decision):
    ids = extract_existing_object_raw_ids(object_decision)
    if ids:
        return ids
    parent = object_decision.get("suggested_parent_node") if isinstance(object_decision, dict) else None
    if isinstance(parent, dict):
        raw_ids = parent.get("path_raw_ids") or []
        if raw_ids:
            return unique_keep_order(raw_ids)
        rid = _node_raw_id(parent)
        if rid:
            return [rid]
    return []


def compact_object_taxonomy(object_decision):
    if not isinstance(object_decision, dict):
        object_decision = {}
    raw_ids = extract_existing_object_raw_ids(object_decision)
    return {
        "status": object_decision.get("status"),
        "path": object_decision.get("matched_existing_path") or object_decision.get("path", []),
        "node_ids": object_decision.get("matched_existing_node_ids") or object_decision.get("node_ids", []),
        "raw_ids": raw_ids,
        "suggested_new_level": object_decision.get("suggested_new_level"),
        "suggested_new_object_name": object_decision.get("suggested_new_object_name"),
        "suggested_parent_node": object_decision.get("suggested_parent_node"),
        "suggested_parent_path_raw_ids": suggested_parent_path_raw_ids(object_decision),
        "levels": object_decision.get("levels", []),
        "review_required": object_decision.get("review_required"),
        "taxonomy_coverage": object_decision.get("taxonomy_coverage", {}),
        "decision_rule": object_decision.get("decision_rule", {}),
    }


def choose_material_name(source_row, model_fields, vlm, region, object_decision=None):
    # Explicit source metadata remains authoritative when supplied.
    for key in ["material_name", "asset_name", "name_cn", "name", "display_name", "title"]:
        if source_row.get(key):
            return str(source_row.get(key)).strip()

    object_decision = object_decision if isinstance(object_decision, dict) else {}
    # Otherwise prefer the final name selected together with the legal OBJECT tag in 08.
    return str(
        object_decision.get("final_object_name_cn")
        or object_decision.get("final_tag_name_cn")
        or vlm.get("primary_object_name")
        or region.get("primary_object_name")
        or vlm.get("primary_label")
        or region.get("primary_label")
        or model_fields.get("external_model_id")
        or model_fields.get("asset_id")
        or ""
    ).strip()


def level_hypothesis_name_en(object_decision, level):
    for rec in as_list(object_decision.get("levels") if isinstance(object_decision, dict) else []):
        if rec.get("level") == level and isinstance(rec.get("hypothesis"), dict):
            return rec["hypothesis"].get("predicted_name_en")
    return None


CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def to_snake_name(name):
    """英文名分隔符统一为下划线：tea table -> tea_table"""
    s = str(name or "").strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def choose_material_name_en(object_decision, object_taxonomy):
    """物料英文名（snake_case）。优先 08 的 final_object_name_en；
    VLM 偶尔输出中英混杂（如 Plastic周转箱），这类值跳过，回退到标签库标准英文名。"""
    decision = object_decision or {}
    taxonomy = object_taxonomy or {}
    for v in [
        decision.get("final_object_name_en"),
        taxonomy.get("final_object_name_en"),
        decision.get("final_tag_name_en"),
        taxonomy.get("final_tag_name_en"),
        (decision.get("selected_existing_node") or {}).get("name_en"),
    ]:
        if v and not CJK_RE.search(str(v)):
            return to_snake_name(v)
    return ""


def build_excel_export_fields(model_fields, source_row, region, vlm, object_decision, object_taxonomy, attrs):
    object_raw_ids = object_taxonomy.get("raw_ids") or extract_existing_object_raw_ids(object_decision)
    attribute_ids = attrs.get("attribute_tag_id_set", [])

    model_file_name = normalize_model_filename(
        model_fields.get("model_file_ref")
        or model_fields.get("model_path")
        or model_fields.get("usd_path")
        or model_fields.get("urdf_path")
        or model_fields.get("glb_path"),
        model_fields.get("model_format"),
    )
    thumbnail_file_name = filename_only(model_fields.get("thumbnail_path"))

    status = object_taxonomy.get("status")
    suggested_new_level = object_taxonomy.get("suggested_new_level")
    suggested_name_cn = object_taxonomy.get("suggested_new_object_name")
    suggested_name_en = level_hypothesis_name_en(object_decision, suggested_new_level) if suggested_new_level else None
    parent_path_raw_ids = object_taxonomy.get("suggested_parent_path_raw_ids") or suggested_parent_path_raw_ids(object_decision)
    parent_path_id = "/" + "/".join(parent_path_raw_ids) if parent_path_raw_ids else ""

    need_create = status in {"new_level_2_object_candidate", "new_level_3_object_candidate"}

    return {
        "material_name": choose_material_name(source_row, model_fields, vlm, region, object_decision),
        "material_name_en": choose_material_name_en(object_decision, object_taxonomy),
        "object_tag_id_set": object_raw_ids,
        "attribute_tag_id_set": attribute_ids,
        "model_file_name": model_file_name,
        "thumbnail_file_name": thumbnail_file_name,
        "taxonomy_coverage": object_taxonomy.get("taxonomy_coverage", {}),
        "new_object_tag_candidate": {
            "need_create": bool(need_create),
            "status": status,
            "suggested_new_level": suggested_new_level,
            "parent_path_id": parent_path_id,
            "parent_path_raw_ids": parent_path_raw_ids,
            "name_cn": suggested_name_cn if need_create else None,
            "name_en": suggested_name_en if need_create else None,
            "review_required": True if need_create else False,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest-jsonl", default=None, help="Optional source manifest JSONL for image/model binding")
    parser.add_argument("--out-jsonl", default=str(DEFAULT_OUT_JSONL))
    parser.add_argument("--top-region-only", action="store_true", help="Only export the best/first region per image")
    args = parser.parse_args()

    start = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    by_image_id, by_image_path, by_thumbnail = load_optional_source_manifest(args.source_manifest_jsonl)
    rows = read_jsonl(BATCH_MANIFEST)
    records = []
    counts = Counter()

    print("========== 09 Bind Asset Metadata For Backend V1 ==========")
    print(f"batch_manifest={BATCH_MANIFEST}")
    print(f"source_manifest_jsonl={args.source_manifest_jsonl}")
    print(f"out_jsonl={out_jsonl}")
    print()

    for row in rows:
        image_id = row["image_id"]
        out_dir = Path(row["output_dir"])
        final_path = out_dir / "final_region_asset_summary_v1.json"
        mapping_summary_path = out_dir / "taxonomy_attribute_mapping" / "taxonomy_attribute_mapping_v1.json"

        if not final_path.exists():
            counts["missing_final_summary"] += 1
            continue
        if not mapping_summary_path.exists():
            counts["missing_taxonomy_mapping"] += 1
            continue

        final_summary = load_json(final_path)
        mapping_summary = load_json(mapping_summary_path)
        source_row = choose_source_row(row, by_image_id, by_image_path, by_thumbnail)
        model_fields = infer_model_fields(row, source_row)

        regions = final_summary.get("flat_regions", [])
        if args.top_region_only and regions:
            regions = sorted(
                regions,
                key=lambda x: (
                    float(x.get("vlm_confidence") or 0.0),
                    float(x.get("bbox_area") or 0.0),
                ),
                reverse=True,
            )[:1]

        for region in regions:
            region_id = region.get("region_id")
            mapping = get_region_mapping(mapping_summary, region_id)

            vlm = region.get("image_understanding") or region.get("vlm_parsed") or {}
            if not isinstance(vlm, dict):
                vlm = {}

            object_decision = mapping.get("object_taxonomy_decision") or mapping.get("object_taxonomy") or {}
            object_taxonomy = compact_object_taxonomy(object_decision)

            attrs = collect_attributes(merge_attribute_sources(region, vlm))
            physical_properties = collect_physical_properties(region, vlm)

            # Apply corrected English name from 02d if available
            proposal_dir = Path(row["output_dir"]) / "missing_taxonomy_proposal"
            proposal_file = proposal_dir / f"{region_id}_missing_taxonomy_proposal_02d_v1.json"
            corrected_name_en = None
            if proposal_file.exists():
                try:
                    prop = json.loads(proposal_file.read_text(encoding="utf-8"))
                    corrected_name_en = prop.get("corrected_name_en")
                except Exception:
                    pass

            if corrected_name_en:
                if isinstance(vlm, dict) and vlm.get("object_name_candidates"):
                    for cand in vlm["object_name_candidates"]:
                        if isinstance(cand, dict):
                            cand["name_en"] = corrected_name_en
                            break

            excel_export_fields = build_excel_export_fields(
                model_fields,
                source_row,
                region,
                vlm,
                object_decision,
                object_taxonomy,
                attrs,
            )

            dedup = get_dedup_payload(region)

            review_reasons = []
            source_review = region.get("review_status")
            taxonomy_review = (mapping.get("taxonomy_review") or {}).get("review_status")
            object_status = object_taxonomy.get("status")

            if source_review and source_review != "approved":
                review_reasons.append(f"review_gate:{source_review}")
            if taxonomy_review and taxonomy_review != "approved":
                review_reasons.append(f"taxonomy:{taxonomy_review}")
            if object_status and object_status != "matched_existing_path":
                review_reasons.append(f"object_taxonomy:{object_status}")
            if dedup.get("decision") in {"needs_review_existing_candidate", "alias_mapping_candidate"}:
                review_reasons.append(f"dedup:{dedup.get('decision')}")

            review_status = "needs_review" if review_reasons else "approved"

            record = {
                **model_fields,
                "region_asset_id": f"{model_fields['asset_id']}__{region_id}",
                "image_id": image_id,
                "region_id": region_id,

                "image_understanding": {
                    "subject_type": vlm.get("subject_type") or region.get("subject_type"),
                    "primary_object_name": vlm.get("primary_object_name") or region.get("primary_object_name"),
                    "primary_label": vlm.get("primary_label") or region.get("primary_label"),
                    "corrected_name_en": corrected_name_en,
                    "description": vlm.get("visual_description"),
                    "object_name_candidates": vlm.get("object_name_candidates", []),
                    "candidate_object_names": vlm.get("candidate_object_names", []),
                    "final_object_name_cn": object_decision.get("final_object_name_cn"),
                    "final_tag_id": object_decision.get("final_tag_id"),
                    "final_tag_name_cn": object_decision.get("final_tag_name_cn"),
                    "object_taxonomy_hypothesis": vlm.get("object_taxonomy_hypothesis", {}),
                    "object_taxonomy_database_hint": vlm.get("object_taxonomy_database_hint", {}),
                    "possible_scene_names": vlm.get("possible_scene_names", []),
                    "confidence": vlm.get("confidence") or region.get("vlm_confidence"),
                },

                "object_taxonomy": object_taxonomy,
                "taxonomy_coverage": object_taxonomy.get("taxonomy_coverage", {}),
                "attributes": attrs,
                "physical_properties": physical_properties,

                "taxonomy_update_policy": {
                    "allow_update_domains": ["object"],
                    "disallow_update_domains": ["scene", "attribute", "action"],
                    "object_update_only": True,
                    "auto_write_new_tags": False,
                    "new_object_candidates_require_human_review": True,
                },

                "taxonomy_review": {
                    "review_status": review_status,
                    "review_reasons": review_reasons,
                    "manual_review_required": review_status != "approved",
                    "do_not_write_new_tags_to_formal_db": True,
                },

                "embedding": {
                    "embedding_path": region.get("embedding_vector_path"),
                    "embedding_meta_path": region.get("embedding_meta_path"),
                    "embedding_dim": 4096 if region.get("embedding_vector_path") else None,
                },

                "milvus_dedup": dedup,
                "excel_export_fields": dict(excel_export_fields, corrected_name_en=corrected_name_en),

                "source_files": {
                    "input_image_path": row.get("image_path"),
                    "context_crop_path": region.get("context_crop_path"),
                    "masked_crop_path": region.get("masked_crop_path"),
                    "vlm_json": region.get("vlm_json"),
                    "review_json": region.get("review_json"),
                    "taxonomy_mapping_json": mapping.get("mapping_json"),
                    "final_summary_json": str(final_path),
                },

                "database_write_policy": {
                    "include_model_binary": False,
                    "write_to_formal_db": False,
                    "staging_only": True,
                    "new_object_category_candidates_require_human_review": True,
                },
            }

            records.append(record)
            counts["records"] += 1
            counts[f"review:{review_status}"] += 1
            if object_status:
                counts[f"object:{object_status}"] += 1

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "stage": "09_bind_asset_metadata_for_backend_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "source_manifest_jsonl": args.source_manifest_jsonl,
        "out_jsonl": str(out_jsonl),
        "counts": dict(counts),
        "num_records": len(records),
        "sample_records": records[:5],
        "elapsed_seconds": round(time.time() - start, 2),
        "note": "Output contains metadata/model references only. excel_export_fields is the minimal subset for final Excel submission. Object taxonomy update scope is OBJECT only; attributes are existing database attribute tags only.",
    }

    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("done")
    print(json.dumps({
        "num_records": len(records),
        "counts": dict(counts),
        "out_jsonl": str(out_jsonl),
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()