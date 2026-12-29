from pathlib import Path
import os
import re
import json
from collections import Counter

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
REPORT = BASE / "logs" / "03_review_gate_regions_report_v1.json"

TAG_CATEGORY_JSON = Path(os.environ.get("TAG_CATEGORY_JSON", "/home/frontop/tag_category.json"))

MIN_CONFIDENCE_APPROVE = 0.80
MIN_CONFIDENCE_REVIEW = 0.60

ENABLE_ATTRIBUTE_LEAF_COMPLETION = os.environ.get("ENABLE_ATTRIBUTE_LEAF_COMPLETION", "0") == "1"
ATTRIBUTE_CONFIDENCE_THRESHOLD = float(os.environ.get("ATTRIBUTE_CONFIDENCE_THRESHOLD", "0.80"))
REJECT_MISSING_ATTRIBUTE_CONFIDENCE = os.environ.get("REJECT_MISSING_ATTRIBUTE_CONFIDENCE", "1") == "1"
REQUIRE_STAGE02B_CONFIDENCE_FILE = os.environ.get("REQUIRE_STAGE02B_CONFIDENCE_FILE", "1") == "1"

# 默认不保留父级属性，避免 Excel 里出现“光学属性 / 几何属性”这种泛标签。
# 如果你们后端确实要求父级 ID 也一起绑定，可以运行时设置 KEEP_ATTRIBUTE_PARENT_IDS=1。
KEEP_ATTRIBUTE_PARENT_IDS = os.environ.get("KEEP_ATTRIBUTE_PARENT_IDS", "0") == "1"
ATTRIBUTE_FINAL_ALLOWED_LEVELS = set(int(x) for x in os.environ.get("ATTRIBUTE_FINAL_ALLOWED_LEVELS", "3,4").split(",") if x.strip())

BAD_LABELS = {"unknown", "object", "thing", "item", "region", "background", "none", "n/a"}
LOW_QUALITY_FLAGS = {
    "low_resolution",
    "ambiguous",
    "partial",
    "too_small",
    "not_standalone_object",
    "unclear",
    "occluded",
}

VALID_SUBJECT_TYPES = {"scene", "area", "object", "part", "unknown"}


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm_label(x):
    return str(x or "").strip().lower()


def norm_text(x):
    return re.sub(r"\s+", "", str(x or "").strip().lower())


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def list_to_text(xs):
    return ", ".join([str(x).strip() for x in as_list(xs) if str(x).strip()])


def dict_list_text(d):
    if not isinstance(d, dict):
        return ""
    parts = []
    for k, v in d.items():
        vals = list_to_text(v)
        if vals:
            parts.append(f"{k}: {vals}")
    return " | ".join(parts)


def sid(x):
    if x is None:
        return ""
    if isinstance(x, dict) and "$numberLong" in x:
        return str(x["$numberLong"])
    return str(x).strip()


def tag_name(r):
    return str(
        r.get("name_cn")
        or r.get("name")
        or r.get("tag_name")
        or r.get("display_name")
        or r.get("name_en")
        or ""
    ).strip()


def tag_parent_id(r):
    return sid(r.get("parent_id") or r.get("parentId") or r.get("pid"))


def load_attribute_db():
    """
    加载 OBJECT_ATTRIBUTE 标签，用于 03 阶段补全叶子属性。
    """
    if not TAG_CATEGORY_JSON.exists():
        return {
            "by_id": {},
            "children": {},
            "leaves": [],
            "by_name": {},
        }

    records = json.loads(TAG_CATEGORY_JSON.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        return {
            "by_id": {},
            "children": {},
            "leaves": [],
            "by_name": {},
        }

    by_id = {}
    for r in records:
        if not isinstance(r, dict):
            continue
        rid = sid(r.get("_id") or r.get("id"))
        if rid:
            by_id[rid] = r

    children = {}
    for r in records:
        if not isinstance(r, dict):
            continue
        rid = sid(r.get("_id") or r.get("id"))
        pid = tag_parent_id(r)
        if rid and pid:
            children.setdefault(pid, []).append(rid)

    leaves = []
    by_name = {}

    for rid, r in by_id.items():
        cat = str(r.get("category") or "").upper().strip()
        if cat != "OBJECT_ATTRIBUTE":
            continue

        nm = tag_name(r)
        if not nm:
            continue

        is_leaf = len(children.get(rid, [])) == 0
        if is_leaf:
            leaves.append(rid)

        by_name.setdefault(norm_text(nm), []).append(rid)

    return {
        "by_id": by_id,
        "children": children,
        "leaves": leaves,
        "by_name": by_name,
    }


def path_ids_of_tag(tag_id, attr_db):
    by_id = attr_db["by_id"]
    ids = []
    cur = by_id.get(str(tag_id))
    seen = set()

    while isinstance(cur, dict):
        rid = sid(cur.get("_id") or cur.get("id"))
        if not rid or rid in seen:
            break
        seen.add(rid)
        ids.append(rid)

        pid = tag_parent_id(cur)
        if not pid or pid not in by_id:
            break
        cur = by_id.get(pid)

    return list(reversed(ids))



def tag_level(tag_id, attr_db):
    r = attr_db["by_id"].get(str(tag_id))
    if not r:
        return None
    try:
        return int(r.get("level"))
    except Exception:
        return None


def is_allowed_attribute_level(tag_id, attr_db):
    lv = tag_level(tag_id, attr_db)
    return lv in ATTRIBUTE_FINAL_ALLOWED_LEVELS


def tag_path_text(tag_id, attr_db):
    by_id = attr_db["by_id"]
    names = []
    for x in path_ids_of_tag(tag_id, attr_db):
        r = by_id.get(x)
        if r:
            nm = tag_name(r)
            if nm:
                names.append(nm)
    return " / ".join(names)


def compact_attribute_node_by_id(tag_id, attr_db, confidence=None, evidence=""):
    r = attr_db["by_id"].get(str(tag_id))
    if not r:
        return None

    rid = sid(r.get("_id") or r.get("id"))
    path_ids = path_ids_of_tag(rid, attr_db)
    path_names = []
    for x in path_ids[:-1]:
        rr = attr_db["by_id"].get(x)
        if rr:
            path_names.append(tag_name(rr))

    return {
        "tag_id": rid,
        "raw_id": rid,
        "name": tag_name(r),
        "name_cn": tag_name(r),
        "name_en": str(r.get("name_en") or "").strip(),
        "category_raw": str(r.get("category") or "").upper().strip(),
        "level": r.get("level"),
        "path_raw_ids": path_ids[:-1],
        "path": path_names,
        "confidence": confidence,
        "evidence": str(evidence or "").strip(),
    }


def is_ancestor_id(parent_id, child_id, attr_db):
    parent_id = str(parent_id)
    child_id = str(child_id)
    if parent_id == child_id:
        return False
    return parent_id in path_ids_of_tag(child_id, attr_db)[:-1]


def unique_keep_order(xs):
    out = []
    seen = set()
    for x in xs:
        sx = str(x or "").strip()
        if sx and sx not in seen:
            seen.add(sx)
            out.append(sx)
    return out


def collect_existing_attribute_ids(parsed):
    ids = []

    for x in as_list(parsed.get("attribute_tag_id_set")):
        sx = str(x or "").strip()
        if sx:
            ids.append(sx)

    for x in as_list(parsed.get("database_attribute_tags")):
        if isinstance(x, dict):
            sx = str(x.get("tag_id") or x.get("raw_id") or x.get("id") or "").strip()
            if sx:
                ids.append(sx)

    return unique_keep_order(ids)



def resolve_stage02b_confidence_path(row, region_id):
    """Resolve the independent 02B confidence JSON for one region.

    The normal location is:
      outputs/<image_id>/attribute_confidence/<region_id>_attribute_confidence_02b_v1.json
    """
    candidate_dirs = []

    explicit_dir = row.get("attribute_confidence_dir")
    if explicit_dir:
        candidate_dirs.append(Path(explicit_dir))

    output_dir = row.get("output_dir")
    if output_dir:
        candidate_dirs.append(Path(output_dir) / "attribute_confidence")

    vlm_output_dir = row.get("vlm_output_dir")
    if vlm_output_dir:
        candidate_dirs.append(Path(vlm_output_dir).parent / "attribute_confidence")

    # Deduplicate while preserving order.
    unique_dirs = []
    seen = set()
    for d in candidate_dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique_dirs.append(d)

    filenames = [
        f"{region_id}_attribute_confidence_02b_v1.json",
        f"{region_id}_attribute_confidence_v1.json",
    ]

    tried = []
    for d in unique_dirs:
        for name in filenames:
            p = d / name
            tried.append(str(p))
            if p.exists():
                return p, tried

    return None, tried


def parse_attribute_confidence(value):
    try:
        score = float(value)
    except Exception:
        return None
    if not 0.0 <= score <= 1.0:
        return None
    return score


def merge_stage02a_attributes_with_stage02b_confidence(parsed, row, region_id, attr_db):
    """Merge frozen 02A attribute ids with independent 02B confidence scores.

    Contract:
    - 02A ``attribute_tag_id_set`` is authoritative for membership and order.
    - 02B may only supply a score for those ids.
    - Extra ids from 02B are ignored.
    - Missing/invalid scores remain ``None`` and are handled by the stage-03 gate.
    - This function never applies the final threshold.
    """
    if not isinstance(parsed, dict):
        return parsed, {
            "enabled": True,
            "status": "parsed_not_dict",
            "confidence_json": None,
        }

    # Freeze membership and order from 02A.
    selected_ids = unique_keep_order([
        str(x or "").strip()
        for x in as_list(parsed.get("attribute_tag_id_set"))
        if str(x or "").strip()
    ])
    if not selected_ids:
        # Defensive fallback for older 02A outputs.
        selected_ids = collect_existing_attribute_ids(parsed)

    confidence_path, tried_paths = resolve_stage02b_confidence_path(row, region_id)

    confidence_obj = None
    confidence_rows = []
    status = "ok"

    if confidence_path is None:
        status = "missing_stage02b_confidence_file"
    else:
        try:
            confidence_obj = json.loads(confidence_path.read_text(encoding="utf-8"))
            confidence_rows = as_list(confidence_obj.get("attribute_confidences"))
        except Exception as e:
            status = "invalid_stage02b_confidence_file"
            confidence_obj = {"parse_error": repr(e)}
            confidence_rows = []

    scores_by_id = {}
    duplicate_score_ids = []
    extra_ids_ignored = []

    selected_set = set(selected_ids)
    for item in confidence_rows:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("tag_id") or "").strip()
        if not tid:
            continue
        if tid not in selected_set:
            extra_ids_ignored.append(tid)
            continue

        score = parse_attribute_confidence(item.get("confidence"))
        if tid in scores_by_id:
            duplicate_score_ids.append(tid)
            old = scores_by_id.get(tid)
            if score is not None and (old is None or score > old):
                scores_by_id[tid] = score
        else:
            scores_by_id[tid] = score

    # Keep original DB metadata when available, but membership still follows selected_ids.
    old_tag_by_id = {}
    for item in as_list(parsed.get("database_attribute_tags")):
        if not isinstance(item, dict):
            continue
        tid = str(item.get("tag_id") or item.get("raw_id") or item.get("id") or "").strip()
        if tid:
            old_tag_by_id[tid] = item

    merged_tags = []
    merged_predictions = []
    missing_score_ids = []

    for tid in selected_ids:
        score = scores_by_id.get(tid)
        if tid not in scores_by_id or score is None:
            missing_score_ids.append(tid)

        evidence = "02B_independent_attribute_scoring"
        tag = compact_attribute_node_by_id(
            tid,
            attr_db,
            confidence=score,
            evidence=evidence,
        )

        # Preserve an older 02A tag record if the local DB lookup unexpectedly fails.
        if tag is None:
            old = dict(old_tag_by_id.get(tid, {}))
            if old:
                old["tag_id"] = tid
                old["confidence"] = score
                old["evidence"] = evidence
                tag = old

        if tag is not None:
            merged_tags.append(tag)

        merged_predictions.append({
            "tag_id": tid,
            "confidence": score,
            "evidence": evidence,
        })

    parsed["stage02a_attribute_tag_id_set"] = list(selected_ids)
    parsed["attribute_tag_id_set"] = list(selected_ids)
    parsed["database_attribute_tags"] = merged_tags
    parsed["attribute_predictions"] = merged_predictions
    parsed["attribute_confidence_source"] = {
        "selection_stage": "02A",
        "confidence_stage": "02B",
        "confidence_json": str(confidence_path) if confidence_path else None,
        "status": status,
        "require_stage02b_confidence_file": REQUIRE_STAGE02B_CONFIDENCE_FILE,
        "tried_paths": tried_paths,
        "selected_count": len(selected_ids),
        "scored_count": sum(1 for x in merged_predictions if x.get("confidence") is not None),
        "missing_score_ids": missing_score_ids,
        "extra_ids_ignored": unique_keep_order(extra_ids_ignored),
        "duplicate_score_ids": unique_keep_order(duplicate_score_ids),
        "stage02b_status": confidence_obj.get("status") if isinstance(confidence_obj, dict) else None,
        "stage02b_json_parse_ok": confidence_obj.get("json_parse_ok") if isinstance(confidence_obj, dict) else None,
    }

    return parsed, parsed["attribute_confidence_source"]


def build_attribute_evidence_text(vlm_obj, parsed):
    parts = []

    for key in [
        "primary_object_name",
        "primary_label",
        "visual_description",
        "candidate_object_names",
        "candidate_names_cn",
        "candidate_names_en",
        "object_taxonomy_hypothesis",
        "object_taxonomy_database_hint",
        "quality_flags",
    ]:
        v = parsed.get(key)
        try:
            parts.append(json.dumps(v, ensure_ascii=False))
        except Exception:
            parts.append(str(v))

    # raw_output 很重要：有时候模型正文说了“黄色”，但结构化字段没选中黄色 ID。
    raw_output = vlm_obj.get("raw_output")
    if raw_output:
        parts.append(str(raw_output))

    return "\n".join([str(x) for x in parts if str(x or "").strip()])


def find_leaf_by_exact_name(name, attr_db):
    ids = attr_db["by_name"].get(norm_text(name), [])
    out = []
    for tid in ids:
        if tid in attr_db["leaves"]:
            out.append(tid)
    return out


def complete_attribute_tags(parsed, vlm_obj, attr_db):
    """
    03 阶段补全属性叶子节点。
    目前做保守规则：
    - 文本证据出现叶子属性名，则补充对应叶子 ID；
    - 黄色等颜色类属性会被稳定补全；
    - 箱/盒/筐/crate/box 这类形态可补“立方体”；
    - 如果叶子和父级同时存在，默认删除父级。
    """
    if not ENABLE_ATTRIBUTE_LEAF_COMPLETION or not isinstance(parsed, dict):
        return parsed, {"enabled": False}

    by_id = attr_db["by_id"]
    evidence = build_attribute_evidence_text(vlm_obj, parsed)
    evidence_norm = norm_text(evidence)

    original_ids = collect_existing_attribute_ids(parsed)
    selected_ids = [x for x in original_ids if x in by_id]

    added = []
    reasons = []

    # 1. 通用精确叶子名命中：黄色、红色、黑色、立方体等只要文本出现，就补叶子。
    # 为避免误伤，叶子名称至少 2 个字符。
    for leaf_id in attr_db["leaves"]:
        r = by_id.get(leaf_id)
        if not r:
            continue
        nm = tag_name(r)
        if not nm or len(nm) < 2:
            continue
        if norm_text(nm) and norm_text(nm) in evidence_norm:
            if leaf_id not in selected_ids:
                selected_ids.append(leaf_id)
                added.append(leaf_id)
                reasons.append(f"exact_leaf_name:{nm}")

    # 2. 常见颜色英文兜底。
    color_aliases = {
        "黄色": ["yellow", "yellow_", "_yellow", "黄"],
        "红色": ["red", "red_", "_red", "红"],
        "蓝色": ["blue", "blue_", "_blue", "蓝"],
        "绿色": ["green", "green_", "_green", "绿"],
        "黑色": ["black", "black_", "_black", "黑"],
        "白色": ["white", "white_", "_white", "白"],
        "灰色": ["gray", "grey", "gray_", "grey_", "_gray", "_grey", "灰"],
        "棕色": ["brown", "brown_", "_brown", "棕"],
    }

    low_evidence = evidence.lower()
    for leaf_name, aliases in color_aliases.items():
        if leaf_name in evidence or any(a in low_evidence for a in aliases):
            for tid in find_leaf_by_exact_name(leaf_name, attr_db):
                if tid not in selected_ids:
                    selected_ids.append(tid)
                    added.append(tid)
                    reasons.append(f"color_alias:{leaf_name}")

    # 3. 箱/盒/筐/crate/box 这类单物体资产，形态上优先补基本几何类叶子。
    # 注意：如果库里有“长方体”，会优先长方体；没有则用“立方体”。
    shape_evidence_words = ["箱", "盒", "筐", "crate", "box", "container"]
    if any(w in evidence for w in shape_evidence_words) or any(w in low_evidence for w in shape_evidence_words):
        target_shape_names = ["长方体", "立方体"]
        for shape_name in target_shape_names:
            tids = find_leaf_by_exact_name(shape_name, attr_db)
            if tids:
                for tid in tids:
                    if tid not in selected_ids:
                        selected_ids.append(tid)
                        added.append(tid)
                        reasons.append(f"box_shape_heuristic:{shape_name}")
                break

    # 4. 父级处理。
    # 默认：如果同一条路径上已经有叶子，删掉父级，避免 Excel 输出“光学属性/几何属性”这种泛标签。
    removed_parent_ids = []
    if not KEEP_ATTRIBUTE_PARENT_IDS:
        keep = []
        for tid in selected_ids:
            has_descendant = any(is_ancestor_id(tid, other, attr_db) for other in selected_ids)
            if has_descendant:
                removed_parent_ids.append(tid)
            else:
                keep.append(tid)
        selected_ids = keep
    else:
        # 可选：如果你们后端需要父级 ID，也可以补齐祖先节点。
        extra = []
        for tid in selected_ids:
            for pid in path_ids_of_tag(tid, attr_db)[:-1]:
                if pid not in selected_ids and pid not in extra:
                    extra.append(pid)
        selected_ids = unique_keep_order(extra + selected_ids)


    unsupported_removed_ids = []
    hard_red_removed_ids = []

    # 强制颜色安全过滤：
    # 红色只有在文本中明确出现“红色”，或英文 red 作为独立单词出现时才保留。
    # 避免 red 误命中 inferred / preferred / structured 等英文片段。
    def _has_strict_red_evidence(text):
        low = str(text or "").lower()
        if "红色" in str(text or ""):
            return True
        return re.search(r"(?<![a-z0-9])red(?![a-z0-9])", low) is not None

    RED_TAG_ID = "2049052884200869888"
    if RED_TAG_ID in selected_ids and not _has_strict_red_evidence(evidence):
        selected_ids = [x for x in selected_ids if x != RED_TAG_ID]
        try:
            unsupported_removed_ids.append(RED_TAG_ID)
        except Exception:
            unsupported_removed_ids = [RED_TAG_ID]


    # 最终等级过滤：只允许 level 3 / level 4 属性进入后续 Excel。
    # 这一步是兜底，即使 02 或补全逻辑产生了一二层泛属性，也会在这里删除。
    removed_level_ids = []
    level_filtered_ids = []
    for tid in selected_ids:
        if is_allowed_attribute_level(tid, attr_db):
            level_filtered_ids.append(tid)
        else:
            removed_level_ids.append(tid)
    selected_ids = level_filtered_ids


    # 最终强制颜色安全过滤：
    # 这里不能使用完整 raw_output，因为 raw_output/prompt 中可能包含允许属性列表，
    # 其中本来就有“红色”，会导致所有物体都误补红色。
    def _safe_color_evidence_text():
        safe_parts = []

        for key in [
            "primary_object_name",
            "primary_label",
            "visual_description",
            "candidate_object_names",
            "candidate_names_cn",
            "candidate_names_en",
            "shape_attributes",
            "color_attributes",
            "material_guess",
            "functional_category",
            "observed_attributes",
            "inferred_attributes",
        ]:
            try:
                safe_parts.append(json.dumps(parsed.get(key), ensure_ascii=False))
            except Exception:
                safe_parts.append(str(parsed.get(key)))

        # 文件名也可作为颜色证据，例如 SM_Crate_A01_Yellow_01
        for key in [
            "image_id",
            "context_image_path",
            "masked_image_path",
            "source_image_path",
        ]:
            try:
                safe_parts.append(str(vlm_obj.get(key) or ""))
            except Exception:
                pass

        return "\n".join([x for x in safe_parts if str(x or "").strip()])

    def _has_safe_red_evidence():
        safe = _safe_color_evidence_text()
        low = safe.lower()

        if "红色" in safe:
            return True

        # 英文 red 必须是独立 token，不能匹配 inferred / preferred / structured
        return re.search(r"(?<![a-z0-9])red(?![a-z0-9])", low) is not None

    RED_TAG_ID = "2049052884200869888"

    if RED_TAG_ID in selected_ids and not _has_safe_red_evidence():
        selected_ids = [x for x in selected_ids if x != RED_TAG_ID]
        hard_red_removed_ids.append(RED_TAG_ID)
        try:
            unsupported_removed_ids.append(RED_TAG_ID)
        except Exception:
            unsupported_removed_ids = [RED_TAG_ID]

    selected_ids = unique_keep_order(selected_ids)

    tags = []
    for tid in selected_ids:
        node = compact_attribute_node_by_id(tid, attr_db, confidence=0.95 if tid in added else None, evidence="03_attribute_leaf_completion" if tid in added else "")
        if node:
            tags.append(node)

    parsed["attribute_tag_id_set_raw_before_review_gate"] = original_ids
    parsed["database_attribute_tags"] = tags
    parsed["attribute_tag_id_set"] = [x["tag_id"] for x in tags if x.get("tag_id")]
    parsed["attribute_completion_debug"] = {
        "enabled": True,
        "added_leaf_ids": added,
        "added_leaf_paths": [tag_path_text(x, attr_db) for x in added],
        "removed_parent_ids": removed_parent_ids,
        "removed_parent_paths": [tag_path_text(x, attr_db) for x in removed_parent_ids],
        "removed_level_ids": removed_level_ids,
        "removed_level_paths": [tag_path_text(x, attr_db) for x in removed_level_ids],
        "hard_red_removed_ids": hard_red_removed_ids,
        "hard_red_removed_paths": [tag_path_text(x, attr_db) for x in hard_red_removed_ids],
        "final_attribute_tag_id_set": selected_ids,
        "final_attribute_paths": [tag_path_text(x, attr_db) for x in selected_ids],
        "keep_parent_ids": KEEP_ATTRIBUTE_PARENT_IDS,
        "reasons": reasons,
    }

    return parsed, parsed["attribute_completion_debug"]


def merge_stage02b_physical_properties(parsed, row, region_id):
    confidence_path, tried_paths = resolve_stage02b_confidence_path(row, region_id)
    debug_info = {
        "enabled": True,
        "status": "ok",
        "confidence_json": str(confidence_path) if confidence_path else None,
        "tried_paths": tried_paths,
    }

    defaults = {
        "mass_kg": None, "density_kg_m3": None, "static_friction": None,
        "dynamic_friction": None, "restitution": None,
        "collider_type": None, "rigidbody_enabled": None,
        "stiffness_n_m": None, "linear_damping": None, "angular_damping": None,
    }

    if confidence_path is None:
        debug_info["status"] = "missing_stage02b_confidence_file"
        parsed["physical_properties"] = dict(defaults)
    else:
        try:
            confidence_obj = json.loads(confidence_path.read_text(encoding="utf-8"))
            phys = confidence_obj.get("physical_properties")
            if isinstance(phys, dict):
                for key in defaults:
                    parsed.setdefault("physical_properties", {})[key] = phys.get(key)
                debug_info["status"] = "ok"
                debug_info["geometry_available"] = confidence_obj.get("geometry_available")
            else:
                debug_info["status"] = "no_physical_properties_in_02b"
                parsed["physical_properties"] = dict(defaults)
        except Exception as e:
            debug_info["status"] = "parse_error"
            debug_info["error"] = repr(e)
            parsed["physical_properties"] = dict(defaults)

    parsed["physical_properties_source"] = debug_info
    return parsed, debug_info


def apply_attribute_confidence_gate(parsed, attr_db):
    """Apply the final stage-03 gate to database-backed attribute predictions.

    Only attributes that:
    1. exist in the company OBJECT_ATTRIBUTE database,
    2. are on an allowed final level,
    3. were predicted with a valid per-attribute confidence, and
    4. meet ``ATTRIBUTE_CONFIDENCE_THRESHOLD``
    are retained for downstream metadata and Excel export.
    """
    if not isinstance(parsed, dict):
        return parsed, {"enabled": True, "threshold": ATTRIBUTE_CONFIDENCE_THRESHOLD, "error": "parsed_not_dict"}

    by_id = attr_db["by_id"]
    candidate_by_id = {}
    order = []

    def parse_confidence(value):
        try:
            score = float(value)
        except Exception:
            return None
        if not 0.0 <= score <= 1.0:
            return None
        return score

    def add_candidate(item, source):
        if isinstance(item, dict):
            tid = str(item.get("tag_id") or item.get("raw_id") or item.get("id") or "").strip()
            confidence = parse_confidence(item.get("confidence"))
            evidence = str(item.get("evidence") or item.get("reason") or "").strip()
        else:
            tid = str(item or "").strip()
            confidence = None
            evidence = ""
        if not tid:
            return
        candidate = {
            "tag_id": tid,
            "confidence": confidence,
            "evidence": evidence,
            "source": source,
        }
        old = candidate_by_id.get(tid)
        old_conf = old.get("confidence") if isinstance(old, dict) else None
        if old is None:
            candidate_by_id[tid] = candidate
            order.append(tid)
        elif confidence is not None and (old_conf is None or confidence > old_conf):
            candidate_by_id[tid] = candidate

    # 02B merged predictions first, then enriched database tags, then 02A id-only fallback.
    for item in as_list(parsed.get("attribute_predictions")):
        add_candidate(item, "02B_attribute_predictions")
    for item in as_list(parsed.get("database_attribute_tags")):
        add_candidate(item, "02_database_attribute_tags")
    for item in as_list(parsed.get("attribute_tag_id_set")):
        add_candidate(item, "legacy_attribute_tag_id_set")

    raw_candidates = [candidate_by_id[tid] for tid in order]
    accepted_tags = []
    accepted_predictions = []
    rejected = []

    for candidate in raw_candidates:
        tid = candidate["tag_id"]
        confidence = candidate.get("confidence")
        evidence = candidate.get("evidence") or ""
        source = candidate.get("source")
        db_row = by_id.get(tid)

        reason = None
        if not db_row:
            reason = "not_found_in_attribute_database"
        elif str(db_row.get("category") or "").upper().strip() != "OBJECT_ATTRIBUTE":
            reason = "not_object_attribute"
        elif not is_allowed_attribute_level(tid, attr_db):
            reason = "attribute_level_not_allowed"
        elif evidence == "03_attribute_leaf_completion" or source == "03_attribute_leaf_completion":
            reason = "not_predicted_by_stage_02"
        elif confidence is None and REJECT_MISSING_ATTRIBUTE_CONFIDENCE:
            reason = "missing_or_invalid_attribute_confidence"
        elif confidence is None:
            confidence = 0.0
        elif confidence < ATTRIBUTE_CONFIDENCE_THRESHOLD:
            reason = "below_attribute_confidence_threshold"

        if reason:
            rejected.append({
                **candidate,
                "reason": reason,
                "threshold": ATTRIBUTE_CONFIDENCE_THRESHOLD,
                "path": tag_path_text(tid, attr_db) if db_row else "",
            })
            continue

        tag = compact_attribute_node_by_id(tid, attr_db, confidence=confidence, evidence=evidence)
        if tag:
            accepted_tags.append(tag)
            accepted_predictions.append({
                "tag_id": tid,
                "confidence": confidence,
                "evidence": evidence,
            })

    parsed["database_attribute_tags_raw_before_review_gate"] = as_list(parsed.get("database_attribute_tags"))
    parsed["attribute_predictions_raw_before_review_gate"] = raw_candidates
    parsed["attribute_tag_id_set_raw_before_review_gate"] = [x.get("tag_id") for x in raw_candidates if x.get("tag_id")]
    parsed["database_attribute_tags"] = accepted_tags
    parsed["attribute_predictions"] = accepted_predictions
    parsed["attribute_tag_id_set"] = [x.get("tag_id") for x in accepted_tags if x.get("tag_id")]
    parsed["rejected_attribute_tags"] = rejected
    parsed["attribute_confidence_gate"] = {
        "enabled": True,
        "threshold": ATTRIBUTE_CONFIDENCE_THRESHOLD,
        "comparison": "confidence >= threshold",
        "reject_missing_confidence": REJECT_MISSING_ATTRIBUTE_CONFIDENCE,
        "candidate_count": len(raw_candidates),
        "accepted_count": len(accepted_tags),
        "rejected_count": len(rejected),
        "accepted_attribute_tag_id_set": parsed["attribute_tag_id_set"],
    }
    return parsed, parsed["attribute_confidence_gate"]

def build_embedding_aux_text(parsed, region, review_status, review_reasons):
    subject_type = parsed.get("subject_type", "")
    primary_object_name = parsed.get("primary_object_name", "")
    primary_label = parsed.get("primary_label", "")
    candidate_names_en = as_list(parsed.get("candidate_names_en"))
    candidate_names_cn = as_list(parsed.get("candidate_names_cn"))
    candidate_object_names = as_list(parsed.get("candidate_object_names"))
    possible_scene_names = as_list(parsed.get("possible_scene_names"))
    object_taxonomy_hypothesis = parsed.get("object_taxonomy_hypothesis") if isinstance(parsed.get("object_taxonomy_hypothesis"), dict) else {}
    object_taxonomy_database_hint = parsed.get("object_taxonomy_database_hint") if isinstance(parsed.get("object_taxonomy_database_hint"), dict) else {}
    database_attribute_tags = parsed.get("database_attribute_tags") if isinstance(parsed.get("database_attribute_tags"), list) else []
    attribute_tag_id_set = as_list(parsed.get("attribute_tag_id_set"))

    visual_description = parsed.get("visual_description", "")
    observed_attributes = parsed.get("observed_attributes") if isinstance(parsed.get("observed_attributes"), dict) else {}
    inferred_attributes = parsed.get("inferred_attributes") if isinstance(parsed.get("inferred_attributes"), dict) else {}

    shape_attributes = as_list(parsed.get("shape_attributes"))
    color_attributes = as_list(parsed.get("color_attributes"))
    material_guess = as_list(parsed.get("material_guess"))
    functional_category = parsed.get("functional_category", "")
    robotic_affordance = as_list(parsed.get("robotic_affordance"))
    negative_labels = as_list(parsed.get("negative_labels"))

    parts = [
        f"subject_type: {subject_type}",
        f"primary_object_name: {primary_object_name}",
        f"primary_label: {primary_label}",
        f"candidate_object_names: {list_to_text(candidate_object_names)}",
        f"candidate_names_en: {list_to_text(candidate_names_en)}",
        f"candidate_names_cn: {list_to_text(candidate_names_cn)}",
        f"possible_scene_names: {list_to_text(possible_scene_names)}",
        f"object_taxonomy_hypothesis: {json.dumps(object_taxonomy_hypothesis, ensure_ascii=False)}",
        f"object_taxonomy_database_hint: {json.dumps(object_taxonomy_database_hint, ensure_ascii=False)}",
        f"database_attribute_tags: {json.dumps(database_attribute_tags, ensure_ascii=False)}",
        f"attribute_tag_id_set: {list_to_text(attribute_tag_id_set)}",
        f"visual_description: {visual_description}",
        f"observed_attributes: {dict_list_text(observed_attributes)}",
        f"inferred_attributes: {dict_list_text(inferred_attributes)}",
        f"shape_attributes: {list_to_text(shape_attributes)}",
        f"color_attributes: {list_to_text(color_attributes)}",
        f"material_guess: {list_to_text(material_guess)}",
        f"functional_category: {functional_category}",
        f"robotic_affordance: {list_to_text(robotic_affordance)}",
        f"negative_labels: {list_to_text(negative_labels)}",
        f"geometry: bbox_width={region.get('bbox_width')}, bbox_height={region.get('bbox_height')}, bbox_area={region.get('bbox_area')}, mask_area_pixels={region.get('mask_area_pixels')}",
        f"review_status: {review_status}",
        f"review_reasons: {', '.join(review_reasons)}",
    ]

    return "\n".join([p for p in parts if p and not p.endswith(": ")])


def review_one(vlm_obj, region, label_counts):
    reasons = []

    if not vlm_obj.get("json_parse_ok"):
        return "reject_or_retry", ["json_parse_failed"], None

    parsed = vlm_obj.get("parsed") or {}

    primary_label = norm_label(parsed.get("primary_label"))
    primary_object_name = norm_label(parsed.get("primary_object_name"))
    subject_type = norm_label(parsed.get("subject_type"))
    confidence = parsed.get("confidence")
    quality_flags = [norm_label(x) for x in as_list(parsed.get("quality_flags"))]

    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.0
        reasons.append("missing_or_invalid_confidence")

    if subject_type not in VALID_SUBJECT_TYPES:
        reasons.append("invalid_subject_type")

    if not primary_label and not primary_object_name:
        reasons.append("empty_primary_label")
    elif primary_label in BAD_LABELS and (not primary_object_name or primary_object_name in BAD_LABELS):
        reasons.append("generic_or_unknown_primary_label")

    if confidence < MIN_CONFIDENCE_REVIEW:
        reasons.append("very_low_vlm_confidence")
    elif confidence < MIN_CONFIDENCE_APPROVE:
        reasons.append("low_vlm_confidence")

    hit_quality = sorted(set(quality_flags) & LOW_QUALITY_FLAGS)
    for q in hit_quality:
        reasons.append(f"quality_flag:{q}")

    candidate_names_en = as_list(parsed.get("candidate_names_en"))
    candidate_names_cn = as_list(parsed.get("candidate_names_cn"))
    candidate_object_names = as_list(parsed.get("candidate_object_names"))

    if len(candidate_names_en) == 0 and len(candidate_names_cn) == 0 and len(candidate_object_names) == 0:
        reasons.append("empty_candidate_names")

    bbox_area = float(region.get("bbox_area") or 0.0)
    mask_area_pixels = int(region.get("mask_area_pixels") or 0)

    if bbox_area < 400:
        reasons.append("very_small_bbox")
    elif bbox_area < 900:
        reasons.append("small_bbox")

    if mask_area_pixels < 100:
        reasons.append("very_small_mask")
    elif mask_area_pixels < 250:
        reasons.append("small_mask")

    if label_counts[primary_label] > 1 and primary_label:
        reasons.append("duplicate_primary_label_in_same_image")

    if any(r in reasons for r in ["json_parse_failed", "empty_primary_label", "generic_or_unknown_primary_label", "very_low_vlm_confidence"]):
        status = "reject_or_retry"
    elif reasons:
        status = "needs_review"
    else:
        status = "approved"

    embedding_aux_text = None
    if status in {"approved", "needs_review"}:
        embedding_aux_text = build_embedding_aux_text(parsed, region, status, reasons)

    return status, reasons, embedding_aux_text


def main():
    rows = read_jsonl(BATCH_MANIFEST)

    attr_db = load_attribute_db()
    print("========== 03 Review Gate regions V1 ==========")
    print(f"tag_category_json={TAG_CATEGORY_JSON}")
    print(f"attribute_leaf_completion={ENABLE_ATTRIBUTE_LEAF_COMPLETION}")
    print(f"attribute_confidence_threshold={ATTRIBUTE_CONFIDENCE_THRESHOLD}")
    print(f"reject_missing_attribute_confidence={REJECT_MISSING_ATTRIBUTE_CONFIDENCE}")
    print(f"require_stage02b_confidence_file={REQUIRE_STAGE02B_CONFIDENCE_FILE}")
    print(f"keep_attribute_parent_ids={KEEP_ATTRIBUTE_PARENT_IDS}")
    print(f"attribute_records_loaded={len(attr_db['by_id'])}")
    print(f"attribute_leaf_count={len(attr_db['leaves'])}")
    print()

    total = 0
    counts = Counter()
    stage02b_status_counts = Counter()
    image_summaries = []

    for row in rows:
        image_id = row["image_id"]
        target_manifest_path = Path(row["target_region_dir"]) / "target_region_manifest.json"
        vlm_summary_path = Path(row["vlm_output_dir"]) / "vlm_semantic_regions_summary_v1.json"
        review_dir = Path(row["review_gate_dir"])
        review_dir.mkdir(parents=True, exist_ok=True)

        target_manifest = json.loads(target_manifest_path.read_text(encoding="utf-8"))
        vlm_summary = json.loads(vlm_summary_path.read_text(encoding="utf-8"))

        regions_by_id = {r["region_id"]: r for r in target_manifest.get("regions", [])}

        parsed_labels = []
        loaded_vlm = {}
        region_output_by_id = {}

        for item in vlm_summary.get("region_outputs", []):
            region_id = item["region_id"]
            region_output_by_id[region_id] = item
            p = Path(item["output_json"])
            obj = json.loads(p.read_text(encoding="utf-8"))
            loaded_vlm[region_id] = obj
            parsed = obj.get("parsed") or {}
            parsed_labels.append(norm_label(parsed.get("primary_label")))

        label_counts = Counter([x for x in parsed_labels if x])

        region_reviews = []
        approved_for_embedding = []

        for region_id, vlm_obj in loaded_vlm.items():
            total += 1
            region = regions_by_id.get(region_id, {})

            parsed = vlm_obj.get("parsed") or {}

            # 02A is authoritative for attribute membership; 02B supplies independent scores.
            # 03 merges both sources and is the only stage that applies the final threshold.
            parsed, attr_confidence_source_debug = merge_stage02a_attributes_with_stage02b_confidence(
                parsed=parsed,
                row=row,
                region_id=region_id,
                attr_db=attr_db,
            )
            stage02b_status_counts[attr_confidence_source_debug.get("status") or "unknown"] += 1

            parsed, physical_props_debug = merge_stage02b_physical_properties(
                parsed=parsed, row=row, region_id=region_id,
            )

            # Legacy 03 attribute completion is disabled by default. It may be enabled only for
            # diagnostics, but final output still has to pass the confidence gate below.
            parsed, attr_completion_debug = complete_attribute_tags(parsed, vlm_obj, attr_db)
            parsed, attr_gate_debug = apply_attribute_confidence_gate(parsed, attr_db)

            # Review a copy containing the gated attributes. Do not overwrite the stage-02 JSON;
            # this keeps stage outputs reproducible and prevents repeated 03 runs from polluting 02.
            reviewed_vlm_obj = dict(vlm_obj)
            reviewed_vlm_obj["parsed"] = parsed
            reviewed_vlm_obj["attribute_review_updated_by_03"] = True
            source_vlm_json = region_output_by_id.get(region_id, {}).get("output_json")

            status, reasons, embedding_aux_text = review_one(reviewed_vlm_obj, region, label_counts)
            counts[status] += 1

            review = {
                "image_id": image_id,
                "region_id": region_id,
                "review_status": status,
                "review_reasons": reasons,
                "do_not_write_to_milvus_yet": True,
                "is_embedding_candidate": status in {"approved", "needs_review"},
                "embedding_aux_text": embedding_aux_text,

                "subject_type": parsed.get("subject_type"),
                "primary_object_name": parsed.get("primary_object_name"),
                "candidate_object_names": parsed.get("candidate_object_names", []),
                "possible_scene_names": parsed.get("possible_scene_names", []),
                "object_taxonomy_hypothesis": parsed.get("object_taxonomy_hypothesis", {}),
                "object_taxonomy_database_hint": parsed.get("object_taxonomy_database_hint", {}),
                "attribute_review_applied": True,
                "attribute_confidence_source": attr_confidence_source_debug,
                "parsed_after_review": parsed,
                "database_attribute_tags": parsed.get("database_attribute_tags", []),
                "attribute_predictions": parsed.get("attribute_predictions", []),
                "attribute_tag_id_set": parsed.get("attribute_tag_id_set", []),
                "attribute_tag_id_set_raw_before_review_gate": parsed.get("attribute_tag_id_set_raw_before_review_gate", []),
                "rejected_attribute_tags": parsed.get("rejected_attribute_tags", []),
                "attribute_confidence_gate": attr_gate_debug,
                "attribute_completion_debug": attr_completion_debug,
                "physical_properties": parsed.get("physical_properties"),
                "physical_properties_source": parsed.get("physical_properties_source", {}),
                "discarded_freeform_attributes": parsed.get("discarded_freeform_attributes", []),
                "observed_attributes": parsed.get("observed_attributes", {}),
                "inferred_attributes": parsed.get("inferred_attributes", {}),

                "primary_label": parsed.get("primary_label"),
                "candidate_names_en": parsed.get("candidate_names_en", []),
                "candidate_names_cn": parsed.get("candidate_names_cn", []),
                "visual_description": parsed.get("visual_description"),
                "shape_attributes": parsed.get("shape_attributes", []),
                "color_attributes": parsed.get("color_attributes", []),
                "material_guess": parsed.get("material_guess", []),
                "functional_category": parsed.get("functional_category"),
                "robotic_affordance": parsed.get("robotic_affordance", []),
                "negative_labels": parsed.get("negative_labels", []),
                "vlm_confidence": parsed.get("confidence"),
                "quality_flags": parsed.get("quality_flags", []),
                "source_vlm_json": source_vlm_json,
                "target_region": region,
                "physical_properties": parsed.get("physical_properties"),
                "physical_properties_source": parsed.get("physical_properties_source", {}),
                "note": "03 reviews the object result, filters OBJECT_ATTRIBUTE predictions by per-attribute confidence, preserves the original stage-02 JSON, and prepares embedding text.",
            }

            out_path = review_dir / f"{region_id}_review_gate_v1.json"
            out_path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")

            item = {
                "region_id": region_id,
                "review_json": str(out_path),
                "review_status": status,
                "review_reasons": reasons,
                "subject_type": parsed.get("subject_type"),
                "primary_object_name": parsed.get("primary_object_name"),
                "primary_label": parsed.get("primary_label"),
                "vlm_confidence": parsed.get("confidence"),
                "is_embedding_candidate": review["is_embedding_candidate"],
                "attribute_review_applied": True,
                "attribute_confidence_source": attr_confidence_source_debug,
                "database_attribute_tags": parsed.get("database_attribute_tags", []),
                "attribute_predictions": parsed.get("attribute_predictions", []),
                "attribute_tag_id_set": parsed.get("attribute_tag_id_set", []),
                "rejected_attribute_tags": parsed.get("rejected_attribute_tags", []),
                "attribute_confidence_gate": attr_gate_debug,
                "attribute_completion_debug": attr_completion_debug,
            }
            region_reviews.append(item)

            if review["is_embedding_candidate"]:
                approved_for_embedding.append(item)

        image_summary = {
            "image_id": image_id,
            "target_region_manifest": str(target_manifest_path),
            "vlm_summary": str(vlm_summary_path),
            "num_regions_reviewed": len(region_reviews),
            "status_counts": dict(Counter(x["review_status"] for x in region_reviews)),
            "approved_or_review_for_embedding_count": len(approved_for_embedding),
            "stage02b_status_counts": dict(Counter(
                (x.get("attribute_confidence_source") or {}).get("status") or "unknown"
                for x in region_reviews
            )),
            "region_reviews": region_reviews,
            "do_not_write_to_milvus_yet": True,
        }

        summary_path = review_dir / "review_gate_regions_summary_v1.json"
        summary_path.write_text(json.dumps(image_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        image_summaries.append(image_summary)

    report = {
        "stage": "03_review_gate_regions_batch_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "tag_category_json": str(TAG_CATEGORY_JSON),
        "attribute_leaf_completion": ENABLE_ATTRIBUTE_LEAF_COMPLETION,
        "attribute_confidence_threshold": ATTRIBUTE_CONFIDENCE_THRESHOLD,
        "reject_missing_attribute_confidence": REJECT_MISSING_ATTRIBUTE_CONFIDENCE,
        "require_stage02b_confidence_file": REQUIRE_STAGE02B_CONFIDENCE_FILE,
        "keep_attribute_parent_ids": KEEP_ATTRIBUTE_PARENT_IDS,
        "stage02b_status_counts": dict(stage02b_status_counts),
        "total_regions_reviewed": total,
        "status_counts": dict(counts),
        "image_summaries": image_summaries,
        "do_not_write_to_milvus_yet": True,
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("========== 03 Review Gate regions V1 ==========")
    print(json.dumps({
        "total_regions_reviewed": total,
        "status_counts": dict(counts),
        "stage02b_status_counts": dict(stage02b_status_counts),
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
