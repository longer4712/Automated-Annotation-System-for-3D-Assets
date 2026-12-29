from pathlib import Path
import os
import json
import re
import time
import traceback
import subprocess
from difflib import SequenceMatcher
from collections import defaultdict

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
MODEL_DIR = Path(os.environ.get("QWEN3_VL_MODEL_DIR", "/home/frontop/models/Qwen3-VL-8B-Instruct"))
LOG_DIR = BASE / "logs"
REPORT = LOG_DIR / "02_vlm_semantic_regions_report_v1.json"

TAG_INDEX_DIR = BASE / "tag_index"
OBJECT_NODES_JSONL = Path(os.environ.get("OBJECT_TAG_NODES_JSONL", str(TAG_INDEX_DIR / "tag_tree_nodes_v1.jsonl")))
ENABLE_OBJECT_TAXONOMY_HINT = os.environ.get("ENABLE_02_OBJECT_TAXONOMY_HINT", "1") == "1"
OBJECT_HINT_TOPK = int(os.environ.get("OBJECT_HINT_TOPK", "5"))
OBJECT_HINT_MAX_LEVEL = int(os.environ.get("OBJECT_HINT_MAX_LEVEL", "3"))
PROVISIONAL_LLM_WEIGHT = float(os.environ.get("PROVISIONAL_LLM_WEIGHT", "0.6"))
PROVISIONAL_DB_WEIGHT = float(os.environ.get("PROVISIONAL_DB_WEIGHT", "0.4"))
PROVISIONAL_MATCH_THRESHOLD = float(os.environ.get("PROVISIONAL_MATCH_THRESHOLD", "0.70"))
PROVISIONAL_REVIEW_THRESHOLD = float(os.environ.get("PROVISIONAL_REVIEW_THRESHOLD", "0.50"))

# Attribute extraction policy:
# 02 may keep visual descriptions, but attribute tags must come from company database only.
# By default we only allow OBJECT_ATTRIBUTE nodes; attributes are never auto-created.
ATTRIBUTE_CATEGORIES = {
    x.strip().upper()
    for x in os.environ.get("ATTRIBUTE_CATEGORIES", "OBJECT_ATTRIBUTE").split(",")
    if x.strip()
}
MAX_ATTRIBUTE_PROMPT_CHARS = int(
    os.environ.get("MAX_ATTRIBUTE_PROMPT_CHARS", "15000")
)
ATTRIBUTE_ALLOWED_LEVELS = set(
    int(x)
    for x in os.environ.get("ATTRIBUTE_ALLOWED_LEVELS", "3,4").split(",")
    if x.strip()
)
MAX_ATTRIBUTE_SELECTIONS = int(
    os.environ.get("MAX_ATTRIBUTE_SELECTIONS", "6")
)

# 02A attribute candidates now come from a separate governed Milvus collection.
ATTRIBUTE_MILVUS_HOST = os.environ.get("ATTRIBUTE_MILVUS_HOST", "127.0.0.1")
ATTRIBUTE_MILVUS_PORT = os.environ.get("ATTRIBUTE_MILVUS_PORT", "19530")
ATTRIBUTE_MILVUS_COLLECTION = os.environ.get(
    "ATTRIBUTE_MILVUS_COLLECTION",
    "tag_category_attribute_selectable_v1",
)
ATTRIBUTE_MILVUS_PYTHON = Path(
    os.environ.get(
        "ATTRIBUTE_MILVUS_PYTHON",
        "/home/frontop/miniconda3/envs/milvus_env/bin/python",
    )
)
ATTRIBUTE_MILVUS_QUERY_TIMEOUT = float(
    os.environ.get("ATTRIBUTE_MILVUS_QUERY_TIMEOUT", "30")
)
EXPECTED_SELECTABLE_ATTRIBUTE_COUNT = int(
    os.environ.get("EXPECTED_SELECTABLE_ATTRIBUTE_COUNT", "274")
)
ATTRIBUTE_MILVUS_CACHE_JSON = Path(
    os.environ.get(
        "ATTRIBUTE_MILVUS_CACHE_JSON",
        str(LOG_DIR / "02a_selectable_attribute_collection_cache_v1.json"),
    )
)
ALLOW_ATTRIBUTE_CACHE_FALLBACK = (
    os.environ.get("ALLOW_ATTRIBUTE_CACHE_FALLBACK", "0") == "1"
)

MAX_VLM_REGIONS = int(os.environ.get("MAX_VLM_REGIONS", "5"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1024"))
MAX_OBJECT_NAME_CANDIDATES = int(os.environ.get("MAX_OBJECT_NAME_CANDIDATES", "4"))

SYSTEM_TEXT = (
    "You are a visual semantic understanding assistant for robotics and external 3D asset metadata generation. "
    "Identify the concrete object and propose exactly four object-name candidates from specific to broad. "
    "Do not predict taxonomy levels or company object tag ids. "
    "Return compact valid JSON only. Do not include markdown fences. "
    "Do not use a pure geometry word such as sphere, tube, round base, long strip, cuboid, or generic object as the object name when a semantic object name is possible. "
    "Do not output free-form attributes, scene tags, action tags, or long explanations. "
    "For attributes, output only existing attribute tag ids from the supplied database list."
)

SUBJECT_TYPES = {"scene", "area", "object", "part", "unknown"}


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json(text: str):
    if text is None:
        raise ValueError("empty output")
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return json.loads(s[start:end + 1])
    raise ValueError("no JSON object found")


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def dedup_keep_order(xs):
    seen = set()
    out = []
    for x in xs:
        sx = str(x).strip()
        if sx and sx not in seen:
            seen.add(sx)
            out.append(sx)
    return out


def to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def clamp01(x):
    return max(0.0, min(1.0, to_float(x, 0.0)))


GEOMETRY_ONLY_NAMES = {
    "球体", "圆球", "管状物", "圆柱体", "圆形底座", "圆形平台", "长条",
    "金属长条", "黄色长条形物体", "长方体", "立方体", "几何体", "物体",
    "物品", "对象", "object", "item", "thing", "sphere", "tube", "cylinder",
    "round base", "platform", "strip", "cuboid", "unknown",
}


def normalize_model_filename_hint(image_path):
    """Turn an image/model filename into weak semantic evidence for the VLM.

    The filename is never treated as a formal tag. It is only auxiliary evidence when
    the rendered image is semantically ambiguous (for example marble/candle/paint tube).
    """
    name = Path(str(image_path or "")).name
    lower = name.lower()
    for suffix in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        if lower.endswith(suffix):
            name = name[:-len(suffix)]
            lower = name.lower()
            break
    for suffix in [".usd", ".usda", ".usdc", ".urdf", ".glb", ".gltf", ".obj", ".ply"]:
        if lower.endswith(suffix):
            name = name[:-len(suffix)]
            break
    text = re.sub(r"[_\-\.]+", " ", name)
    text = re.sub(r"\b(?:sm|sk|mesh|asset)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b[a-z]\d{1,3}\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_object_name_candidates(parsed):
    """Normalize the new four-name object proposal contract.

    No taxonomy level is generated here. Compatibility fields are derived from the
    ordered candidates so old stages can continue reading primary_object_name and
    candidate_object_names.
    """
    raw = as_list(parsed.get("object_name_candidates"))
    candidates = []
    seen = set()

    for idx, item in enumerate(raw, start=1):
        if isinstance(item, dict):
            name_cn = str(item.get("name_cn") or item.get("candidate_name_cn") or item.get("name") or "").strip()
            name_en = str(item.get("name_en") or item.get("candidate_name_en") or "").strip()
            evidence = str(item.get("evidence") or item.get("reason") or "").strip()
            rank = item.get("specificity_rank", idx)
        else:
            text = str(item or "").strip()
            name_cn = text if re.search(r"[\u4e00-\u9fff]", text) else ""
            name_en = "" if name_cn else text
            evidence = ""
            rank = idx
        key = (name_cn.lower(), name_en.lower())
        if not any(key) or key in seen:
            continue
        seen.add(key)
        try:
            rank = int(rank)
        except Exception:
            rank = idx
        display = name_cn or name_en
        candidates.append({
            "name_cn": name_cn,
            "name_en": name_en,
            "specificity_rank": rank,
            "evidence": evidence[:80],
            "geometry_only_warning": display.strip().lower() in GEOMETRY_ONLY_NAMES,
        })

    # Backward-compatible fallback if the model omitted the new structured list.
    if not candidates:
        legacy = []
        legacy.extend(as_list(parsed.get("candidate_names_cn")))
        legacy.extend(as_list(parsed.get("candidate_names_en")))
        legacy.extend(as_list(parsed.get("candidate_object_names")))
        primary = parsed.get("primary_object_name") or parsed.get("primary_label")
        if primary:
            legacy.insert(0, primary)
        for text in legacy:
            text = str(text or "").strip()
            if not text:
                continue
            cn = text if re.search(r"[\u4e00-\u9fff]", text) else ""
            en = "" if cn else text
            key = (cn.lower(), en.lower())
            if key in seen:
                continue
            seen.add(key)
            candidates.append({
                "name_cn": cn,
                "name_en": en,
                "specificity_rank": len(candidates) + 1,
                "evidence": "legacy field fallback",
                "geometry_only_warning": text.lower() in GEOMETRY_ONLY_NAMES,
            })

    candidates = candidates[:MAX_OBJECT_NAME_CANDIDATES]
    for idx, item in enumerate(candidates, start=1):
        item["specificity_rank"] = idx

    parsed["object_name_candidates"] = candidates
    parsed["object_candidate_count"] = len(candidates)
    parsed["object_candidate_count_valid"] = len(candidates) == MAX_OBJECT_NAME_CANDIDATES

    first = candidates[0] if candidates else {"name_cn": "", "name_en": ""}
    parsed["primary_object_name"] = first.get("name_cn") or first.get("name_en") or "unknown"
    parsed["primary_label"] = first.get("name_en") or first.get("name_cn") or "unknown"
    parsed["candidate_names_cn"] = [x["name_cn"] for x in candidates if x.get("name_cn")]
    parsed["candidate_names_en"] = [x["name_en"] for x in candidates if x.get("name_en")]
    parsed["candidate_object_names"] = dedup_keep_order([
        y for x in candidates for y in [x.get("name_cn"), x.get("name_en")] if y
    ])
    return parsed


def normalize_level_obj(obj):
    if not isinstance(obj, dict):
        obj = {"predicted_name_cn": str(obj).strip()} if obj else {}
    name_cn = str(obj.get("predicted_name_cn") or obj.get("name_cn") or obj.get("name") or "").strip()
    name_en = str(obj.get("predicted_name_en") or obj.get("name_en") or "").strip()
    score = clamp01(obj.get("llm_semantic_score", obj.get("confidence", 0.0)))
    return {
        "predicted_name_cn": name_cn,
        "predicted_name_en": name_en,
        "llm_semantic_score": score,
        "reason": str(obj.get("reason") or "").strip(),
    }


def normalize_taxonomy_hypothesis(parsed):
    hyp = parsed.get("object_taxonomy_hypothesis")
    if not isinstance(hyp, dict):
        hyp = {}

    # Important fallback:
    # Some Qwen outputs copy the JSON template score 0.0 even when the object name is correct.
    # If a hierarchy level has a predicted name but score <= 0, use the region confidence;
    # if confidence is also missing/zero but the object name is useful, use a conservative 0.85.
    base_conf = clamp01(parsed.get("confidence", 0.0))
    primary_name = str(parsed.get("primary_object_name") or parsed.get("primary_label") or "").strip().lower()
    if base_conf <= 0 and primary_name and primary_name not in {"unknown", "object", "item", "thing", "none", "n/a"}:
        base_conf = 0.85

    out = {}
    for i in range(1, 4):
        key = f"level_{i}"
        lv = normalize_level_obj(hyp.get(key))
        if (lv.get("predicted_name_cn") or lv.get("predicted_name_en")) and float(lv.get("llm_semantic_score") or 0.0) <= 0:
            lv["llm_semantic_score"] = base_conf
            if not lv.get("reason"):
                lv["reason"] = "score fallback from region confidence"
        out[key] = lv

    # Make level_3 concrete object by default.
    if not out["level_3"]["predicted_name_cn"]:
        out["level_3"]["predicted_name_cn"] = str(parsed.get("primary_object_name") or "").strip()
        out["level_3"]["llm_semantic_score"] = base_conf
        out["level_3"]["reason"] = "fallback to primary_object_name"
    return out



def to_str_id(x):
    if x is None or x == "":
        return None
    if isinstance(x, dict) and "$numberLong" in x:
        return str(x["$numberLong"])
    return str(x).strip()


def split_path_ids(path_value):
    if not path_value:
        return []
    return [p for p in str(path_value).strip().split("/") if p]


def clean_name(x):
    return str(x or "").strip()


MILVUS_ATTRIBUTE_EXPORT_CODE = r"""
import json
import os
import sys
from pathlib import Path

from pymilvus import Collection, connections, utility

host = sys.argv[1]
port = sys.argv[2]
collection_name = sys.argv[3]
output_path = Path(sys.argv[4])
allowed_levels = json.loads(sys.argv[5])
timeout = float(sys.argv[6])

for key in [
    "http_proxy", "https_proxy", "all_proxy",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
]:
    os.environ.pop(key, None)
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"

connections.connect(
    alias="default",
    host=host,
    port=port,
    timeout=timeout,
)

if not utility.has_collection(collection_name):
    raise RuntimeError(
        f"Milvus attribute collection not found: {collection_name}"
    )

collection = Collection(collection_name, using="default")
collection.load()

expr = 'category == "OBJECT_ATTRIBUTE"'
if allowed_levels:
    expr += " and level in [" + ",".join(str(int(x)) for x in allowed_levels) + "]"

rows = collection.query(
    expr=expr,
    output_fields=[
        "tag_id",
        "category",
        "level",
        "name_cn",
        "name_en",
        "parent_id",
        "path",
        "path_cn",
        "path_en",
    ],
    limit=16384,
    consistency_level="Strong",
    timeout=timeout,
)

rows.sort(
    key=lambda x: (
        int(x.get("level") or 999),
        str(x.get("path_cn") or ""),
        str(x.get("name_cn") or x.get("name_en") or ""),
    )
)

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    json.dumps(
        {
            "collection": collection_name,
            "entity_count": int(collection.num_entities),
            "query_expr": expr,
            "rows": rows,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
"""


def split_display_path(path_value):
    text = str(path_value or "").strip()
    if not text:
        return []
    if ">" in text:
        return [x.strip() for x in text.split(">") if x.strip()]
    if "/" in text:
        return [x.strip() for x in text.split("/") if x.strip()]
    return [text]


def export_selectable_attributes_from_milvus():
    if not ATTRIBUTE_MILVUS_PYTHON.exists():
        raise FileNotFoundError(
            f"milvus_env python not found: {ATTRIBUTE_MILVUS_PYTHON}"
        )

    ATTRIBUTE_MILVUS_CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(ATTRIBUTE_MILVUS_PYTHON),
        "-c",
        MILVUS_ATTRIBUTE_EXPORT_CODE,
        ATTRIBUTE_MILVUS_HOST,
        str(ATTRIBUTE_MILVUS_PORT),
        ATTRIBUTE_MILVUS_COLLECTION,
        str(ATTRIBUTE_MILVUS_CACHE_JSON),
        json.dumps(sorted(ATTRIBUTE_ALLOWED_LEVELS)),
        str(ATTRIBUTE_MILVUS_QUERY_TIMEOUT),
    ]

    env = os.environ.copy()
    for key in [
        "http_proxy", "https_proxy", "all_proxy",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    ]:
        env.pop(key, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=ATTRIBUTE_MILVUS_QUERY_TIMEOUT + 15,
            env=env,
        )
    except Exception:
        if ALLOW_ATTRIBUTE_CACHE_FALLBACK and ATTRIBUTE_MILVUS_CACHE_JSON.exists():
            return json.loads(
                ATTRIBUTE_MILVUS_CACHE_JSON.read_text(encoding="utf-8")
            )
        raise

    if proc.returncode != 0:
        if ALLOW_ATTRIBUTE_CACHE_FALLBACK and ATTRIBUTE_MILVUS_CACHE_JSON.exists():
            return json.loads(
                ATTRIBUTE_MILVUS_CACHE_JSON.read_text(encoding="utf-8")
            )
        raise RuntimeError(
            "Milvus selectable-attribute query failed.\n"
            f"command={' '.join(cmd[:2])} ...\n"
            f"output:\n{proc.stdout}"
        )

    if not ATTRIBUTE_MILVUS_CACHE_JSON.exists():
        raise RuntimeError(
            "Milvus query returned successfully but did not create cache JSON: "
            f"{ATTRIBUTE_MILVUS_CACHE_JSON}"
        )

    return json.loads(
        ATTRIBUTE_MILVUS_CACHE_JSON.read_text(encoding="utf-8")
    )


def load_database_attribute_nodes():
    """Load only governed selectable attributes from the new Milvus collection.

    The full tag_category_vector_v1 collection is never queried here.
    02A queries tag_category_attribute_selectable_v1 once at startup and exposes
    only those rows to Qwen. Excluded attributes therefore cannot occupy any of
    the six attribute-selection slots.
    """
    payload = export_selectable_attributes_from_milvus()
    records = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError("Milvus attribute query payload does not contain rows")

    nodes = []
    seen = set()

    for r in records:
        if not isinstance(r, dict):
            continue

        cat = str(r.get("category") or "").upper().strip()
        if cat not in ATTRIBUTE_CATEGORIES:
            continue

        raw_id = to_str_id(r.get("tag_id"))
        name_cn = clean_name(r.get("name_cn"))
        name_en = clean_name(r.get("name_en"))
        if not raw_id or raw_id in seen or not (name_cn or name_en):
            continue

        try:
            level = int(r.get("level") or -1)
        except Exception:
            level = -1
        if level not in ATTRIBUTE_ALLOWED_LEVELS:
            continue

        seen.add(raw_id)
        nodes.append({
            "tag_id": raw_id,
            "raw_id": raw_id,
            "name": name_cn or name_en,
            "name_cn": name_cn,
            "name_en": name_en,
            "category_raw": cat,
            "level": level,
            "path_raw_ids": split_path_ids(r.get("path")),
            "path": split_display_path(r.get("path_cn")),
            "path_en": split_display_path(r.get("path_en")),
            "parent_id": to_str_id(r.get("parent_id")),
        })

    nodes.sort(
        key=lambda x: (
            int(x.get("level") or 999),
            " > ".join(x.get("path") or []),
            x.get("name") or "",
        )
    )

    if (
        EXPECTED_SELECTABLE_ATTRIBUTE_COUNT > 0
        and len(nodes) != EXPECTED_SELECTABLE_ATTRIBUTE_COUNT
    ):
        raise RuntimeError(
            "selectable attribute count mismatch: "
            f"collection={ATTRIBUTE_MILVUS_COLLECTION}, "
            f"loaded={len(nodes)}, "
            f"expected={EXPECTED_SELECTABLE_ATTRIBUTE_COUNT}"
        )

    return nodes


def attribute_lookup_maps(attribute_nodes):
    by_id = {}
    by_name = {}
    for n in attribute_nodes:
        tid = str(n.get("tag_id") or n.get("raw_id") or "").strip()
        if tid:
            by_id[tid] = n
        for key in [n.get("name"), n.get("name_cn"), n.get("name_en")]:
            k = norm_text(key)
            if k:
                by_name[k] = n
    return by_id, by_name


def compact_attribute_node(n, confidence=None, evidence=""):
    return {
        "tag_id": str(n.get("tag_id") or n.get("raw_id")),
        "raw_id": str(n.get("raw_id") or n.get("tag_id")),
        "name": n.get("name"),
        "name_cn": n.get("name_cn"),
        "name_en": n.get("name_en"),
        "category_raw": n.get("category_raw"),
        "level": n.get("level"),
        "path_raw_ids": n.get("path_raw_ids", []),
        "path": n.get("path", []),
        "confidence": clamp01(confidence) if confidence is not None else None,
        "evidence": str(evidence or "").strip(),
    }


def normalize_database_attribute_tags(parsed, attribute_nodes):
    """Resolve VLM-selected attribute ids to existing OBJECT_ATTRIBUTE tags only.

    New policy for 02:
    - The VLM should only output attribute_tag_id_set, at most a few existing DB ids.
    - The VLM should NOT output free-form attributes or full database_attribute_tags objects.
    - This function validates ids and fills database_attribute_tags from tag_category.json.
    - All old/free-form attribute buckets are reset to harmless fixed values so they do not affect final export.
    """
    by_id, by_name = attribute_lookup_maps(attribute_nodes)
    selected = []
    seen = set()
    discarded = []

    raw_items = []
    # Preferred compact field: VLM outputs ids only.
    raw_items.extend(as_list(parsed.get("attribute_tag_id_set")))
    # Backward compatible: if old/database objects appear, validate them strictly.
    raw_items.extend(as_list(parsed.get("database_attribute_tags")))

    # Very defensive fallback for older outputs: exact database names only.
    observed = parsed.get("observed_attributes") if isinstance(parsed.get("observed_attributes"), dict) else {}
    inferred = parsed.get("inferred_attributes") if isinstance(parsed.get("inferred_attributes"), dict) else {}
    for container in [observed, inferred]:
        for _, vals in container.items():
            raw_items.extend(as_list(vals))
    for key in ["shape_attributes", "color_attributes", "material_guess", "robotic_affordance"]:
        raw_items.extend(as_list(parsed.get(key)))

    for item in raw_items:
        if isinstance(item, dict):
            tag_id = str(item.get("tag_id") or item.get("raw_id") or item.get("id") or "").strip()
            name = item.get("name_cn") or item.get("name_en") or item.get("name") or item.get("label")
            confidence = item.get("confidence")
            evidence = item.get("evidence") or item.get("reason") or ""
        else:
            sx = str(item or "").strip()
            # Important: a plain string may be a tag id.
            tag_id = sx if sx in by_id else ""
            name = "" if tag_id else sx
            confidence = None
            evidence = ""

        node = None
        if tag_id and tag_id in by_id:
            node = by_id[tag_id]
        elif norm_text(name) in by_name:
            node = by_name[norm_text(name)]

        if node:
            tid = str(node.get("tag_id") or node.get("raw_id"))
            if tid not in seen:
                seen.add(tid)
                # Keep confidence/evidence optional and short; names/paths come from DB.
                selected.append(compact_attribute_node(node, confidence=confidence, evidence=evidence))
        elif name:
            discarded.append(name)

    parsed["database_attribute_tags"] = selected
    parsed["attribute_tag_id_set"] = [x["tag_id"] for x in selected if x.get("tag_id")]
    parsed["discarded_freeform_attributes"] = dedup_keep_order(discarded)

    # Fixed harmless values for fields we no longer want the VLM to predict.
    parsed["observed_attributes"] = {}
    parsed["inferred_attributes"] = {}
    parsed["shape_attributes"] = []
    parsed["color_attributes"] = []
    parsed["material_guess"] = []
    parsed["robotic_affordance"] = []
    return parsed

def build_allowed_attribute_prompt_text(attribute_nodes):
    if not attribute_nodes:
        return "No company attribute tags loaded. Return database_attribute_tags as an empty list."
    lines = []
    for n in attribute_nodes:
        tid = n.get("tag_id") or n.get("raw_id")
        cn = n.get("name_cn") or ""
        en = n.get("name_en") or ""
        if cn or en:
            lines.append(f"{tid}|{cn}|{en}")
    text = "\n".join(lines)
    if len(text) > MAX_ATTRIBUTE_PROMPT_CHARS:
        text = text[:MAX_ATTRIBUTE_PROMPT_CHARS] + "\n...TRUNCATED_BY_MAX_ATTRIBUTE_PROMPT_CHARS"
    return text

PHYSICAL_PROPERTY_DEFAULTS = {
    "mass_kg": None,
    "density_kg_m3": None,
    "static_friction": None,
    "dynamic_friction": None,
    "restitution": None,
    "collider_type": None,
    "rigidbody_enabled": None,
    "stiffness_n_m": None,
    "linear_damping": None,
    "angular_damping": None,
}


def normalize_physical_properties(parsed):
    if not isinstance(parsed, dict):
        return parsed
    existing = parsed.get("physical_properties")
    if not isinstance(existing, dict):
        existing = {}
    for key, default in PHYSICAL_PROPERTY_DEFAULTS.items():
        existing[key] = default
    parsed["physical_properties"] = existing
    return parsed


def normalize_parsed(parsed, attribute_nodes=None):
    """Normalize 02A output while preserving the stable attribute contract."""
    if not isinstance(parsed, dict):
        return parsed

    subject_type = str(parsed.get("subject_type") or parsed.get("functional_category") or "unknown").strip().lower()
    if subject_type not in SUBJECT_TYPES:
        subject_type = "part" if subject_type == "structure" else "unknown"
    parsed["subject_type"] = subject_type

    parsed = normalize_object_name_candidates(parsed)

    try:
        parsed["confidence"] = float(parsed.get("confidence", 0.0))
    except Exception:
        parsed["confidence"] = 0.0
    if parsed["confidence"] <= 0 and parsed.get("primary_object_name") not in {"", "unknown"}:
        parsed["confidence"] = 0.85
    parsed["confidence"] = clamp01(parsed["confidence"])

    # Object hierarchy is intentionally not predicted in 02A v2.
    parsed["object_taxonomy_hypothesis"] = {}
    parsed["object_taxonomy_database_hint"] = {
        "status": "not_used_object_candidates_only",
        "note": "02A proposes object names only. 02C recalls/scores legal OBJECT tags; 08 selects the final tag and reconstructs its parent path.",
    }

    # Strict DB-only attributes; unchanged from the verified attribute pipeline.
    parsed = normalize_database_attribute_tags(parsed, attribute_nodes or [])

    parsed["possible_scene_names"] = []
    parsed["negative_labels"] = []
    parsed["functional_category"] = subject_type
    parsed["quality_flags"] = dedup_keep_order(as_list(parsed.get("quality_flags")))
    parsed = normalize_physical_properties(parsed)
    return parsed

def load_object_tag_nodes():
    if not ENABLE_OBJECT_TAXONOMY_HINT:
        return []
    if not OBJECT_NODES_JSONL.exists():
        return []
    nodes = read_jsonl(OBJECT_NODES_JSONL)
    # 07 v2 is OBJECT-only, but keep defensive filter for older indexes.
    object_nodes = []
    for n in nodes:
        cat = str(n.get("category_raw") or "").upper()
        if n.get("domain") == "object" or cat == "OBJECT":
            object_nodes.append(n)
    by_id = {n.get("node_id"): n for n in object_nodes if n.get("node_id")}
    kept_ids = set(by_id)
    for n in object_nodes:
        n["children"] = [c for c in as_list(n.get("children")) if c in kept_ids]
        if n.get("parent_id") not in kept_ids:
            n["parent_id"] = None
    return object_nodes


def make_children_map(nodes):
    children = defaultdict(list)
    by_id = {n["node_id"]: n for n in nodes if n.get("node_id")}
    for n in nodes:
        pid = n.get("parent_id")
        if pid and pid in by_id:
            children[pid].append(n["node_id"])
    return by_id, children


def root_ids(nodes):
    by_id = {n.get("node_id"): n for n in nodes}
    roots = [n["node_id"] for n in nodes if n.get("node_id") and not n.get("parent_id")]
    if roots:
        return roots
    depths = [int(n.get("depth") or 999) for n in nodes]
    if not depths:
        return []
    mind = min(depths)
    return [n["node_id"] for n in nodes if int(n.get("depth") or 999) == mind]


def norm_text(s):
    return re.sub(r"\s+", "", str(s or "").lower())


def string_similarity(a, b):
    a0 = norm_text(a)
    b0 = norm_text(b)
    if not a0 or not b0:
        return 0.0
    base = SequenceMatcher(None, a0, b0).ratio()
    if a0 in b0 or b0 in a0:
        base = max(base, 0.85 if min(len(a0), len(b0)) >= 2 else base)
    # Token overlap for English-like names.
    toks_a = set(re.findall(r"[a-z0-9]+", str(a).lower()))
    toks_b = set(re.findall(r"[a-z0-9]+", str(b).lower()))
    if toks_a and toks_b:
        inter = len(toks_a & toks_b)
        union = len(toks_a | toks_b)
        base = max(base, inter / max(1, union))
    return float(max(0.0, min(1.0, base)))


def node_name_texts(node):
    vals = [node.get("name"), node.get("name_cn"), node.get("name_en"), " > ".join(as_list(node.get("path")))]
    return [str(v).strip() for v in vals if str(v or "").strip()]


def rank_nodes_by_name_similarity(query_parts, candidate_ids, by_id, topk=5):
    query_parts = [str(x).strip() for x in query_parts if str(x or "").strip()]
    ranked = []
    for nid in candidate_ids:
        node = by_id.get(nid)
        if not node:
            continue
        best = 0.0
        for q in query_parts:
            for t in node_name_texts(node):
                best = max(best, string_similarity(q, t))
        ranked.append({
            "node_id": node.get("node_id"),
            "raw_id": node.get("raw_id"),
            "name": node.get("name"),
            "name_cn": node.get("name_cn"),
            "name_en": node.get("name_en"),
            "depth": node.get("depth"),
            "path": node.get("path", []),
            "category_raw": node.get("category_raw"),
            "database_name_similarity": round(best, 6),
            "children_count": len(as_list(node.get("children"))),
        })
    ranked.sort(key=lambda x: x["database_name_similarity"], reverse=True)
    return ranked[:topk]


def build_object_taxonomy_database_hint(parsed, object_nodes):
    if not ENABLE_OBJECT_TAXONOMY_HINT:
        return {"status": "disabled"}
    if not object_nodes:
        return {
            "status": "tag_index_missing_or_empty",
            "object_nodes_jsonl": str(OBJECT_NODES_JSONL),
            "note": "Run 07_build_tag_tree_index_v1.py first. 02 will still output the VLM hierarchy hypothesis.",
        }
    subject_type = parsed.get("subject_type")
    if subject_type not in {"object", "part"}:
        return {
            "status": "skipped_non_object_subject",
            "subject_type": subject_type,
            "note": "Only object/part regions are aligned to OBJECT taxonomy.",
        }

    by_id, children_map = make_children_map(object_nodes)
    current_ids = root_ids(object_nodes)
    hyp = parsed.get("object_taxonomy_hypothesis") or {}
    primary = parsed.get("primary_object_name") or parsed.get("primary_label") or ""
    candidates = as_list(parsed.get("candidate_object_names")) + as_list(parsed.get("candidate_names_cn")) + as_list(parsed.get("candidate_names_en"))

    levels = []
    matched_path = []
    matched_node_ids = []
    fail_level = None

    for level in range(1, OBJECT_HINT_MAX_LEVEL + 1):
        h = normalize_level_obj(hyp.get(f"level_{level}"))
        query_parts = [h.get("predicted_name_cn"), h.get("predicted_name_en")]
        if level == OBJECT_HINT_MAX_LEVEL:
            query_parts += [primary] + candidates
        elif not any(query_parts):
            query_parts += [primary] + candidates
        ranked = rank_nodes_by_name_similarity(query_parts, current_ids, by_id, topk=OBJECT_HINT_TOPK)
        best = ranked[0] if ranked else {}
        db_score = float(best.get("database_name_similarity") or 0.0)
        llm_score = float(h.get("llm_semantic_score") or parsed.get("confidence") or 0.0)
        provisional_final = PROVISIONAL_LLM_WEIGHT * llm_score + PROVISIONAL_DB_WEIGHT * db_score
        record = {
            "level": level,
            "predicted_name_cn": h.get("predicted_name_cn"),
            "predicted_name_en": h.get("predicted_name_en"),
            "llm_semantic_score": round(llm_score, 6),
            "selected_existing_node": best or None,
            "database_name_similarity": round(db_score, 6),
            "provisional_final_similarity": round(provisional_final, 6),
            "top_candidates": ranked,
            "reason": h.get("reason"),
        }
        levels.append(record)

        if not best:
            fail_level = level
            break
        if provisional_final < PROVISIONAL_REVIEW_THRESHOLD:
            fail_level = level
            break
        if provisional_final >= PROVISIONAL_MATCH_THRESHOLD:
            matched_path.append(best.get("name") or best.get("name_cn"))
            matched_node_ids.append(best.get("node_id"))
            child_ids = [c for c in as_list(by_id[best["node_id"]].get("children")) if c in by_id]
            if not child_ids:
                break
            current_ids = child_ids
        else:
            # Medium score: keep candidate but require later review in 08.
            fail_level = level
            break

    status = "matched_existing_path"
    suggested_new_level = None
    suggested_parent = None
    suggested_new_name = None
    if fail_level is not None:
        if fail_level <= 1:
            status = "manual_review_root_uncertain"
        elif fail_level == 2:
            status = "provisional_new_level_2_object_candidate"
            suggested_new_level = 2
            suggested_parent = levels[0].get("selected_existing_node") if levels else None
        else:
            status = "provisional_new_level_3_object_candidate"
            suggested_new_level = 3
            suggested_parent = levels[1].get("selected_existing_node") if len(levels) >= 2 else None
        h_fail = normalize_level_obj(hyp.get(f"level_{fail_level}"))
        suggested_new_name = h_fail.get("predicted_name_cn") or primary

    return {
        "status": status,
        "object_nodes_jsonl": str(OBJECT_NODES_JSONL),
        "alignment_scope": "OBJECT_only",
        "weights": {"llm_semantic_score": PROVISIONAL_LLM_WEIGHT, "database_name_similarity": PROVISIONAL_DB_WEIGHT},
        "thresholds": {"match": PROVISIONAL_MATCH_THRESHOLD, "review": PROVISIONAL_REVIEW_THRESHOLD},
        "matched_path": matched_path,
        "matched_node_ids": matched_node_ids,
        "levels": levels,
        "suggested_new_level": suggested_new_level,
        "suggested_parent_node": suggested_parent,
        "suggested_new_object_name": suggested_new_name,
        "note": "This is a lightweight database-name hint generated in 02 after visual prediction. 08 recomputes final object alignment with tag embeddings.",
    }


def build_prompt(region, attribute_prompt_text, source_image_path="", geometry=None):
    filename_hint = normalize_model_filename_hint(source_image_path)
    geometry_text = ""
    if geometry and geometry.get("status") == "ok":
        geo = geometry["geometry"]
        geometry_text = f"""
3D Model Geometry (from source model file via Trimesh, units in meters):
- length_x: {geo.get('length_x', 'unknown')}
- length_y: {geo.get('length_y', 'unknown')}
- length_z: {geo.get('length_z', 'unknown')}
- bbox_volume (m³): {geo.get('volume', 'unknown')}
"""
    else:
        geometry_text = """
3D Model Geometry: not available (model file missing or unsupported format)
"""

    return f"""
You will receive two images of the same single object:
1. A context crop.
2. A masked crop where the target object is isolated.

Weak filename evidence (auxiliary only, never a formal tag):
{filename_hint or "<none>"}

Geometry metadata:
- bbox_xyxy: {region.get("bbox_xyxy")}
- bbox_width: {region.get("bbox_width")}
- bbox_height: {region.get("bbox_height")}
- bbox_aspect_ratio: {region.get("bbox_aspect_ratio")}
- mask_area_pixels: {region.get("mask_area_pixels")}
- mask_area_ratio_in_image: {region.get("mask_area_ratio_in_image")}
- mask_area_ratio_in_bbox: {region.get("mask_area_ratio_in_bbox")}
{geometry_text}
Object-name task:
- Output exactly {MAX_OBJECT_NAME_CANDIDATES} object-name candidates ordered from most specific to broadest reliable fallback.
- Candidate 1 should be the best concrete object identity.
- Candidates must describe the semantic object, not only its geometry.
- Do not use pure geometry or generic placeholders such as 球体, 管状物, 圆形底座, 长条, 长方体, 物体, sphere, tube, platform, object when a semantic name is possible.
- The four candidates should form a sensible specificity chain, not four unrelated guesses.
- Filename evidence may help distinguish ambiguous objects, but must not be copied blindly.
- Do not output taxonomy levels, parent categories, company OBJECT tag ids, or paths.

Attribute task (unchanged verified policy):
- Output ONLY attribute_tag_id_set.
- Select at most {MAX_ATTRIBUTE_SELECTIONS} existing tag_id values from the allowed company database attribute tags below.
- The allowed list contains governed level-3/4 OBJECT_ATTRIBUTE nodes only.
- If no allowed attribute fits, return an empty list.
- database_attribute_tags must remain an empty list; Python fills it after parsing.

Allowed company database attribute tags, format tag_id|中文名|英文名:
{attribute_prompt_text}

Return valid JSON only:
{{
  "subject_type": "object/part/unknown",
  "object_name_candidates": [
    {{"name_cn": "最具体中文对象名", "name_en": "English name", "specificity_rank": 1, "evidence": "简短直接证据"}},
    {{"name_cn": "稍宽中文对象名", "name_en": "English name", "specificity_rank": 2, "evidence": "简短证据"}},
    {{"name_cn": "更宽中文对象名", "name_en": "English name", "specificity_rank": 3, "evidence": "简短证据"}},
    {{"name_cn": "可靠宽泛回退名", "name_en": "English name", "specificity_rank": 4, "evidence": "简短证据"}}
  ],
  "visual_description": "不超过50个中文字符",
  "attribute_tag_id_set": ["最多{MAX_ATTRIBUTE_SELECTIONS}个已有属性tag_id"],
  "database_attribute_tags": [],
  "discarded_freeform_attributes": [],
  "confidence": 0.85,
  "quality_flags": [],
  "physical_properties": {{
    "mass_kg": null,
    "density_kg_m3": null,
    "static_friction": null,
    "dynamic_friction": null,
    "restitution": null,
    "collider_type": null,
    "rigidbody_enabled": null,
    "stiffness_n_m": null,
    "linear_damping": null,
    "angular_damping": null
  }}
}}
""".strip()

def run_one_region(model, processor, image_id, region, vlm_dir: Path, object_nodes, attribute_nodes, attribute_prompt_text, source_image_path="", geometry=None):
    region_id = region["region_id"]
    context_path = Path(region["context_crop_path"])
    masked_path = Path(region["masked_crop_path"])
    if not context_path.exists():
        raise FileNotFoundError(f"missing context crop: {context_path}")
    if not masked_path.exists():
        raise FileNotFoundError(f"missing masked crop: {masked_path}")

    prompt = build_prompt(region, attribute_prompt_text, source_image_path, geometry)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_TEXT}]},
        {"role": "user", "content": [
            {"type": "image", "image": str(context_path)},
            {"type": "image", "image": str(masked_path)},
            {"type": "text", "text": prompt},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = inputs.to(device)

    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    generated_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    raw_output = processor.batch_decode(generated_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    parse_ok = True
    parse_error = None
    parsed = None
    try:
        parsed = normalize_parsed(extract_json(raw_output), attribute_nodes)
        if parsed is not None:
            parsed["model_filename_evidence"] = normalize_model_filename_hint(source_image_path)
    except Exception as e:
        parse_ok = False
        parse_error = repr(e)

    out = {
        "image_id": image_id,
        "region_id": region_id,
        "source_det_index": region.get("source_det_index"),
        "detector_metadata": {
            "detection_phrase_debug_only": region.get("detection_phrase"),
            "score": region.get("score"),
            "sam_score": region.get("sam_score"),
            "bbox_xyxy": region.get("bbox_xyxy"),
            "bbox_width": region.get("bbox_width"),
            "bbox_height": region.get("bbox_height"),
            "bbox_area": region.get("bbox_area"),
            "mask_area_pixels": region.get("mask_area_pixels"),
        },
        "context_image_path": str(context_path),
        "masked_image_path": str(masked_path),
        "model_dir": str(MODEL_DIR),
        "max_new_tokens": MAX_NEW_TOKENS,
        "raw_output": raw_output,
        "json_parse_ok": parse_ok,
        "parse_error": parse_error,
        "parsed": parsed,
        "note": (
            "02A proposes exactly four ordered object-name candidates and does not predict object hierarchy. "
            "The verified attribute selection policy is unchanged and uses only the governed Milvus selectable-attribute collection. "
            "02C recalls and validates legal OBJECT tags; 08 performs final weighted selection and reconstructs the real database parent path."
        ),
    }
    out_path = vlm_dir / f"{region_id}_vlm_semantic_v1.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path, out


def main():
    start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)

    print("========== 02 Qwen3-VL semantic regions V1 ==========")
    print(f"model_dir={MODEL_DIR}")
    print(f"rows={len(rows)}")
    print(f"max_vlm_regions={MAX_VLM_REGIONS}")
    print(f"max_new_tokens={MAX_NEW_TOKENS}")
    print(f"max_object_name_candidates={MAX_OBJECT_NAME_CANDIDATES}")
    print("object_taxonomy_prediction=disabled_in_02a")
    print(f"attribute_milvus={ATTRIBUTE_MILVUS_HOST}:{ATTRIBUTE_MILVUS_PORT}/{ATTRIBUTE_MILVUS_COLLECTION}")
    print(f"attribute_milvus_python={ATTRIBUTE_MILVUS_PYTHON}")
    print(f"attribute_milvus_cache={ATTRIBUTE_MILVUS_CACHE_JSON}")
    print(f"attribute_categories={sorted(ATTRIBUTE_CATEGORIES)}")
    print(f"max_attribute_selections={MAX_ATTRIBUTE_SELECTIONS}")
    print()

    # 02A no longer reads the OBJECT taxonomy. It proposes natural-language names only.
    object_nodes = []
    attribute_nodes = load_database_attribute_nodes()
    attribute_prompt_text = build_allowed_attribute_prompt_text(attribute_nodes)
    print(f"object_tag_nodes_loaded={len(object_nodes)}")
    print(f"database_attribute_nodes_loaded={len(attribute_nodes)}")

    print("[1/2] loading Qwen3-VL ...")
    processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR), torch_dtype="auto", device_map="auto", trust_remote_code=True
    )
    model.eval()

    total = ok = parse_failed = failed = 0
    outputs = []

    print("[2/2] processing regions ...")
    for row in rows:
        image_id = row["image_id"]
        target_manifest = Path(row["target_region_dir"]) / "target_region_manifest.json"
        vlm_dir = Path(row["vlm_output_dir"])
        vlm_dir.mkdir(parents=True, exist_ok=True)

        data = json.loads(target_manifest.read_text(encoding="utf-8"))
        regions = data.get("regions", [])[:MAX_VLM_REGIONS]

        geometry_path = Path(row["output_dir"]) / "geometry" / "geometry_v1.json"
        geometry = None
        if geometry_path.exists():
            try:
                geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        image_summary = {
            "image_id": image_id,
            "target_region_manifest": str(target_manifest),
            "num_regions_total": data.get("num_regions"),
            "num_regions_processed": len(regions),
            "region_outputs": [],
        }

        for region in regions:
            total += 1
            try:
                out_path, out = run_one_region(
                    model, processor, image_id, region, vlm_dir,
                    object_nodes, attribute_nodes, attribute_prompt_text,
                    source_image_path=row.get("image_path") or "",
                    geometry=geometry,
                )
                parsed = out.get("parsed") or {}
                if out["json_parse_ok"]:
                    ok += 1
                else:
                    parse_failed += 1
                hint = parsed.get("object_taxonomy_database_hint") or {}
                image_summary["region_outputs"].append({
                    "region_id": region["region_id"],
                    "output_json": str(out_path),
                    "json_parse_ok": out["json_parse_ok"],
                    "subject_type": parsed.get("subject_type") if parsed else None,
                    "primary_object_name": parsed.get("primary_object_name") if parsed else None,
                    "primary_label": parsed.get("primary_label") if parsed else None,
                    "confidence": parsed.get("confidence") if parsed else None,
                    "object_name_candidates": parsed.get("object_name_candidates", []) if parsed else [],
                    "object_taxonomy_hint_status": hint.get("status"),
                    "object_taxonomy_hint_path": hint.get("matched_path"),
                    "attribute_tag_id_set": parsed.get("attribute_tag_id_set", []),
                })
                print(
                    f"{image_id} {region['region_id']} parse={out['json_parse_ok']} "
                    f"subject={image_summary['region_outputs'][-1]['subject_type']} "
                    f"name={image_summary['region_outputs'][-1]['primary_object_name']} "
                    f"object_candidates={len(image_summary['region_outputs'][-1]['object_name_candidates'])}"
                )
            except Exception as e:
                failed += 1
                err_path = vlm_dir / f"{region['region_id']}_vlm_semantic_v1_error.json"
                err = {"image_id": image_id, "region_id": region.get("region_id"), "status": "failed", "error": repr(e), "traceback": traceback.format_exc()}
                err_path.write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding="utf-8")
                image_summary["region_outputs"].append({"region_id": region.get("region_id"), "output_json": str(err_path), "json_parse_ok": False, "error": repr(e)})
                print(f"{image_id} {region.get('region_id')} failed: {repr(e)}")

        summary_path = vlm_dir / "vlm_semantic_regions_summary_v1.json"
        summary_path.write_text(json.dumps(image_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs.append(image_summary)

        # Free GPU memory between images to prevent OOM
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.time() - start
    report = {
        "stage": "02_run_vlm_semantic_regions_batch_v1",
        "model_dir": str(MODEL_DIR),
        "batch_manifest": str(BATCH_MANIFEST),
        "object_name_candidate_count": MAX_OBJECT_NAME_CANDIDATES,
        "object_taxonomy_prediction": "disabled_in_02a",
        "object_tag_nodes_loaded": 0,
        "database_attribute_nodes_loaded": len(attribute_nodes),
        "attribute_candidate_source": "milvus_selectable_collection",
        "attribute_milvus_host": ATTRIBUTE_MILVUS_HOST,
        "attribute_milvus_port": ATTRIBUTE_MILVUS_PORT,
        "attribute_milvus_collection": ATTRIBUTE_MILVUS_COLLECTION,
        "attribute_milvus_cache_json": str(ATTRIBUTE_MILVUS_CACHE_JSON),
        "attribute_categories": sorted(ATTRIBUTE_CATEGORIES),
        "max_attribute_selections": MAX_ATTRIBUTE_SELECTIONS,
        "max_vlm_regions": MAX_VLM_REGIONS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "counts": {"total_region_requests": total, "ok_parse": ok, "parse_failed": parse_failed, "failed": failed},
        "elapsed_seconds": round(elapsed, 2),
        "outputs": outputs,
        "note": "02A proposes four ordered object-name candidates without taxonomy levels. Attributes remain restricted to governed existing OBJECT_ATTRIBUTE tags. 02C validates recalled OBJECT tags and 08 makes the final decision/path reconstruction.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print() ; print("done")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))
    print(f"report={REPORT}")


if __name__ == "__main__":
    main()
