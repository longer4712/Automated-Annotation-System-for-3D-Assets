from pathlib import Path
import gc
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

BASE = Path(os.environ.get(
    "PIPELINE_BASE",
    "/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1",
))
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
TAG_INDEX_DIR = BASE / "tag_index"
NODES_JSONL = Path(os.environ.get("OBJECT_TAG_NODES_JSONL", str(TAG_INDEX_DIR / "tag_tree_nodes_v1.jsonl")))
EMBEDDINGS_NPY = Path(os.environ.get("OBJECT_TAG_EMBEDDINGS_NPY", str(TAG_INDEX_DIR / "tag_tree_embeddings_v1.npy")))

EMB_CODE = Path(os.environ.get("QWEN3VL_EMB_CODE", "/home/frontop/Qwen3-VL-Embedding"))
EMB_MODEL = Path(os.environ.get("QWEN3VL_EMB_MODEL", "/home/frontop/models/Qwen3-VL-Embedding-8B"))
VLM_MODEL = Path(os.environ.get("QWEN3_VL_MODEL_DIR", "/home/frontop/models/Qwen3-VL-8B-Instruct"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VLM_TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

REPORT = BASE / "logs" / "02d_missing_object_taxonomy_report_v1.json"

MAX_NEW_TOKENS = int(os.environ.get("STAGE02D_MAX_NEW_TOKENS", "512"))
MAX_PARENT_CANDIDATES = int(os.environ.get("STAGE02D_MAX_PARENT_CANDIDATES", "5"))
COARSE_TOPK = int(os.environ.get("STAGE02D_COARSE_TOPK", "8"))
MAX_RECURSION_DEPTH = int(os.environ.get("STAGE02D_MAX_RECURSION_DEPTH", "4"))
MAX_DUPLICATE_CHECK_TOPK = int(os.environ.get("STAGE02D_DUPLICATE_CHECK_TOPK", "10"))

DIRECT_PARENT_THRESHOLD = float(os.environ.get("STAGE02D_DIRECT_PARENT_THRESHOLD", "0.70"))
DUPLICATE_SIMILARITY_THRESHOLD = float(os.environ.get("STAGE02D_DUPLICATE_SIMILARITY_THRESHOLD", "0.85"))
TOP1_MIN_SCORE = float(os.environ.get("STAGE02D_TOP1_MIN_SCORE", "0.60"))
L4_LEAF_MATCH_THRESHOLD = float(os.environ.get("STAGE02D_L4_LEAF_MATCH_THRESHOLD", "0.78"))
EMBED_WEIGHT = float(os.environ.get("STAGE02D_EMBED_WEIGHT", "0.40"))
NAME_WEIGHT = float(os.environ.get("STAGE02D_NAME_WEIGHT", "0.20"))
VLM_PARENT_WEIGHT = float(os.environ.get("STAGE02D_VLM_PARENT_WEIGHT", "0.40"))

EMBED_INSTRUCTION = "Represent a concrete object name for retrieval against a company OBJECT taxonomy node."

FORBIDDEN_NAMES = {
    "物品", "对象", "产品", "用品", "设备", "设施", "其他", "通用物品", "生活用品", "日常用品",
    "item", "object", "product", "thing", "equipment", "facility", "other", "misc",
}
FORBIDDEN_ATTRIBUTE_NAMES = {
    "木质", "白色", "大型", "柔软", "长方形", "金属", "塑料", "圆形", "方形",
    "wooden", "white", "large", "soft", "rectangular", "metal", "plastic", "round", "square",
}

DUPLICATE_CHECK_SYSTEM = (
    "You are an object-identity verifier for a company OBJECT taxonomy. "
    "Compare the target object with an existing taxonomy node and judge whether they are the same object/category. "
    "Return compact valid JSON only."
)

BATCH_PARENT_SYSTEM = (
    "You are a taxonomy relationship judge for a company OBJECT hierarchy. "
    "For each candidate, determine whether it is a valid DIRECT hypernym (immediate parent category) of the given object. "
    "Return compact valid JSON only."
)

PARENT_GENERATION_SYSTEM = (
    "You are a taxonomy expert creating new parent nodes for a company OBJECT hierarchy. "
    "Generate a valid direct hypernym (wider category) for the given object. "
    "Follow all constraints strictly. Return compact valid JSON only."
)

NAME_CORRECTION_SYSTEM = (
    "You are a bilingual taxonomy naming expert. "
    "Given a Chinese object name, produce a clean, standard English category name "
    "suitable for a company asset taxonomy. "
    "Return compact valid JSON only."
)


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


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def clamp01(value):
    try:
        value = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, value))


def normalize_vec(value):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(value)
    if norm > 0:
        value = value / norm
    return value.astype(np.float32)


def normalize_text(value):
    value = str(value or "").lower().strip()
    return re.sub(r"[\s_\-./]+", "", value)


def string_similarity(a, b):
    a0 = normalize_text(a)
    b0 = normalize_text(b)
    if not a0 or not b0:
        return 0.0
    score = SequenceMatcher(None, a0, b0).ratio()
    if a0 in b0 or b0 in a0:
        score = max(score, 0.88 if min(len(a0), len(b0)) >= 2 else score)
    ta = set(re.findall(r"[a-z0-9]+", str(a).lower()))
    tb = set(re.findall(r"[a-z0-9]+", str(b).lower()))
    if ta and tb:
        score = max(score, len(ta & tb) / max(1, len(ta | tb)))
    return clamp01(score)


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
        return json.loads(s[start : end + 1])
    raise ValueError("no JSON object found")


def embed_text(embedder, text):
    inputs = [{"text": text, "instruction": EMBED_INSTRUCTION}]
    with torch.inference_mode():
        vectors = embedder.process(inputs, normalize=True)
    if hasattr(vectors, "detach"):
        vectors = vectors.detach().cpu().float().numpy()
    else:
        vectors = np.asarray(vectors, dtype=np.float32)
    return normalize_vec(vectors[0])


def load_nodes_and_embeddings():
    if not NODES_JSONL.exists():
        raise FileNotFoundError(f"missing nodes: {NODES_JSONL}")
    if not EMBEDDINGS_NPY.exists():
        raise FileNotFoundError(f"missing embeddings: {EMBEDDINGS_NPY}")
    all_nodes = read_jsonl(NODES_JSONL)
    all_embeddings = np.load(EMBEDDINGS_NPY).astype(np.float32)
    if len(all_nodes) != all_embeddings.shape[0]:
        raise ValueError(f"node/embedding mismatch: {len(all_nodes)} vs {all_embeddings.shape[0]}")

    object_nodes = []
    object_indices = []
    for i, node in enumerate(all_nodes):
        cat = str(node.get("category_raw") or "").strip().upper()
        if node.get("domain") == "object" or cat == "OBJECT":
            object_nodes.append(dict(node))
            object_indices.append(i)

    if not object_nodes:
        raise RuntimeError("No OBJECT nodes in index")

    embeddings = all_embeddings[object_indices]
    by_node_id = {n.get("node_id"): n for n in object_nodes if n.get("node_id")}
    by_raw_id = {str(n.get("raw_id")): n for n in object_nodes if n.get("raw_id") is not None}

    children_by_parent = {}
    for n in object_nodes:
        nid = str(n.get("node_id") or "").strip()
        pid = str(n.get("parent_id") or "").strip()
        if nid and pid:
            children_by_parent.setdefault(pid, []).append(nid)

    for n in object_nodes:
        nid = str(n.get("node_id") or "").strip()
        child_ids = children_by_parent.get(nid, [])
        n["_object_children"] = child_ids
        n["_object_children_count"] = len(child_ids)
        n["is_leaf"] = len(child_ids) == 0

    return object_nodes, embeddings, by_node_id, by_raw_id, children_by_parent


def node_display_name(node):
    return str(node.get("name_cn") or node.get("name") or node.get("name_en") or "").strip()


def node_depth(node):
    try:
        return int(node.get("depth") or node.get("level") or 0)
    except Exception:
        return 0


def reconstruct_path(node, by_node_id):
    chain = []
    cur = node
    seen = set()
    while isinstance(cur, dict):
        nid = cur.get("node_id")
        if not nid or nid in seen:
            break
        seen.add(nid)
        chain.append(cur)
        pid = cur.get("parent_id")
        if not pid:
            break
        cur = by_node_id.get(pid)
    return list(reversed(chain))


def path_text(path_nodes):
    return " > ".join(node_display_name(n) for n in path_nodes)


def get_coverage_decision(mapping):
    tc = mapping.get("taxonomy_coverage")
    if isinstance(tc, dict):
        return tc.get("color"), tc.get("status"), tc
    decision = mapping.get("object_taxonomy_decision") or mapping.get("object_taxonomy") or {}
    tc = decision.get("taxonomy_coverage")
    if isinstance(tc, dict):
        return tc.get("color"), tc.get("status"), tc
    return None, None, None


def gather_semantic_evidence(row, region_id, mapping):
    evidence = {
        "material_name": "",
        "primary_object_name": "",
        "candidate_names": [],
        "visual_description": "",
        "model_filename": "",
        "current_tag_name": "",
        "current_path": [],
    }

    decision = mapping.get("object_taxonomy_decision") or mapping.get("object_taxonomy") or {}
    evidence["current_tag_name"] = decision.get("final_tag_name_cn") or ""
    evidence["current_path"] = decision.get("path") or decision.get("matched_existing_path") or []

    tc = mapping.get("taxonomy_coverage") or {}
    if isinstance(tc, dict):
        evidence["material_name"] = tc.get("material_name") or ""

    if not evidence["material_name"]:
        evidence["material_name"] = decision.get("final_object_name_cn") or ""

    vlm_dir = Path(row["vlm_output_dir"])
    candidates_02a = [
        vlm_dir / f"{region_id}_vlm_semantic_02a_v1.json",
        vlm_dir / f"{region_id}_vlm_semantic_v1.json",
    ]
    for p in candidates_02a:
        if p.exists():
            obj = load_json(p)
            parsed = obj.get("parsed") or {}
            evidence["primary_object_name"] = parsed.get("primary_object_name") or parsed.get("primary_label") or ""
            evidence["visual_description"] = parsed.get("visual_description") or ""
            # 尝试从候选名中取英文名，用于新叶子节点提案
            for item in as_list(parsed.get("object_name_candidates")):
                if isinstance(item, dict) and item.get("name_en"):
                    evidence["primary_object_name_en"] = str(item.get("name_en")).strip()
                    break
            for item in as_list(parsed.get("object_name_candidates")):
                if isinstance(item, dict):
                    cn = item.get("name_cn", "")
                    en = item.get("name_en", "")
                    if cn or en:
                        evidence["candidate_names"].append(cn or en)
            if not evidence["candidate_names"]:
                evidence["candidate_names"] = as_list(parsed.get("candidate_object_names"))
            evidence["02a_confidence"] = parsed.get("confidence")
            break

    if not evidence["material_name"]:
        evidence["material_name"] = evidence["primary_object_name"] or ""

    image_path = row.get("image_path") or ""
    evidence["model_filename"] = Path(image_path).stem if image_path else ""

    return evidence


def build_semantic_text(evidence):
    parts = [
        f"物料名称：{evidence['material_name']}",
        f"首选名称：{evidence['primary_object_name']}",
    ]
    if evidence["candidate_names"]:
        parts.append(f"候选名称：{'、'.join(evidence['candidate_names'][:4])}")
    if evidence["visual_description"]:
        parts.append(f"视觉描述：{evidence['visual_description']}")
    if evidence["model_filename"]:
        parts.append(f"模型文件名：{evidence['model_filename']}")
    if evidence["current_tag_name"]:
        parts.append(f"当前标签：{evidence['current_tag_name']}")
    if evidence["current_path"]:
        parts.append(f"当前路径：{' → '.join(evidence['current_path'])}")
    return "\n".join(parts)


def llm_duplicate_check(model, processor, semantic_text, candidate_node):
    node_name = node_display_name(candidate_node)
    node_path = path_text(reconstruct_path(candidate_node, {}))
    prompt = f"""Target object to verify:
{semantic_text}

Existing taxonomy node:
- Name: {node_name}
- Path: {node_path}

Is this existing node the SAME object/category as the target? Consider:
- Are they the same object type (not just similar or related)?
- Would assigning the target object to this existing node be correct?
- Is the existing node too broad, too narrow, or exactly right?

Return JSON only:
{{"is_same_object": true_or_false, "similarity_score": 0.0_to_1.0, "reason": "简短中文判断理由"}}"""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": DUPLICATE_CHECK_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    return _call_llm(model, processor, messages)


def llm_batch_parent_check(model, processor, child_text, coarse_candidates, by_node_id):
    """一次性让 VLM 评估所有粗排候选的父子关系置信度。"""
    node = coarse_candidates[0].get("_node") if coarse_candidates else None
    if node is None:
        by_id_cache = {}
    else:
        by_id_cache = by_node_id

    lines = []
    for i, c in enumerate(coarse_candidates):
        node = c.get("_node") or {}
        path_nodes = reconstruct_path(node, by_id_cache)
        path_str = path_text(path_nodes)
        lines.append(
            f"{i+1}. name={node_display_name(node)} | "
            f"name_en={node.get('name_en') or ''} | "
            f"depth={node_depth(node)} | "
            f"path={path_str}"
        )
    cand_text = "\n".join(lines)

    prompt = f"""Current object:
{child_text}

Candidates (each is a potential DIRECT parent category):
{cand_text}

For each candidate, judge:
- Is it a valid DIRECT hypernym (immediate wider category, exactly one level broader)?
- "Similar" does NOT mean "parent of". 台灯→台扇 is siblings, NOT parent-child.
- 家具类→单人床 is TOO BROAD (skips levels). The direct parent should be one level wider.
- Colors, materials, shapes are attributes, NOT object parent categories.
- A scene (e.g. 卧室→床) is NOT a category parent.

Return JSON only:
{{"parents": [
  {{"index": 1, "is_direct_parent": true_or_false, "vlm_confidence": 0.0_to_1.0, "reason": "简短中文理由"}},
  ...
]}}"""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": BATCH_PARENT_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    return _call_llm(model, processor, messages)


def _call_llm(model, processor, messages):
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], padding=True, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
    raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return extract_json(raw), raw


def correct_english_name(model, processor, chinese_name, old_en, candidates_cn, visual_desc=""):
    cn_list = "、".join(candidates_cn[:4]) if candidates_cn else chinese_name
    prompt = f"""Chinese object name: {chinese_name}
Other Chinese name candidates: {cn_list}
Current English name (may be wrong): {old_en or '<none>'}
Visual description: {visual_desc or '<none>'}

Generate a clean, standard English category name following these rules:
- Translate the Chinese name accurately to English
- Use standard taxonomy / asset-catalog terminology (e.g. "Storage_box", not "Plastic box with lid")
- Use underscores (_) instead of spaces between words
- Remove brand names (e.g. "Yuxi" -> just the generic object name)
- Remove material/color/size adjectives unless they define the object class
- Keep it concise: 2-5 words, noun-first, underscore-separated
- Prefer the most specific correct category name

Return JSON only:
{{"name_en": "corrected_English_category_name", "reason": "简短中文说明"}}"""

    messages = [
        {"role": "system", "content": [{"type": "text", "text": NAME_CORRECTION_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    try:
        result, raw = _call_llm(model, processor, messages)
        corrected = str(result.get("name_en") or "").strip()
        corrected = corrected.replace(" ", "_")
        return corrected if corrected else old_en
    except Exception:
        return old_en


def full_library_duplicate_check(model, processor, semantic_text, current_name,
                                  nodes, embeddings, by_node_id, query_vec=None):
    if query_vec is None:
        query_vec = np.random.randn(embeddings.shape[1]).astype(np.float32)
        query_vec = normalize_vec(query_vec)
    scores = embeddings @ normalize_vec(query_vec)
    order = np.argsort(-scores)[:MAX_DUPLICATE_CHECK_TOPK]

    results = []
    for rank, idx in enumerate(order, start=1):
        idx = int(idx)
        node = nodes[idx]
        emb_sim = clamp01(float(scores[idx]))
        name_sim = max(
            string_similarity(current_name, node_display_name(node)),
            string_similarity(current_name, str(node.get("name_en") or "")),
        )
        combined_sim = 0.5 * emb_sim + 0.5 * name_sim

        results.append({
            "rank": rank,
            "node": node,
            "node_id": node.get("node_id"),
            "raw_id": str(node.get("raw_id") or ""),
            "name_cn": node_display_name(node),
            "name_en": node.get("name_en"),
            "path": path_text(reconstruct_path(node, by_node_id)),
            "embedding_similarity": round(emb_sim, 6),
            "name_similarity": round(name_sim, 6),
            "combined_similarity": round(combined_sim, 6),
        })

    top = results[0] if results else None
    if top and top["combined_similarity"] >= DUPLICATE_SIMILARITY_THRESHOLD:
        try:
            llm_result, llm_raw = llm_duplicate_check(model, processor, semantic_text, top["node"])
            top["llm_result"] = llm_result
            top["llm_raw"] = llm_raw
            if llm_result.get("is_same_object"):
                return {
                    "found": True,
                    "best_existing_tag_id": top["raw_id"],
                    "best_existing_node_id": top["node_id"],
                    "best_existing_tag_name_cn": top["name_cn"],
                    "best_existing_path": top["path"],
                    "best_similarity": top["combined_similarity"],
                    "llm_confirm": llm_result,
                    "top_candidates": results,
                    "note": "LLM confirmed the existing tag matches the target; previous mapping was wrong.",
                }
        except Exception:
            pass

    return {
        "found": False,
        "top_candidates": results,
        "note": "No existing tag is a sufficiently close match.",
    }


def search_parent_candidates(model, processor, current_text, current_name,
                              nodes, embeddings, by_node_id, children_by_parent,
                              target_level_min, target_level_max, query_vec=None):
    # Step 1: filter by level
    level_candidates = []
    for node in nodes:
        d = node_depth(node)
        if d < target_level_min or d > target_level_max:
            continue
        level_candidates.append(node)

    if not level_candidates:
        return []

    # Step 2: embedding + name 粗排 → top COARSE_TOPK
    candidate_indices = [nodes.index(n) for n in level_candidates]
    candidate_embs = embeddings[candidate_indices]
    if query_vec is None:
        query_vec = np.random.randn(embeddings.shape[1]).astype(np.float32)
        query_vec = normalize_vec(query_vec)

    scores = candidate_embs @ normalize_vec(query_vec)
    coarse = []
    for i, idx in enumerate(candidate_indices):
        node = nodes[idx]
        emb_sim = clamp01(float(scores[i]))
        name_sim = max(
            string_similarity(current_name, node_display_name(node)),
            string_similarity(current_name, str(node.get("name_en") or "")),
        )
        coarse_score = EMBED_WEIGHT * emb_sim + NAME_WEIGHT * name_sim
        coarse.append({
            "_node": node,
            "embedding_similarity": round(emb_sim, 6),
            "name_similarity": round(name_sim, 6),
            "coarse_score": round(coarse_score, 6),
        })
    coarse.sort(key=lambda x: x["coarse_score"], reverse=True)
    coarse = coarse[:COARSE_TOPK]

    # Step 3: LLM 批量评估 top-8 → 每轮递归只调 1 次 LLM
    vlm_results = {}
    vlm_raw = ""
    try:
        parsed, vlm_raw = llm_batch_parent_check(model, processor, current_text, coarse, by_node_id)
        for item in as_list(parsed.get("parents")):
            idx = int(item.get("index", 0)) - 1
            if 0 <= idx < len(coarse):
                vlm_results[idx] = {
                    "is_direct_parent": item.get("is_direct_parent", False),
                    "vlm_confidence": clamp01(item.get("vlm_confidence", 0)),
                    "vlm_reason": str(item.get("reason", "") or "")[:80],
                }
    except Exception:
        pass

    # Step 4: 三元加权最终得分
    for i, c in enumerate(coarse):
        vr = vlm_results.get(i, {})
        vlm_conf = vr.get("vlm_confidence", 0)
        c["vlm_confidence"] = round(vlm_conf, 6)
        c["vlm_is_parent"] = vr.get("is_direct_parent", False)
        c["vlm_reason"] = vr.get("vlm_reason", "")
        c["final_score"] = round(
            EMBED_WEIGHT * c["embedding_similarity"]
            + NAME_WEIGHT * c["name_similarity"]
            + VLM_PARENT_WEIGHT * vlm_conf,
            6,
        )

    # Step 5: 过滤 vlm_confidence < threshold 的候选
    filtered = [c for c in coarse if c.get("vlm_confidence", 0) >= DIRECT_PARENT_THRESHOLD]
    if not filtered:
        filtered = coarse

    filtered.sort(key=lambda x: x["final_score"], reverse=True)

    result = []
    for c in filtered[:MAX_PARENT_CANDIDATES]:
        node = c["_node"]
        path_nodes = reconstruct_path(node, by_node_id)
        result.append({
            "node_id": node.get("node_id"),
            "raw_id": str(node.get("raw_id") or ""),
            "name_cn": node_display_name(node),
            "name_en": node.get("name_en"),
            "depth": node_depth(node),
            "path": path_text(path_nodes),
            "path_nodes": [{"name_cn": node_display_name(n), "node_id": n.get("node_id")} for n in path_nodes],
            "embedding_similarity": c["embedding_similarity"],
            "name_similarity": c["name_similarity"],
            "vlm_confidence": c["vlm_confidence"],
            "vlm_is_parent": c["vlm_is_parent"],
            "vlm_reason": c.get("vlm_reason", ""),
            "final_score": c["final_score"],
            "coarse_score": c["coarse_score"],
            "vlm_raw_batch": vlm_raw if result == [] else "",
        })
    return result


def is_forbidden_name(name):
    nl = normalize_text(name)
    for fb in FORBIDDEN_NAMES:
        if normalize_text(fb) == nl:
            return True
    for fb in FORBIDDEN_ATTRIBUTE_NAMES:
        if normalize_text(fb) == nl:
            return True
    return False


def propose_one_region(model, processor, row, region_id, mapping, evidence,
                        nodes, embeddings, by_node_id, children_by_parent,
                        precomputed_emb=None):
    coverage_color, coverage_status, coverage_detail = get_coverage_decision(mapping)

    # Correct English name for ALL regions regardless of coverage
    chinese_name = evidence.get("material_name") or evidence.get("primary_object_name") or ""
    old_en = evidence.get("primary_object_name_en") or ""
    candidates_cn_list = [x for x in evidence.get("candidate_names", []) if x]
    corrected_name_en = correct_english_name(
        model, processor, chinese_name, old_en, candidates_cn_list,
        visual_desc=evidence.get("visual_description", ""),
    )

    if coverage_color == "green":
        return {
            "status": "skip_green_coverage",
            "image_id": row["image_id"],
            "region_id": region_id,
            "trigger_status": coverage_status,
            "review_required": False,
            "corrected_name_en": corrected_name_en,
            "note": "Green coverage: resource library has similar tags.",
        }

    semantic_text = build_semantic_text(evidence)
    current_name = evidence["material_name"] or evidence["primary_object_name"] or ""
    current_text = f"物料名称：{current_name}"
    if evidence["visual_description"]:
        current_text += f"\n视觉描述：{evidence['visual_description']}"

    dup_result = full_library_duplicate_check(
        model, processor, semantic_text, current_name,
        nodes, embeddings, by_node_id,
        query_vec=precomputed_emb.get("dup_vec") if precomputed_emb else None,
    )
    if dup_result["found"]:
        return {
            "image_id": row["image_id"],
            "region_id": region_id,
            "trigger_status": coverage_status,
            "status": "existing_label_found_mapping_error",
            "source_object": {
                "material_name": evidence["material_name"],
                "primary_object_name": evidence["primary_object_name"],
                "visual_description": evidence["visual_description"],
                "current_tag_name": evidence["current_tag_name"],
                "current_path": evidence["current_path"],
            },
            "existing_duplicate_check": dup_result,
            "proposed_path": [],
            "new_nodes": [],
            "review_required": True,
            "corrected_name_en": corrected_name_en,
            "note": "Existing label found; previous 02C/08 mapping was wrong. No new tag needed.",
        }

    # --- 新增：向上检索父类前，先检索 L4 叶子层是否有近似标签 ---
    l4_leaf_check = None
    l4_candidates = search_parent_candidates(
        model, processor, current_text, current_name,
        nodes, embeddings, by_node_id, children_by_parent,
        target_level_min=4, target_level_max=4,
        query_vec=precomputed_emb.get("init_vec") if precomputed_emb else None,
    )
    if l4_candidates:
        l4_top1 = l4_candidates[0]
        if l4_top1["final_score"] >= L4_LEAF_MATCH_THRESHOLD:
            l4_leaf_check = {
                "found": True,
                "top1": l4_top1,
                "all_candidates": l4_candidates,
                "threshold": L4_LEAF_MATCH_THRESHOLD,
            }
        else:
            l4_leaf_check = {
                "found": False,
                "top1": l4_top1,
                "all_candidates": l4_candidates,
                "threshold": L4_LEAF_MATCH_THRESHOLD,
                "reason": f"top1 score {l4_top1['final_score']} < threshold {L4_LEAF_MATCH_THRESHOLD}",
            }

    if l4_leaf_check and l4_leaf_check["found"]:
        node = l4_leaf_check["top1"]
        return {
            "image_id": row["image_id"],
            "region_id": region_id,
            "trigger_status": coverage_status,
            "status": "existing_label_found_mapping_error",
            "source_object": {
                "material_name": evidence["material_name"],
                "primary_object_name": evidence["primary_object_name"],
                "visual_description": evidence["visual_description"],
                "current_tag_name": evidence["current_tag_name"],
                "current_path": evidence["current_path"],
            },
            "existing_duplicate_check": dup_result,
            "l4_leaf_check": l4_leaf_check,
            "l4_matched_path": node.get("path_nodes", []),
            "proposed_path": [],
            "new_nodes": [],
            "review_required": True,
            "corrected_name_en": corrected_name_en,
            "note": "L4 leaf node matches target; 02C/08 missed it. No new tag needed.",
        }

    parent_search_rounds = []
    proposed_path = []
    new_nodes = []
    current_semantic_node = current_name
    current_level = 4
    temp_id_counter = [0]

    def next_temp_id():
        temp_id_counter[0] += 1
        return f"new_temp_{temp_id_counter[0]:03d}"

    # ========== 新增：去重生成父节点（直接调用 _call_llm，不再通过 llm_generate_parent）==========
    def generate_parent_dedup(model, processor, child_text, suggested_level, existing_names):
        """调用 LLM 生成父节点，若名称与 existing_names 重复则重试（最多3次）。"""
        max_retries = 3
        last_result = None
        last_raw = ""
        for attempt in range(1, max_retries + 1):
            forbidden_str = ""
            if existing_names:
                forbidden_str = "\n\n**IMPORTANT: The following names are already used by sibling or ancestor new nodes and MUST NOT be reused:**\n- " + "\n- ".join(existing_names)
            prompt = f"""Current object needing a parent:
{child_text}

Generate a DIRECT hypernym (immediate wider category, exactly one level broader) for this object.

Constraints:
- Must be a direct hypernym, not a sibling or related object
- Must be exactly one level wider
- **Must NOT be identical to the child object name**
- Chinese name: 2-8 characters
- English name: must not be empty, must be natural English translation (not pinyin)
- Must NOT be a color, material, size, shape, or usage attribute
- Must NOT be overly broad: 物品, 对象, 产品, 用品, 设备, 设施, 其他
- Must NOT be attribute-like: 木质, 白色, 大型, 柔软, 长方形, 金属, 塑料
- Suggested level: {suggested_level}{forbidden_str}

Return JSON only:
{{"parent_name_cn": "中文父节点名", "parent_name_en": "English Name", "relation": "direct_hypernym", "reason": "简短理由", "direct_parent_confidence": 0.0_to_1.0, "suggested_level": {suggested_level}}}"""
            messages = [
                {"role": "system", "content": [{"type": "text", "text": PARENT_GENERATION_SYSTEM}]},
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
            try:
                gen_res, gen_raw = _call_llm(model, processor, messages)
            except Exception as e:
                last_result = None
                last_raw = str(e)
                continue

            last_result = gen_res
            last_raw = gen_raw
            parent_cn = str(gen_res.get("parent_name_cn") or "").strip()
            norm_cn = normalize_text(parent_cn)
            conflict = any(normalize_text(name) == norm_cn for name in existing_names)
            if not conflict:
                return gen_res, gen_raw, attempt
            # 重复则将该名称加入禁止列表，继续重试
            existing_names = existing_names + [parent_cn]
        return last_result, last_raw, max_retries

    # L4 未命中 → 将当前对象注册为新叶子节点，再向上递归找父类
    leaf_temp_id = next_temp_id()
    leaf_node = {
        "temporary_id": leaf_temp_id,
        "level": 4,
        "name_cn": current_name,
        "name_en": evidence.get("primary_object_name_en", ""),
        "parent_ref": None,
        "relation": "self",
        "reason": f"L4 leaf check miss; proposing '{current_name}' as new leaf node",
        "action": "create_new",
    }
    new_nodes.append(leaf_node)
    proposed_path.insert(0, {
        "level": 4,
        "name_cn": current_name,
        "name_en": evidence.get("primary_object_name_en", ""),
        "action": "create_new",
        "tag_id": None,
        "temporary_id": leaf_temp_id,
        "parent_ref": None,
    })
    top1_used = leaf_temp_id

    for recursion in range(MAX_RECURSION_DEPTH):
        if current_level <= 1:
            break

        if current_level == 2:
            t_min, t_max = 1, 1
        elif current_level == 3:
            t_min, t_max = 2, 2
        elif current_level == 4:
            t_min, t_max = 2, 3
        else:
            t_min, t_max = 1, 4

        round_info = {
            "round": recursion + 1,
            "current_semantic_node": current_semantic_node,
            "current_level": current_level,
            "target_parent_level_range": [t_min, t_max],
        }

        node_text = f"物料名称：{current_semantic_node}"
        if evidence["visual_description"]:
            node_text += f"\n视觉描述：{evidence['visual_description']}"

        qv = precomputed_emb.get("init_vec") if precomputed_emb else None
        candidates = search_parent_candidates(
            model, processor, node_text, current_semantic_node,
            nodes, embeddings, by_node_id, children_by_parent,
            t_min, t_max, query_vec=qv,
        )

        round_info["candidates"] = candidates
        selected = None

        if candidates:
            top1 = candidates[0]
            score_ok = top1["final_score"] >= TOP1_MIN_SCORE
            if score_ok:
                selected = top1
                round_info["selected"] = "existing_candidate"
                round_info["selected_candidate"] = selected
                round_info["top1_score"] = top1["final_score"]

        if selected is None and candidates:
            round_info["selected"] = "no_candidate_passed_threshold"

        if selected is None:
            # ---- 使用去重生成 ----
            existing_names = [normalize_text(nn["name_cn"]) for nn in new_nodes if nn.get("name_cn")]
            existing_names.append(normalize_text(current_semantic_node))
            existing_names = list(set(existing_names))

            suggested_lvl = max(t_min, min(t_max, current_level - 1))
            try:
                gen_res, gen_raw, gen_attempts = generate_parent_dedup(
                    model, processor, node_text, suggested_lvl, existing_names
                )
                round_info["llm_generation_raw"] = gen_raw
                round_info["dedup_attempts"] = gen_attempts
                if gen_res is None:
                    raise ValueError("LLM generation failed after retries")

                parent_name_cn = str(gen_res.get("parent_name_cn") or "").strip()
                parent_name_en = str(gen_res.get("parent_name_en") or "").strip()
                gen_conf = clamp01(gen_res.get("direct_parent_confidence", 0))
                suggested_level = int(gen_res.get("suggested_level") or suggested_lvl)

                if not parent_name_cn or not parent_name_en:
                    raise ValueError("LLM generated empty parent name")
                if is_forbidden_name(parent_name_cn):
                    raise ValueError(f"Forbidden parent name: {parent_name_cn}")
                if parent_name_cn == current_semantic_node:
                    raise ValueError("Parent name equals current node name")
                if gen_conf < DIRECT_PARENT_THRESHOLD:
                    raise ValueError(f"LLM direct_parent_confidence too low: {gen_conf}")

                # 最终去重检查
                norm_parent = normalize_text(parent_name_cn)
                if any(normalize_text(nn["name_cn"]) == norm_parent for nn in new_nodes):
                    raise ValueError(f"Parent name '{parent_name_cn}' still duplicates an existing new node")

                temp_id = next_temp_id()
                new_node = {
                    "temporary_id": temp_id,
                    "level": suggested_level,
                    "name_cn": parent_name_cn,
                    "name_en": parent_name_en,
                    "parent_ref": None,
                    "relation": "direct_hypernym",
                    "direct_parent_confidence": gen_conf,
                    "reason": str(gen_res.get("reason") or ""),
                    "action": "create_new",
                }
                new_nodes.append(new_node)
                round_info["selected"] = "llm_generated"
                round_info["generated_node"] = new_node
                round_info["llm_generation_parsed"] = gen_res

                selected = {
                    "node_id": temp_id,
                    "raw_id": temp_id,
                    "name_cn": parent_name_cn,
                    "name_en": parent_name_en,
                    "depth": suggested_level,
                    "path": parent_name_cn,
                    "final_score": gen_conf,
                    "source": "llm_generated",
                }
                if top1_used is None:
                    top1_used = temp_id
            except Exception as e:
                round_info["selected"] = "generation_failed"
                round_info["generation_error"] = repr(e)
                parent_search_rounds.append(round_info)
                break

        parent_search_rounds.append(round_info)

        if selected:
            existing_id = selected.get("raw_id") or selected.get("node_id")
            is_existing = not existing_id.startswith("new_temp_")
            path_entry = {
                "level": selected.get("depth", current_level - 1),
                "name_cn": selected.get("name_cn", ""),
                "name_en": selected.get("name_en", ""),
                "action": "reuse_existing" if is_existing else "create_new",
                "tag_id": existing_id if is_existing else None,
                "temporary_id": existing_id if not is_existing else None,
                "parent_ref": None,
            }
            proposed_path.insert(0, path_entry)

            if not is_existing:
                for nn in new_nodes:
                    if nn["temporary_id"] == existing_id:
                        nn["parent_ref"] = top1_used

            if is_existing and top1_used:
                for nn in new_nodes:
                    if nn.get("parent_ref") is None:
                        nn["parent_ref"] = existing_id

            current_semantic_node = selected.get("name_cn", "")
            current_level = selected.get("depth", current_level - 1)

            if is_existing:
                existing_node = by_node_id.get(selected.get("node_id"))
                if existing_node:
                    ancestors = reconstruct_path(existing_node, by_node_id)
                    ancestor_entries = []
                    for anc in ancestors:
                        anc_id = anc.get("node_id") or ""
                        if anc_id == selected.get("node_id"):
                            continue
                        ancestor_entries.append({
                            "level": node_depth(anc),
                            "name_cn": node_display_name(anc),
                            "name_en": anc.get("name_en") or "",
                            "action": "reuse_existing",
                            "tag_id": str(anc.get("raw_id") or anc.get("node_id")),
                            "temporary_id": None,
                            "parent_ref": None,
                        })
                    for ae in reversed(ancestor_entries):
                        proposed_path.insert(0, ae)

                    if proposed_path:
                        for i in range(len(proposed_path) - 1):
                            cur_entry = proposed_path[i]
                            next_entry = proposed_path[i + 1]
                            if cur_entry.get("action") == "create_new" and not cur_entry.get("parent_ref"):
                                parent_id = next_entry.get("tag_id") or next_entry.get("temporary_id")
                                if parent_id:
                                    cur_entry["parent_ref"] = parent_id
                                    for nn in new_nodes:
                                        if nn["temporary_id"] == cur_entry.get("temporary_id"):
                                            nn["parent_ref"] = parent_id
                break
        else:
            break

    if not proposed_path and not new_nodes:
        return {
            "image_id": row["image_id"],
            "region_id": region_id,
            "trigger_status": coverage_status,
            "status": "failed_no_valid_parent",
            "source_object": {
                "material_name": evidence["material_name"],
                "primary_object_name": evidence["primary_object_name"],
                "visual_description": evidence["visual_description"],
                "current_tag_name": evidence["current_tag_name"],
                "current_path": evidence["current_path"],
            },
            "existing_duplicate_check": dup_result,
            "l4_leaf_check": l4_leaf_check,
            "parent_search_rounds": parent_search_rounds,
            "proposed_path": [],
            "new_nodes": [],
            "review_required": True,
            "corrected_name_en": corrected_name_en,
        }

    # 最终 parent_ref 链接
    for i in range(len(proposed_path)):
        cur = proposed_path[i]
        if i + 1 < len(proposed_path):
            below = proposed_path[i + 1]
            if below.get("action") == "create_new" and not below.get("parent_ref"):
                parent_id = cur.get("tag_id") or cur.get("temporary_id")
                if parent_id:
                    below["parent_ref"] = parent_id
                    for nn in new_nodes:
                        if nn["temporary_id"] == below.get("temporary_id"):
                            nn["parent_ref"] = parent_id

    final_new_nodes = []
    for nn in new_nodes:
        if nn.get("parent_ref") is None:
            nn["parent_ref"] = ""
        final_new_nodes.append(nn)

    created_count = sum(1 for x in proposed_path if x.get("action") == "create_new")
    status = "proposal_generated"
    if created_count == 0:
        status = "attached_to_existing_path"
    elif current_level == 1 and created_count > 0:
        status = "generated_full_new_path"

    return {
        "image_id": row["image_id"],
        "region_id": region_id,
        "trigger_status": coverage_status,
        "status": status,
        "source_object": {
            "material_name": evidence["material_name"],
            "primary_object_name": evidence["primary_object_name"],
            "visual_description": evidence["visual_description"],
            "model_filename": evidence["model_filename"],
            "current_tag_name": evidence["current_tag_name"],
            "current_path": evidence["current_path"],
        },
        "existing_duplicate_check": dup_result,
        "l4_leaf_check": l4_leaf_check,
        "parent_search_rounds": parent_search_rounds,
        "proposed_path": proposed_path,
        "new_nodes": final_new_nodes,
        "review_required": True,
        "corrected_name_en": corrected_name_en,
        "note": "02D proposal only; must be reviewed by stage 11 before any action.",
    }


def load_embedder():
    sys.path.insert(0, str(EMB_CODE / "src"))
    from models.qwen3_vl_embedding import Qwen3VLEmbedder
    kwargs = {"model_name_or_path": str(EMB_MODEL), "default_instruction": EMBED_INSTRUCTION}
    if DEVICE == "cuda":
        kwargs["device_map"] = "auto"
    return Qwen3VLEmbedder(**kwargs)


def main():
    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)
    nodes, embeddings, by_node_id, by_raw_id, children_by_parent = load_nodes_and_embeddings()

    print("========== 02D Missing Object Taxonomy Proposal V1 ==========")
    print(f"device={DEVICE}")
    print(f"gpu_name={torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'N/A'}")
    print(f"gpu_mem={torch.cuda.get_device_properties(0).total_memory // 1024**3}GB" if DEVICE == "cuda" else "")
    print(f"batch_manifest={BATCH_MANIFEST}")
    print(f"rows={len(rows)}")
    print(f"object_nodes={len(nodes)}")
    print(f"max_recursion_depth={MAX_RECURSION_DEPTH}")
    print(f"direct_parent_threshold={DIRECT_PARENT_THRESHOLD}")
    print(f"duplicate_similarity_threshold={DUPLICATE_SIMILARITY_THRESHOLD}")
    print(f"top1_min_score={TOP1_MIN_SCORE}")
    print()

    # === Pass 1: pre-compute all embeddings with embedder only, then unload ===
    print("[1/3] loading embedder for batch embedding ...")
    embedder = load_embedder()
    _ = embed_text(embedder, "warmup")

    precomputed = {}
    task_list = []
    for row in rows:
        image_id = row["image_id"]
        out_dir = Path(row["output_dir"]) / "taxonomy_attribute_mapping"
        mapping_summary_path = out_dir / "taxonomy_attribute_mapping_v1.json"
        if not mapping_summary_path.exists():
            continue
        mapping_summary = load_json(mapping_summary_path)
        for rm in as_list(mapping_summary.get("region_mappings")):
            region_id = rm.get("region_id")
            mapping = load_json(Path(rm["mapping_json"]))
            coverage_color, _, _ = get_coverage_decision(mapping)
            if coverage_color == "green":
                continue
            evidence = gather_semantic_evidence(row, region_id, mapping)
            semantic_text = build_semantic_text(evidence)
            init_text = f"物料名称：{evidence['material_name'] or evidence['primary_object_name'] or ''}"
            if evidence["visual_description"]:
                init_text += f"\n视觉描述：{evidence['visual_description']}"
            dup_vec = embed_text(embedder, semantic_text)
            init_vec = embed_text(embedder, init_text)
            key = (image_id, region_id)
            precomputed[key] = {"dup_vec": dup_vec, "init_vec": init_vec}
            task_list.append((row, region_id, mapping, evidence))
            print(f"  embedded {image_id}/{region_id}")

    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  precomputed embeddings for {len(precomputed)} regions")

    # === Pass 2: VLM only, using pre-computed embeddings ===
    print(f"[2/3] loading Qwen3-VL on {DEVICE} ...")
    if torch.cuda.is_available():
        free_gb = torch.cuda.mem_get_info()[0] / 1024**3
        print(f"  GPU free memory before VLM load: {free_gb:.1f} GB")

    processor = AutoProcessor.from_pretrained(str(VLM_MODEL), trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(VLM_MODEL),
        torch_dtype=VLM_TORCH_DTYPE,
        device_map="auto",
        trust_remote_code=True,
        max_memory={0: "22GB"} if DEVICE == "cuda" else None,
    )
    model.eval()
    print(f"  VLM device: {next(model.parameters()).device}")
    if torch.cuda.is_available():
        free_after = torch.cuda.mem_get_info()[0] / 1024**3
        print(f"  GPU free memory after VLM load: {free_after:.1f} GB")

    print("[*] warming up VLM ...")
    _ = _call_llm(model, processor, [
        {"role": "system", "content": [{"type": "text", "text": "Return valid JSON only."}]},
        {"role": "user", "content": [{"type": "text", "text": 'Output exactly: {"ok": true}'}]},
    ])

    counts = Counter()
    outputs = []

    print("[3/3] proposing missing taxonomy nodes ...")
    for idx, (row, region_id, mapping, evidence) in enumerate(task_list, start=1):
        image_id = row["image_id"]
        key = (image_id, region_id)
        proposal_dir = Path(row["output_dir"]) / "missing_taxonomy_proposal"
        proposal_dir.mkdir(parents=True, exist_ok=True)
        out_path = proposal_dir / f"{region_id}_missing_taxonomy_proposal_02d_v1.json"

        try:
            result = propose_one_region(
                model, processor, row, region_id, mapping, evidence,
                nodes, embeddings, by_node_id, children_by_parent,
                precomputed_emb=precomputed.get(key),
            )
            counts[result["status"]] += 1
        except Exception as e:
            result = {
                "image_id": image_id,
                "region_id": region_id,
                "status": "failed_llm_parse",
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "review_required": True,
            }
            counts["failed_llm_parse"] += 1

        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs.append({
            "image_id": image_id,
            "region_id": region_id,
            "status": result["status"],
            "output_json": str(out_path),
            "new_nodes_count": len(result.get("new_nodes") or []),
            "trigger_status": result.get("trigger_status"),
        })
        print(f"[{idx}/{len(task_list)}] {image_id} {region_id} status={result['status']}")

    report = {
        "stage": "02d_propose_missing_object_taxonomy_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "nodes_jsonl": str(NODES_JSONL),
        "embeddings_npy": str(EMBEDDINGS_NPY),
        "parameters": {
            "max_recursion_depth": MAX_RECURSION_DEPTH,
            "max_parent_candidates": MAX_PARENT_CANDIDATES,
            "direct_parent_threshold": DIRECT_PARENT_THRESHOLD,
            "duplicate_similarity_threshold": DUPLICATE_SIMILARITY_THRESHOLD,
            "coarse_topk": COARSE_TOPK,
            "top1_min_score": TOP1_MIN_SCORE,
            "weights": {
                "embedding": EMBED_WEIGHT,
                "name_similarity": NAME_WEIGHT,
                "vlm_parent_confidence": VLM_PARENT_WEIGHT,
            },
        },
        "counts": dict(counts),
        "elapsed_seconds": round(time.time() - started, 2),
        "outputs": outputs,
        "note": "02D proposes missing object taxonomy nodes. All proposals require stage 11 review.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("done")
    print(json.dumps({"counts": dict(counts), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()