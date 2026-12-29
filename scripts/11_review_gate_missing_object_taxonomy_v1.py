from pathlib import Path
import json
import os
import re
import time
import traceback
from collections import Counter

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

BASE = Path(os.environ.get(
    "PIPELINE_BASE",
    "/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1",
))
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
TAG_INDEX_DIR = BASE / "tag_index"
NODES_JSONL = Path(os.environ.get("OBJECT_TAG_NODES_JSONL", str(TAG_INDEX_DIR / "tag_tree_nodes_v1.jsonl")))
VLM_MODEL = Path(os.environ.get("QWEN3_VL_MODEL_DIR", "/home/frontop/models/Qwen3-VL-8B-Instruct"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VLM_TORCH_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

REPORT = BASE / "logs" / "11_missing_object_taxonomy_review_report_v1.json"

MAX_NEW_TOKENS = int(os.environ.get("STAGE11_MAX_NEW_TOKENS", "1024"))
DIRECT_PARENT_THRESHOLD = float(os.environ.get("STAGE11_DIRECT_PARENT_THRESHOLD", "0.70"))

FORBIDDEN_NAMES = {
    "物品", "对象", "产品", "用品", "设备", "设施", "其他", "通用物品", "生活用品", "日常用品",
    "item", "object", "product", "thing", "equipment", "facility", "other", "misc",
}
FORBIDDEN_ATTRIBUTE_NAMES = {
    "木质", "白色", "黑色", "大型", "小型", "柔软", "长方形", "圆形", "方形",
    "金属", "塑料", "玻璃", "木材", "陶瓷", "橡胶", "纺织", "纸张",
    "黄色", "红色", "蓝色", "绿色", "灰色", "棕色",
    "wooden", "white", "black", "large", "small", "soft", "rectangular", "round", "square",
    "metal", "plastic", "glass", "wood", "ceramic", "rubber", "textile", "paper",
}

VALID_TRIGGER_STATUSES = {"资源库可能没有类似标签", "资源库大概率没有类似标签"}

REVIEW_SYSTEM = (
    "You are a taxonomy quality auditor for a company OBJECT hierarchy. "
    "You must validate parent-child relationships in proposed new taxonomy paths. "
    "Return compact valid JSON only. Do not add markdown fences."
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


def load_existing_nodes():
    if not NODES_JSONL.exists():
        return {}, {}
    nodes = read_jsonl(NODES_JSONL)
    by_id = {}
    by_raw_id = {}
    for n in nodes:
        nid = str(n.get("node_id") or "").strip()
        rid = str(n.get("raw_id") or "").strip()
        if nid:
            by_id[nid] = n
        if rid:
            by_raw_id[rid] = n
    return by_id, by_raw_id


def deterministic_checks(proposal):
    reasons = []

    trigger_status = proposal.get("trigger_status") or ""
    if trigger_status not in VALID_TRIGGER_STATUSES:
        reasons.append("invalid_trigger_status")

    if proposal.get("status") == "skip_green_coverage":
        reasons.append("green_coverage_should_not_enter_11")

    if proposal.get("status") == "existing_label_found_mapping_error":
        return ["existing_label_found_no_new_tags_needed"], []

    proposed_path = as_list(proposal.get("proposed_path"))
    new_nodes = as_list(proposal.get("new_nodes"))

    if not proposed_path and not new_nodes:
        reasons.append("empty_proposal")
        return reasons, []

    all_temp_ids = set()
    for nn in new_nodes:
        tid = str(nn.get("temporary_id") or "").strip()
        if tid:
            if tid in all_temp_ids:
                reasons.append(f"duplicate_temporary_id:{tid}")
            all_temp_ids.add(tid)

    prev_level = None
    path_names = []
    for i, entry in enumerate(proposed_path):
        level = entry.get("level")
        try:
            level = int(level)
        except Exception:
            reasons.append(f"invalid_level_at_position_{i}")
            continue

        if level < 1 or level > 4:
            reasons.append(f"level_out_of_range:{level}")
        if prev_level is not None and level != prev_level + 1:
            reasons.append(f"non_continuous_levels:{prev_level}->{level}")
        prev_level = level

        name_cn = str(entry.get("name_cn") or "").strip()
        if not name_cn:
            reasons.append(f"empty_chinese_name_at_level_{level}")
        elif re.match(r"^[\d\W_]+$", name_cn):
            reasons.append(f"invalid_chinese_name:{name_cn}")

        if name_cn in path_names:
            reasons.append(f"duplicate_name_in_path:{name_cn}")
        path_names.append(name_cn)

        name_en = str(entry.get("name_en") or "").strip()
        if not name_en:
            reasons.append(f"empty_english_name_at_level_{level}")
        elif re.match(r"^[a-z]+$", name_en.lower()) and len(name_en) <= 3:
            pass

        parent_ref = str(entry.get("parent_ref") or "").strip()
        if level == 1 and parent_ref:
            reasons.append("level_1_should_not_have_parent_ref")
        if level > 1 and not parent_ref:
            reasons.append(f"missing_parent_ref_at_level_{level}")

        if is_forbidden(name_cn):
            reasons.append(f"forbidden_name:{name_cn}")
        if is_attribute_name(name_cn):
            reasons.append(f"attribute_name_as_object:{name_cn}")

    for nn in new_nodes:
        name_cn = str(nn.get("name_cn") or "").strip()
        name_en = str(nn.get("name_en") or "").strip()
        level = nn.get("level")
        parent_ref = str(nn.get("parent_ref") or "").strip()

        if not name_cn:
            reasons.append(f"new_node_empty_cn:{nn.get('temporary_id')}")
        if not name_en:
            reasons.append(f"new_node_empty_en:{nn.get('temporary_id')}")
        if name_cn and re.match(r"^[\d\W_]+$", name_cn):
            reasons.append(f"new_node_invalid_cn:{name_cn}")
        if name_en and re.search(r"[一-鿿]", name_en):
            reasons.append(f"new_node_en_contains_chinese:{name_en}")
        if level and (level < 1 or level > 4):
            reasons.append(f"new_node_invalid_level:{level}")
        if level and level > 1 and not parent_ref:
            reasons.append(f"new_node_missing_parent_ref:{nn.get('temporary_id')}")
        if is_forbidden(name_cn):
            reasons.append(f"new_node_forbidden:{name_cn}")
        if is_attribute_name(name_cn):
            reasons.append(f"new_node_attribute_as_object:{name_cn}")
        conf = nn.get("direct_parent_confidence")
        if conf is not None and float(conf) < DIRECT_PARENT_THRESHOLD:
            reasons.append(f"new_node_low_confidence:{name_cn}={conf}")

    existing_by_id, existing_by_raw = load_existing_nodes()
    for entry in proposed_path:
        if entry.get("action") == "reuse_existing":
            tid = str(entry.get("tag_id") or "").strip()
            if tid and tid not in existing_by_id and tid not in existing_by_raw:
                reasons.append(f"reused_tag_not_found:{tid}")

    for nn in new_nodes:
        parent_ref = str(nn.get("parent_ref") or "").strip()
        if parent_ref and not parent_ref.startswith("new_temp_"):
            if parent_ref not in existing_by_id and parent_ref not in existing_by_raw:
                if parent_ref not in all_temp_ids:
                    reasons.append(f"parent_ref_not_found:{parent_ref}")

    cycle_check = list(path_names)
    if len(cycle_check) != len(set(cycle_check)):
        reasons.append("cycle_detected_in_path")

    edge_issues = []
    for i, entry in enumerate(proposed_path):
        if entry.get("action") != "create_new":
            continue
        name_cn = entry.get("name_cn", "")
        if entry.get("parent_ref"):
            parent_name = ""
            for prev in proposed_path[:i]:
                if prev.get("tag_id") == entry["parent_ref"] or prev.get("temporary_id") == entry["parent_ref"]:
                    parent_name = prev.get("name_cn", "")
            if parent_name and parent_name == name_cn:
                reasons.append(f"parent_equals_child:{parent_name}")

    return reasons, edge_issues


def is_forbidden(name):
    nl = re.sub(r"\s+", "", str(name or "").lower())
    for fb in FORBIDDEN_NAMES:
        if re.sub(r"\s+", "", fb.lower()) == nl:
            return True
    return False


def is_attribute_name(name):
    nl = re.sub(r"\s+", "", str(name or "").lower())
    for fb in FORBIDDEN_ATTRIBUTE_NAMES:
        if re.sub(r"\s+", "", fb.lower()) == nl:
            return True
    return False


def llm_review_edges(model, processor, proposal):
    proposed_path = as_list(proposal.get("proposed_path"))
    if not proposed_path:
        return [], "empty_path"

    edges = []
    for i in range(1, len(proposed_path)):
        child = proposed_path[i]
        parent = proposed_path[i - 1]
        if child.get("action") == "create_new" or parent.get("action") == "create_new":
            edges.append({
                "edge_index": i - 1,
                "parent": {"name_cn": parent.get("name_cn", ""), "name_en": parent.get("name_en", ""),
                           "level": parent.get("level"), "action": parent.get("action")},
                "child": {"name_cn": child.get("name_cn", ""), "name_en": child.get("name_en", ""),
                          "level": child.get("level"), "action": child.get("action")},
            })

    if not edges:
        return [], "no_new_edges"

    edge_descriptions = []
    for e in edges:
        edge_descriptions.append(
            f"Edge {e['edge_index']}: parent={e['parent']['name_cn']}(L{e['parent']['level']}) "
            f"→ child={e['child']['name_cn']}(L{e['child']['level']})"
        )

    source_obj = proposal.get("source_object") or {}
    prompt = f"""Source object: {source_obj.get('material_name') or ''}
Visual description: {source_obj.get('visual_description') or ''}

Proposed parent-child edges to validate:
{chr(10).join(edge_descriptions)}

For each edge, judge whether it is a valid DIRECT parent-child relationship:
- Is the parent truly a direct hypernym (immediate wider category)?
- Is the gap too large (e.g. 家具类→单人床 skipping intermediate levels)?
- Is it a sibling/similar-object relation instead of parent-child? (e.g. 台扇→台灯 is NOT valid)
- Is it an attribute relation? (e.g. 木质→床 is NOT valid)
- Is it a part/whole relation? (e.g. 床头板→床 is part, not category parent)
- Is it a scene/usage relation? (e.g. 卧室→床 is scene, not category parent)
- Is there a more natural direct parent?

Return JSON only:
{{"edge_reviews": [
  {{"edge_index": 0, "verdict": "legal|illegal|manual_review", "direct_parent_confidence": 0.0_to_1.0, "reason": "简短中文理由"}}
]}}"""

    messages = [
        {"role": "system", "content": [{"type": "text", "text": REVIEW_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]

    try:
        result, raw = _call_llm(model, processor, messages)
        return as_list(result.get("edge_reviews")), "ok"
    except Exception as e:
        return [], f"llm_parse_error:{repr(e)}"


def review_one_proposal(model, processor, proposal):
    det_reasons, _ = deterministic_checks(proposal)

    if det_reasons and any("green_coverage" in r or "existing_label_found" in r for r in det_reasons):
        return {
            "review_status": "approved" if "existing_label_found" in str(det_reasons) else "rejected_invalid_trigger",
            "deterministic_issues": det_reasons,
            "approved_new_nodes": [],
            "rejected_new_nodes": as_list(proposal.get("new_nodes")),
            "approved_path": [],
            "rejection_reasons": det_reasons,
            "manual_review_required": False,
            "note": "Skipped: no new tags needed.",
        }

    edge_reviews, llm_status = [], "not_executed"
    if proposal.get("new_nodes") and proposal.get("status") not in {"skip_green_coverage", "existing_label_found_mapping_error"}:
        edge_reviews, llm_status = llm_review_edges(model, processor, proposal)

    approved_new = []
    rejected_new = []
    manual_review_new = []

    for edge in edge_reviews:
        verdict = edge.get("verdict", "manual_review")
        edge["confidence"] = edge.get("direct_parent_confidence", 0)
        if edge.get("confidence", 0) < DIRECT_PARENT_THRESHOLD and verdict == "legal":
            verdict = "manual_review"
            edge["verdict"] = "manual_review"
            edge["reason"] = (edge.get("reason") or "") + "; confidence below threshold"

    for nn in as_list(proposal.get("new_nodes")):
        nn_name = nn.get("name_cn", "")
        matched = False
        for edge in edge_reviews:
            if edge.get("child", {}).get("name_cn") == nn_name or edge.get("parent", {}).get("name_cn") == nn_name:
                matched = True
                if edge["verdict"] == "legal":
                    approved_new.append(dict(nn, edge_review=edge))
                elif edge["verdict"] == "illegal":
                    rejected_new.append(dict(nn, edge_review=edge))
                else:
                    manual_review_new.append(dict(nn, edge_review=edge))
        if not matched:
            if any(r in str(det_reasons) for r in ["forbidden", "empty_", "invalid_", "attribute_as_object"]):
                rejected_new.append(dict(nn, edge_review={"verdict": "illegal", "reason": str(det_reasons)}))
            else:
                manual_review_new.append(dict(nn, edge_review={"verdict": "manual_review", "reason": "no_llm_review_match"}))

    all_approved = len(approved_new) == len(as_list(proposal.get("new_nodes"))) and len(rejected_new) == 0
    has_rejected = len(rejected_new) > 0
    has_manual = len(manual_review_new) > 0

    if has_rejected and not has_manual:
        review_status = "rejected_invalid_hierarchy"
    elif has_manual:
        review_status = "manual_review"
    elif all_approved and not det_reasons:
        review_status = "approved"
    elif all_approved:
        review_status = "approved_with_normalization"
    else:
        review_status = "manual_review"

    approved_path = []
    for entry in as_list(proposal.get("proposed_path")):
        name_cn = entry.get("name_cn", "")
        rejected_names = {n.get("name_cn", "") for n in rejected_new}
        if name_cn not in rejected_names:
            approved_path.append(entry)

    return {
        "review_status": review_status,
        "deterministic_issues": det_reasons,
        "llm_review_status": llm_status,
        "edge_reviews": edge_reviews,
        "approved_new_nodes": approved_new,
        "rejected_new_nodes": rejected_new,
        "manual_review_new_nodes": manual_review_new,
        "approved_path": approved_path,
        "rejection_reasons": det_reasons + [
            f"edge_{e.get('edge_index')}:{e.get('verdict')}:{e.get('reason')}"
            for e in edge_reviews if e.get("verdict") == "illegal"
        ],
        "manual_review_required": review_status in {"manual_review", "rejected_invalid_hierarchy"},
    }


def main():
    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)

    print("========== 11 Review Gate Missing Object Taxonomy V1 ==========")
    print(f"device={DEVICE}")
    print(f"gpu_name={torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'N/A'}")
    print(f"batch_manifest={BATCH_MANIFEST}")
    print(f"direct_parent_threshold={DIRECT_PARENT_THRESHOLD}")
    print(f"max_new_tokens={MAX_NEW_TOKENS}")
    print()

    any_model_needed = False
    tasks = []
    for row in rows:
        proposal_dir = Path(row["output_dir"]) / "missing_taxonomy_proposal"
        if not proposal_dir.exists():
            continue
        for p in sorted(proposal_dir.glob("*_missing_taxonomy_proposal_02d_v1.json")):
            proposal = load_json(p)
            if proposal.get("status") in {"skip_green_coverage", "existing_label_found_mapping_error"}:
                continue
            if proposal.get("new_nodes"):
                any_model_needed = True
            region_id = proposal.get("region_id", "region_0")
            tasks.append({
                "image_id": row["image_id"],
                "region_id": region_id,
                "proposal_json": p,
                "out_dir": Path(row["output_dir"]) / "missing_taxonomy_review",
            })

    processor = None
    model = None
    if any_model_needed:
        print(f"[1/2] loading Qwen3-VL on {DEVICE} ...")
        processor = AutoProcessor.from_pretrained(str(VLM_MODEL), trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(VLM_MODEL), torch_dtype=VLM_TORCH_DTYPE, device_map="auto", trust_remote_code=True
        )
        model.eval()
        print(f"  VLM device: {next(model.parameters()).device}")
    else:
        print("[1/2] no new nodes to review; model loading skipped")

    counts = Counter()
    outputs = []

    print(f"[2/2] reviewing {len(tasks)} proposals ...")
    for task in tasks:
        task["out_dir"].mkdir(parents=True, exist_ok=True)
        proposal = load_json(task["proposal_json"])
        region_id = task["region_id"]
        image_id = task["image_id"]

        out_path = task["out_dir"] / f"{region_id}_missing_taxonomy_review_11_v1.json"

        try:
            result = review_one_proposal(model, processor, proposal)
            result["image_id"] = image_id
            result["region_id"] = region_id
            result["source_02d_json"] = str(task["proposal_json"])
        except Exception as e:
            result = {
                "image_id": image_id,
                "region_id": region_id,
                "source_02d_json": str(task["proposal_json"]),
                "review_status": "rejected_parse_error",
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "approved_new_nodes": [],
                "rejected_new_nodes": as_list(proposal.get("new_nodes")),
                "approved_path": [],
                "rejection_reasons": [f"parse_error:{repr(e)}"],
                "manual_review_required": True,
            }

        counts[result["review_status"]] += 1
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        outputs.append({
            "image_id": image_id,
            "region_id": region_id,
            "review_status": result["review_status"],
            "output_json": str(out_path),
            "approved_count": len(result.get("approved_new_nodes") or []),
            "rejected_count": len(result.get("rejected_new_nodes") or []),
            "manual_review_count": len(result.get("manual_review_new_nodes") or []),
        })
        print(f"{image_id} {region_id} review={result['review_status']}")

    report = {
        "stage": "11_review_gate_missing_object_taxonomy_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "parameters": {
            "direct_parent_threshold": DIRECT_PARENT_THRESHOLD,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "counts": dict(counts),
        "elapsed_seconds": round(time.time() - started, 2),
        "outputs": outputs,
        "note": "11 reviews 02D proposals. Only approved create_new nodes proceed to stage 12.",
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("done")
    print(json.dumps({"counts": dict(counts), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
