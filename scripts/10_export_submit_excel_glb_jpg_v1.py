from pathlib import Path
import argparse
import json
import math
import re
from collections import Counter

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
DEFAULT_METADATA_JSONL = BASE / "outputs" / "asset_metadata_for_backend_v1.jsonl"
DEFAULT_OUT_DIR = BASE / "outputs" / "submit_excel"
DEFAULT_MATERIAL_TEMPLATE = BASE / "submit_templates" / "物料标签信息表.xlsx"
DEFAULT_TAG_TEMPLATE = BASE / "submit_templates" / "标签模版.xlsx"
DEFAULT_MATERIAL_OUT = DEFAULT_OUT_DIR / "物料标签信息表_GLB_JPG_自动生成.xlsx"
DEFAULT_TAG_OUT = DEFAULT_OUT_DIR / "标签模版_GLB_JPG_自动生成.xlsx"
DEFAULT_DIAGNOSTIC_OUT = DEFAULT_OUT_DIR / "自动标注效果诊断表_GLB_JPG_自动生成.xlsx"

MATERIAL_HEADERS = [
    "物料名称",
    "物料英文名称",
    "对象标签id集",
    "属性标签id集",
    "模型文件名称（带类型后缀）",
    "缩略图名称（带类型后缀-非必填）",
    "物理属性",
]
TAG_HEADERS = ["层级路径ID", "中文名", "英文名"]

SUMMARY_HEADERS = [
    "序号", "图片ID", "区域ID", "模型文件名称", "缩略图名称", "物料名称",
    "02A首选对象名称", "02A总体置信度", "02A四个对象候选名称", "02A候选证据", "02A视觉描述",
    "02C状态", "02C正式标签候选数", "02C解析模式",
    "08决策状态", "是否需人工复核", "最终对象名称", "最终对象标签名称", "最终对象完整路径", "资源库标签覆盖判断",
    "08 Top1最终得分", "08 Top2最终得分", "Top1-Top2差值", "自动匹配阈值", "差值阈值",
    "02C综合置信度", "视觉支持置信度", "名称-标签一致性", "向量匹配度", "名称匹配度",
    "文件名支持度", "细化支持度", "细化加分",
    "最终属性名称及置信度", "最终属性数量", "被拒绝属性及原因", "属性候选数", "属性通过数",
    "属性拒绝数", "属性阈值", "03审核状态", "系统诊断提示",
    "质量(kg)", "密度(kg/m³)", "静摩擦系数", "动摩擦系数",
    "恢复系数", "碰撞体类型", "刚体启用",
    "刚度(N/m)", "线阻尼", "角阻尼",
]

OBJECT_DETAIL_HEADERS = [
    "序号", "图片ID", "区域ID", "模型文件名称", "物料名称",
    "02A候选顺位", "02A候选中文名", "02A候选英文名", "02A候选证据", "候选细化顺位",
    "正式对象标签ID", "正式对象标签中文名", "正式对象标签英文名", "正式标签深度",
    "单名称召回排名", "召回综合分", "向量匹配度", "名称匹配度",
    "视觉支持置信度", "名称-标签一致性", "细化支持度", "文件名支持度", "02C综合置信度",
    "08深度系数", "08细化加分", "08最终得分", "08候选排名", "是否08最终选中",
    "08决策状态", "08最终路径", "02C评分原因", "其他支持名称",
]

ATTRIBUTE_DETAIL_HEADERS = [
    "序号", "图片ID", "区域ID", "模型文件名称", "物料名称",
    "属性标签ID", "属性中文名", "属性英文名", "属性完整路径", "02A候选顺位",
    "02A是否选择", "02B置信度", "03最终结果", "03拒绝原因", "属性阈值", "证据", "来源",
]

RUN_DETAIL_HEADERS = [
    "序号", "图片ID", "区域ID", "模型文件名称", "物料名称",
    "02A文件", "02A存在", "02A JSON解析", "02A候选数",
    "02B文件", "02B存在", "02B状态", "02B属性数",
    "02C文件", "02C存在", "02C状态", "02C解析模式", "02C候选数", "02C错误",
    "03文件", "03存在", "03审核状态", "属性通过数", "属性拒绝数",
    "08文件", "08存在", "08决策状态", "08复核要求", "08 Top1得分", "08差值",
    "09总体复核状态", "去重决策", "输入图片路径",
]


def read_jsonl(path):
    rows = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_load_json(path):
    if not path:
        return None
    try:
        path = Path(path)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def unique_keep_order(xs):
    out, seen = [], set()
    for x in xs:
        sx = str(x or "").strip()
        if sx and sx not in seen:
            seen.add(sx)
            out.append(sx)
    return out


def join_ids(xs, delimiter=","):
    return delimiter.join(unique_keep_order(xs))


def to_float(value, default=None):
    try:
        number = float(value)
        if math.isfinite(number):
            return number
    except Exception:
        pass
    return default


def fmt_score(value):
    value = to_float(value)
    return "" if value is None else round(value, 6)


def compact_text(value, limit=500):
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _yes_no(val):
    if val is None:
        return ""
    if isinstance(val, bool):
        return "是" if val else "否"
    return str(val or "").strip()


MODEL_SOURCE_SUFFIXES = (
    ".glb", ".gltf", ".usda", ".usdc", ".usd", ".fbx", ".obj"
)
IMAGE_SOURCE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def model_filename_to_glb(name_or_path):
    if not name_or_path:
        return ""
    name = Path(str(name_or_path)).name.strip()
    if not name:
        return ""
    if name.lower().endswith(".zip"):
        name = name[:-4]
    lower_name = name.lower()
    for suffix in MODEL_SOURCE_SUFFIXES:
        if lower_name.endswith(suffix):
            stem = name[:-len(suffix)]
            return stem + ".glb"
    return name + ".glb"


def thumbnail_filename_to_jpg(name_or_path=None, model_filename=None):
    model_name = model_filename_to_glb(model_filename or "")
    if model_name:
        return Path(model_name).stem + ".jpg"
    if not name_or_path:
        return ""
    name = Path(str(name_or_path)).name.strip()
    lower_name = name.lower()
    for suffix in IMAGE_SOURCE_SUFFIXES:
        if lower_name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    lower_name = name.lower()
    for suffix in MODEL_SOURCE_SUFFIXES:
        if lower_name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name + ".jpg"


def load_or_create_workbook(template_path, headers):
    try:
        from openpyxl import load_workbook, Workbook
    except Exception as e:
        raise RuntimeError(
            "10_export_submit_excel_v1.py requires openpyxl. Install with: pip install openpyxl"
        ) from e

    template_path = Path(template_path) if template_path else None
    if template_path and template_path.exists():
        wb = load_workbook(template_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
    for col, header in enumerate(headers, start=1):
        ws.cell(row=1, column=col, value=header)
    if ws.max_row >= 2:
        ws.delete_rows(2, ws.max_row - 1)
    return wb, ws


def set_basic_widths(ws, widths):
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width


CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def to_snake_name(name):
    """英文名分隔符统一为下划线：tea table -> tea_table"""
    s = str(name or "").strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


def _clean_en(value):
    """中英混杂（如 Plastic周转箱）返回空，交由调用方继续回退。"""
    s = str(value or "").strip()
    if not s or CJK_RE.search(s):
        return ""
    return to_snake_name(s)


def _get_english_name(record):
    """
    优先从 08 taxonomy 文件提取 final_object_name_en，若失败则回退到 record 直接字段。
    所有空格统一转换为下划线，保证 snake_case 格式；中英混杂的值会被跳过。
    """
    # 1. 尝试从 source_files 获取 08 文件路径
    source_files = record.get("source_files") or {}
    mapping_path = source_files.get("taxonomy_mapping_json")

    # 2. 若路径缺失，则用 image_id / region_id 拼接默认路径
    if not mapping_path:
        image_id = str(record.get("image_id", "")).strip()
        region_id = str(record.get("region_id", "region_0")).strip()
        if image_id:
            mapping_path = BASE / "outputs" / image_id / "taxonomy_attribute_mapping" / f"{region_id}_taxonomy_attribute_mapping_v1.json"

    # 3. 读取 08 JSON 文件
    if mapping_path:
        data = safe_load_json(mapping_path)
        if isinstance(data, dict):
            decision = data.get("object_taxonomy_decision") or data.get("object_taxonomy")
            if isinstance(decision, dict):
                hit = _clean_en(decision.get("final_object_name_en")) or _clean_en(decision.get("final_tag_name_en"))
                if hit:
                    return hit

    # 4. 回退到 record 直接字段
    excel = record.get("excel_export_fields") or {}
    decision = record.get("object_taxonomy_decision") or {}
    img_und = record.get("image_understanding") or {}
    for cand in [
        excel.get("material_name_en"),
        decision.get("final_object_name_en") if isinstance(decision, dict) else None,
        img_und.get("final_object_name_en"),
        img_und.get("corrected_name_en"),
        excel.get("corrected_name_en"),
    ]:
        hit = _clean_en(cand)
        if hit:
            return hit
    return ""


def material_row_from_record(record, delimiter):
    # 物理属性 JSON
    phys = record.get("physical_properties") or {}
    phys_dict = {
        "mass_kg": phys.get("mass_kg"),
        "density_kg_m3": phys.get("density_kg_m3"),
        "static_friction": phys.get("static_friction"),
        "dynamic_friction": phys.get("dynamic_friction"),
        "restitution": phys.get("restitution"),
        "stiffness": phys.get("stiffness_n_m"),
        "linear_damping": phys.get("linear_damping"),
        "angular_damping": phys.get("angular_damping"),
        "collider_type": phys.get("collider_type"),
        "rigidbody_enabled": phys.get("rigidbody_enabled"),
    }
    phys_json = json.dumps(phys_dict, ensure_ascii=False, indent=2)

    english_name = _get_english_name(record)

    f = record.get("excel_export_fields") if isinstance(record.get("excel_export_fields"), dict) else {}
    if not f:
        model_file = model_filename_to_glb(record.get("model_file_ref") or record.get("model_path") or "")
        thumb = thumbnail_filename_to_jpg(
            record.get("thumbnail_path") or record.get("image_path") or "",
            model_file,
        )
        obj_ids = (record.get("object_taxonomy") or {}).get("raw_ids") or []
        attr_ids = ((record.get("attributes") or {}).get("attribute_tag_id_set") or [])
        name = ((record.get("image_understanding") or {}).get("primary_object_name") or record.get("external_model_id") or "")
        return [name, english_name, join_ids(expand_object_ids(obj_ids), delimiter), join_ids(attr_ids, delimiter), model_file, thumb, phys_json]

    model_file = model_filename_to_glb(
        f.get("model_file_name")
        or record.get("model_file_ref")
        or record.get("model_path")
        or ""
    )
    thumb = thumbnail_filename_to_jpg(
        f.get("thumbnail_file_name")
        or record.get("thumbnail_path")
        or record.get("image_path")
        or "",
        model_file,
    )
    return [
        f.get("material_name") or "",
        english_name,
        join_ids(expand_object_ids(f.get("object_tag_id_set")), delimiter),
        join_ids(f.get("attribute_tag_id_set"), delimiter),
        model_file,
        thumb,
        phys_json,
    ]


_TAG_PATH_CACHE = {}

def _load_tag_paths():
    """加载 tag_index，建 raw_id -> path_raw_ids（根到叶）"""
    global _TAG_PATH_CACHE
    if _TAG_PATH_CACHE:
        return _TAG_PATH_CACHE
    from pathlib import Path as _P
    idx = _P("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1/tag_index/tag_tree_nodes_v1.jsonl")
    if not idx.exists():
        return _TAG_PATH_CACHE
    by_raw = {}
    for line in idx.open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        rid = str(r.get("raw_id") or "").strip()
        if not rid:
            continue
        pr = [str(x) for x in (r.get("path_raw_ids") or []) if str(x).strip()]
        if rid not in pr:
            pr = pr + [rid]
        by_raw[rid] = pr
    _TAG_PATH_CACHE = by_raw
    return _TAG_PATH_CACHE


def expand_object_ids(id_set):
    """把叶子 tag_id 展开成 根->叶 的完整 ID 链（去重、保序）"""
    paths = _load_tag_paths()
    out = []
    seen = set()
    for x in (id_set or []):
        tid = str(x or "").strip()
        if not tid:
            continue
        chain = paths.get(tid) or [tid]
        for c in chain:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def tag_candidate_from_record(record):
    f = record.get("excel_export_fields") if isinstance(record.get("excel_export_fields"), dict) else {}
    cand = f.get("new_object_tag_candidate") if isinstance(f.get("new_object_tag_candidate"), dict) else {}
    if not cand.get("need_create"):
        return None
    parent_path_id = str(cand.get("parent_path_id") or "").strip()
    name_cn = str(cand.get("name_cn") or "").strip()
    name_en = str(cand.get("name_en") or "").strip()
    if not parent_path_id or not name_cn:
        return None
    return [parent_path_id, name_cn, name_en]


def first_existing(candidates):
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return Path(candidate)
    return Path(candidates[0]) if candidates else None


def infer_output_dir(record):
    source_files = record.get("source_files") if isinstance(record.get("source_files"), dict) else {}
    mapping_path = source_files.get("taxonomy_mapping_json")
    if mapping_path:
        p = Path(mapping_path)
        if p.parent.name == "taxonomy_attribute_mapping":
            return p.parent.parent
    final_summary = source_files.get("final_summary_json")
    if final_summary:
        return Path(final_summary).parent
    image_id = str(record.get("image_id") or "").strip()
    return BASE / "outputs" / image_id


def resolve_stage_paths(record):
    source_files = record.get("source_files") if isinstance(record.get("source_files"), dict) else {}
    output_dir = infer_output_dir(record)
    region_id = str(record.get("region_id") or "region_0")

    p02a = first_existing([
        source_files.get("vlm_json"),
        output_dir / "vlm_outputs" / f"{region_id}_vlm_semantic_02a_v1.json",
        output_dir / "vlm_outputs" / f"{region_id}_vlm_semantic_v1.json",
    ])
    p02b = first_existing([
        output_dir / "attribute_confidence" / f"{region_id}_attribute_confidence_02b_v1.json",
        output_dir / "attribute_confidence" / f"{region_id}_attribute_confidence_v1.json",
    ])
    p02c = first_existing([
        output_dir / "object_candidate_confidence" / f"{region_id}_object_candidate_confidence_02c_v1.json",
    ])
    p03 = first_existing([
        source_files.get("review_json"),
        output_dir / "review_gate" / f"{region_id}_review_gate_v1.json",
    ])
    p08 = first_existing([
        source_files.get("taxonomy_mapping_json"),
        output_dir / "taxonomy_attribute_mapping" / f"{region_id}_taxonomy_attribute_mapping_v1.json",
    ])
    return {
        "output_dir": output_dir,
        "02a": p02a,
        "02b": p02b,
        "02c": p02c,
        "03": p03,
        "08": p08,
    }


def parsed_02a(obj):
    if not isinstance(obj, dict):
        return {}
    parsed = obj.get("parsed")
    return parsed if isinstance(parsed, dict) else obj


def candidate_display(item):
    if not isinstance(item, dict):
        return str(item or "").strip()
    cn = str(item.get("name_cn") or "").strip()
    en = str(item.get("name_en") or "").strip()
    rank = item.get("specificity_rank")
    name = cn or en
    if cn and en:
        name = f"{cn} / {en}"
    return f"{rank}. {name}" if rank else name


def candidate_evidence_display(item):
    if not isinstance(item, dict):
        return ""
    rank = item.get("specificity_rank")
    evidence = str(item.get("evidence") or "").strip()
    return f"{rank}. {evidence}" if rank else evidence


def attribute_name(item, fallback=""):
    if not isinstance(item, dict):
        return fallback
    return str(item.get("name_cn") or item.get("name") or item.get("name_en") or fallback or "").strip()


def attribute_id(item):
    if not isinstance(item, dict):
        return str(item or "").strip()
    return str(item.get("tag_id") or item.get("raw_id") or item.get("id") or "").strip()


def attribute_path(item):
    if not isinstance(item, dict):
        return ""
    path = item.get("path")
    if isinstance(path, list):
        return " → ".join(str(x) for x in path if str(x).strip())
    return str(path or "").strip()


def format_attribute_summary(items):
    parts = []
    for item in as_list(items):
        if not isinstance(item, dict):
            continue
        name = attribute_name(item, attribute_id(item))
        confidence = to_float(item.get("confidence"))
        parts.append(f"{name} ({confidence:.2f})" if confidence is not None else name)
    return "；".join(parts)


def format_rejected_summary(items, name_map=None):
    name_map = name_map or {}
    parts = []
    for item in as_list(items):
        if not isinstance(item, dict):
            continue
        tid = attribute_id(item)
        name = attribute_name(item, name_map.get(tid) or tid)
        confidence = to_float(item.get("confidence"))
        reason = str(item.get("reason") or "").strip()
        score_text = f"{confidence:.2f}" if confidence is not None else "无分数"
        parts.append(f"{name} ({score_text}; {reason})")
    return "；".join(parts)


def build_diagnostic_payload(record, index):
    paths = resolve_stage_paths(record)
    obj02a = safe_load_json(paths["02a"]) or {}
    obj02b = safe_load_json(paths["02b"]) or {}
    obj02c = safe_load_json(paths["02c"]) or {}
    obj03 = safe_load_json(paths["03"]) or {}
    obj08 = safe_load_json(paths["08"]) or {}

    p02a = parsed_02a(obj02a)
    decision = obj08.get("object_taxonomy_decision") or obj08.get("object_taxonomy") or {}
    if not isinstance(decision, dict):
        decision = {}
    top_candidates = [x for x in as_list(decision.get("top_candidates")) if isinstance(x, dict)]
    top1 = top_candidates[0] if top_candidates else (decision.get("selected_name_tag_pair") or {})
    top2 = top_candidates[1] if len(top_candidates) >= 2 else {}
    selected_pair = decision.get("selected_name_tag_pair") if isinstance(decision.get("selected_name_tag_pair"), dict) else top1

    final_attrs = as_list(obj03.get("database_attribute_tags"))
    if not final_attrs:
        final_attrs = as_list((record.get("attributes") or {}).get("database_attribute_tags"))
    rejected_attrs = as_list(obj03.get("rejected_attribute_tags"))
    gate = obj03.get("attribute_confidence_gate") if isinstance(obj03.get("attribute_confidence_gate"), dict) else {}

    attr02a = [x for x in as_list(p02a.get("database_attribute_tags")) if isinstance(x, dict)]
    attr_name_map = {attribute_id(x): attribute_name(x) for x in attr02a if attribute_id(x)}
    attr02b_rows = [x for x in as_list(obj02b.get("attribute_confidences")) if isinstance(x, dict)]
    attr02b_map = {attribute_id(x): x for x in attr02b_rows if attribute_id(x)}
    accepted_map = {attribute_id(x): x for x in final_attrs if isinstance(x, dict) and attribute_id(x)}
    rejected_map = {attribute_id(x): x for x in rejected_attrs if isinstance(x, dict) and attribute_id(x)}

    candidates02a = [x for x in as_list(p02a.get("object_name_candidates")) if isinstance(x, dict)]
    pair_scores = [x for x in as_list(obj02c.get("pair_scores")) if isinstance(x, dict)]
    official_candidates = [x for x in as_list(obj02c.get("official_tag_candidates")) if isinstance(x, dict)]

    excel_fields = record.get("excel_export_fields") if isinstance(record.get("excel_export_fields"), dict) else {}
    image_understanding = record.get("image_understanding") if isinstance(record.get("image_understanding"), dict) else {}

    corrected_name_en = excel_fields.get("corrected_name_en") or image_understanding.get("corrected_name_en")
    if corrected_name_en and candidates02a:
        candidates02a[0]["name_en"] = corrected_name_en
    taxonomy_review = record.get("taxonomy_review") if isinstance(record.get("taxonomy_review"), dict) else {}
    dedup = record.get("milvus_dedup") if isinstance(record.get("milvus_dedup"), dict) else {}

    material_name = str(excel_fields.get("material_name") or image_understanding.get("final_object_name_cn") or image_understanding.get("primary_object_name") or record.get("external_model_id") or "")
    model_file = model_filename_to_glb(
        excel_fields.get("model_file_name")
        or record.get("model_file_ref")
        or record.get("model_path")
        or ""
    )
    thumbnail = thumbnail_filename_to_jpg(
        excel_fields.get("thumbnail_file_name")
        or record.get("thumbnail_path")
        or record.get("image_path")
        or "",
        model_file,
    )
    path_names = decision.get("path") or decision.get("matched_existing_path") or (record.get("object_taxonomy") or {}).get("path") or []
    taxonomy_coverage = (
        record.get("taxonomy_coverage")
        or (record.get("object_taxonomy") or {}).get("taxonomy_coverage")
        or excel_fields.get("taxonomy_coverage")
        or decision.get("taxonomy_coverage")
        or {}
    )
    if not isinstance(taxonomy_coverage, dict):
        taxonomy_coverage = {}
    coverage_status = str(taxonomy_coverage.get("status") or "未计算").strip()

    thresholds = obj08.get("thresholds") if isinstance(obj08.get("thresholds"), dict) else {}
    decision_rule = decision.get("decision_rule") if isinstance(decision.get("decision_rule"), dict) else {}
    rule_thresholds = decision_rule if isinstance(decision_rule, dict) else {}

    top1_score = to_float(top1.get("final_score"))
    top2_score = to_float(top2.get("final_score"))
    margin = to_float(decision.get("top1_top2_margin"))
    if margin is None and top1_score is not None and top2_score is not None:
        margin = top1_score - top2_score

    match_threshold = to_float(thresholds.get("object_match_threshold"), to_float(rule_thresholds.get("match_threshold")))
    margin_threshold = to_float(thresholds.get("object_top1_top2_margin"), to_float(rule_thresholds.get("top1_top2_margin")))

    phys = record.get("physical_properties") or {}

    diagnostic_messages = []
    status02c = str(obj02c.get("status") or ("missing" if not paths["02c"].exists() else "unknown"))
    status08 = str(decision.get("status") or "missing")
    if status02c not in {"ok", "partial_pair_score_output"}:
        diagnostic_messages.append(f"02C状态={status02c}")
    if status08 != "matched_existing_path":
        diagnostic_messages.append(f"对象需复核={status08}")
    if margin is not None and margin_threshold is not None and margin < margin_threshold:
        diagnostic_messages.append("Top1/Top2差距不足")
    if top1_score is not None and match_threshold is not None and top1_score < match_threshold:
        diagnostic_messages.append("Top1得分未达自动匹配阈值")
    rejected_count = len(rejected_attrs)
    if rejected_count:
        diagnostic_messages.append(f"{rejected_count}个属性被03拒绝")
    if not final_attrs:
        diagnostic_messages.append("无最终属性")
    if coverage_status in {"资源库可能没有类似标签", "资源库大概率没有类似标签"}:
        diagnostic_messages.append(coverage_status)
    if not diagnostic_messages:
        diagnostic_messages.append("链路状态正常；仍需人工抽样核验语义正确性")

    summary_row = [
        index, record.get("image_id"), record.get("region_id"), model_file, thumbnail, material_name,
        p02a.get("primary_object_name") or image_understanding.get("primary_object_name"),
        fmt_score(p02a.get("confidence") or image_understanding.get("confidence")),
        "\n".join(candidate_display(x) for x in candidates02a),
        "\n".join(candidate_evidence_display(x) for x in candidates02a),
        p02a.get("visual_description") or image_understanding.get("description"),
        status02c, len(pair_scores or official_candidates), obj02c.get("json_parse_mode"),
        status08, bool(decision.get("review_required") or taxonomy_review.get("manual_review_required")),
        decision.get("final_object_name_cn") or image_understanding.get("final_object_name_cn"),
        decision.get("final_tag_name_cn") or image_understanding.get("final_tag_name_cn"),
        " → ".join(str(x) for x in path_names if str(x).strip()),
        coverage_status,
        fmt_score(top1_score), fmt_score(top2_score), fmt_score(margin), fmt_score(match_threshold), fmt_score(margin_threshold),
        fmt_score(selected_pair.get("stage02c_confidence")), fmt_score(selected_pair.get("visual_support_confidence")),
        fmt_score(selected_pair.get("name_tag_consistency")), fmt_score(selected_pair.get("embedding_similarity")),
        fmt_score(selected_pair.get("name_similarity")), fmt_score(selected_pair.get("filename_support")),
        fmt_score(selected_pair.get("specificity_support")), fmt_score(selected_pair.get("specificity_bonus")),
        format_attribute_summary(final_attrs), len(final_attrs), format_rejected_summary(rejected_attrs, attr_name_map),
        gate.get("candidate_count", len(set(attr02b_map) | set(accepted_map) | set(rejected_map))),
        gate.get("accepted_count", len(final_attrs)), gate.get("rejected_count", len(rejected_attrs)),
        fmt_score(gate.get("threshold")), obj03.get("review_status"), "；".join(diagnostic_messages),
        fmt_score(phys.get("mass_kg")), fmt_score(phys.get("density_kg_m3")),
        fmt_score(phys.get("static_friction")), fmt_score(phys.get("dynamic_friction")),
        fmt_score(phys.get("restitution")),
        phys.get("collider_type") or "",
        _yes_no(phys.get("rigidbody_enabled")),
        fmt_score(phys.get("stiffness_n_m")),
        fmt_score(phys.get("linear_damping")),
        fmt_score(phys.get("angular_damping")),
    ]

    object_rows = []
    ranked_map = {}
    for rank, item in enumerate(top_candidates, start=1):
        key = str(item.get("tag_node_id") or item.get("tag_id") or "")
        ranked_map[key] = (rank, item)
    selected_key = str(selected_pair.get("tag_node_id") or selected_pair.get("tag_id") or "")

    for pair in pair_scores or official_candidates:
        key = str(pair.get("tag_node_id") or pair.get("tag_id") or "")
        rank08, scored08 = ranked_map.get(key, (None, {}))
        merged = dict(pair)
        merged.update({k: v for k, v in scored08.items() if v is not None})
        supports = []
        for support in as_list(pair.get("supporting_object_names")):
            if not isinstance(support, dict):
                continue
            n = support.get("name_cn") or support.get("name_en")
            if n:
                supports.append(f"{n}({to_float(support.get('recall_score'), 0):.3f})")
        object_rows.append([
            index, record.get("image_id"), record.get("region_id"), model_file, material_name,
            merged.get("candidate_index"), merged.get("candidate_name_cn"), merged.get("candidate_name_en"),
            merged.get("candidate_evidence"), merged.get("candidate_specificity_rank"),
            merged.get("tag_id"), merged.get("tag_name_cn"), merged.get("tag_name_en"), merged.get("tag_depth"),
            merged.get("retrieval_rank_for_name"), fmt_score(merged.get("recall_score")),
            fmt_score(merged.get("embedding_similarity")), fmt_score(merged.get("name_similarity")),
            fmt_score(merged.get("visual_support_confidence")), fmt_score(merged.get("name_tag_consistency")),
            fmt_score(merged.get("specificity_support")), fmt_score(merged.get("filename_support")),
            fmt_score(merged.get("stage02c_confidence")), fmt_score(merged.get("depth_factor")),
            fmt_score(merged.get("specificity_bonus")), fmt_score(merged.get("final_score")), rank08,
            bool(key and key == selected_key and status08 in {"matched_existing_path", "broad_match"}),
            status08, " → ".join(str(x) for x in path_names if str(x).strip()),
            merged.get("reason"), "；".join(supports),
        ])

    attr_rows = []
    ordered_ids = unique_keep_order(
        [attribute_id(x) for x in attr02a]
        + list(attr02b_map.keys())
        + list(accepted_map.keys())
        + list(rejected_map.keys())
    )
    attr02a_order = {attribute_id(x): i for i, x in enumerate(attr02a, start=1) if attribute_id(x)}
    for tid in ordered_ids:
        source_item = accepted_map.get(tid) or rejected_map.get(tid) or next((x for x in attr02a if attribute_id(x) == tid), {})
        score_item = attr02b_map.get(tid) or {}
        rejected_item = rejected_map.get(tid) or {}
        accepted = tid in accepted_map
        name = attribute_name(source_item, attr_name_map.get(tid) or tid)
        name_en = str(source_item.get("name_en") or "") if isinstance(source_item, dict) else ""
        path_text = attribute_path(source_item) or str(rejected_item.get("path") or "")
        evidence = ""
        for obj in [accepted_map.get(tid), rejected_map.get(tid), score_item, source_item]:
            if isinstance(obj, dict) and obj.get("evidence"):
                evidence = str(obj.get("evidence"))
                break
        attr_rows.append([
            index, record.get("image_id"), record.get("region_id"), model_file, material_name,
            tid, name, name_en, path_text, attr02a_order.get(tid), tid in attr02a_order,
            fmt_score(score_item.get("confidence") if isinstance(score_item, dict) else None),
            "保留" if accepted else "拒绝", rejected_item.get("reason") if isinstance(rejected_item, dict) else "",
            fmt_score(gate.get("threshold")), evidence,
            (accepted_map.get(tid) or rejected_map.get(tid) or {}).get("source") if isinstance((accepted_map.get(tid) or rejected_map.get(tid) or {}), dict) else "",
        ])

    run_row = [
        index, record.get("image_id"), record.get("region_id"), model_file, material_name,
        str(paths["02a"] or ""), bool(paths["02a"] and paths["02a"].exists()), obj02a.get("json_parse_ok"), len(candidates02a),
        str(paths["02b"] or ""), bool(paths["02b"] and paths["02b"].exists()), obj02b.get("status"), len(attr02b_rows),
        str(paths["02c"] or ""), bool(paths["02c"] and paths["02c"].exists()), status02c, obj02c.get("json_parse_mode"),
        len(pair_scores or official_candidates), compact_text(obj02c.get("error"), 300),
        str(paths["03"] or ""), bool(paths["03"] and paths["03"].exists()), obj03.get("review_status"),
        len(final_attrs), len(rejected_attrs),
        str(paths["08"] or ""), bool(paths["08"] and paths["08"].exists()), status08,
        bool(decision.get("review_required")), fmt_score(top1_score), fmt_score(margin),
        taxonomy_review.get("review_status"), dedup.get("decision"),
        (record.get("source_files") or {}).get("input_image_path"),
    ]

    return {
        "summary_row": summary_row,
        "object_rows": object_rows,
        "attribute_rows": attr_rows,
        "run_row": run_row,
        "status08": status08,
        "status02c": status02c,
        "top1_score": top1_score,
        "margin": margin,
        "accepted_attributes": len(final_attrs),
        "rejected_attributes": len(rejected_attrs),
        "manual_review": bool(decision.get("review_required") or taxonomy_review.get("manual_review_required")),
        "coverage_status": coverage_status,
    }


def apply_diagnostic_style(wb):
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.formatting.rule import ColorScaleRule, CellIsRule, FormulaRule
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    thin_gray = Side(style="thin", color="D9E2F3")
    border = Border(left=thin_gray, right=thin_gray, top=thin_gray, bottom=thin_gray)

    width_maps = {
        "综合诊断": {
            1: 8, 2: 34, 3: 12, 4: 34, 5: 30, 6: 24, 7: 22, 8: 14, 9: 36, 10: 42, 11: 36,
            12: 22, 13: 15, 14: 18, 15: 25, 16: 16, 17: 24, 18: 24, 19: 38,
            20: 28, 21: 15, 22: 15, 23: 15, 24: 15, 25: 15, 26: 16, 27: 16, 28: 16,
            29: 15, 30: 15, 31: 15, 32: 15, 33: 15, 34: 48, 35: 14, 36: 52, 37: 14,
            38: 14, 39: 14, 40: 14, 41: 18, 42: 44,
            43: 12, 44: 14, 45: 14, 46: 14, 47: 12, 48: 14, 49: 12,
            50: 14, 51: 12, 52: 12,
        },
        "对象候选明细": {1: 8, 2: 34, 3: 12, 4: 34, 5: 24, 6: 12, 7: 22, 8: 24, 9: 36, 10: 14,
                     11: 22, 12: 24, 13: 24, 14: 12, 15: 14, 16: 14, 17: 14, 18: 14, 19: 16,
                     20: 16, 21: 14, 22: 14, 23: 16, 24: 14, 25: 14, 26: 14, 27: 12, 28: 14,
                     29: 24, 30: 38, 31: 28, 32: 40},
        "属性明细": {1: 8, 2: 34, 3: 12, 4: 34, 5: 24, 6: 22, 7: 22, 8: 22, 9: 42, 10: 14,
                 11: 14, 12: 14, 13: 14, 14: 32, 15: 14, 16: 36, 17: 24},
        "运行诊断": {1: 8, 2: 34, 3: 12, 4: 34, 5: 24, 6: 55, 7: 12, 8: 14, 9: 12,
                 10: 55, 11: 12, 12: 20, 13: 12, 14: 55, 15: 12, 16: 22, 17: 18, 18: 12,
                 19: 42, 20: 55, 21: 12, 22: 18, 23: 14, 24: 14, 25: 55, 26: 12, 27: 24,
                 28: 14, 29: 14, 30: 14, 31: 20, 32: 24, 33: 60},
    }

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        ws.row_dimensions[1].height = 34
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = border
        for col_idx, width in width_maps.get(ws.title, {}).items():
            ws.column_dimensions[get_column_letter(col_idx)].width = width
        if ws.max_row >= 2 and ws.max_column >= 1:
            table_name = {
                "综合诊断": "DiagnosticSummaryTable",
                "对象候选明细": "ObjectCandidateDetailTable",
                "属性明细": "AttributeDetailTable",
                "运行诊断": "RunDiagnosticTable",
            }[ws.title]
            table = Table(displayName=table_name, ref=ws.dimensions)
            table.tableStyleInfo = TableStyleInfo(
                name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False,
                showRowStripes=True, showColumnStripes=False,
            )
            ws.add_table(table)

    summary = wb["综合诊断"]
    if summary.max_row >= 2:
        for col in [21, 22, 23, 26, 27, 28, 29, 30, 31, 32, 33]:
            letter = get_column_letter(col)
            summary.conditional_formatting.add(
                f"{letter}2:{letter}{summary.max_row}",
                ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                               mid_type="num", mid_value=0.6, mid_color="FFEB84",
                               end_type="num", end_value=1, end_color="63BE7B")
            )
        coverage_col = get_column_letter(20)
        summary.conditional_formatting.add(
            f"{coverage_col}2:{coverage_col}{summary.max_row}",
            FormulaRule(
                formula=[f'${coverage_col}2="资源库有类似标签"'],
                fill=PatternFill("solid", fgColor="C6EFCE"),
            ),
        )
        summary.conditional_formatting.add(
            f"{coverage_col}2:{coverage_col}{summary.max_row}",
            FormulaRule(
                formula=[f'${coverage_col}2="资源库可能没有类似标签"'],
                fill=PatternFill("solid", fgColor="F4B183"),
            ),
        )
        summary.conditional_formatting.add(
            f"{coverage_col}2:{coverage_col}{summary.max_row}",
            FormulaRule(
                formula=[f'${coverage_col}2="资源库大概率没有类似标签"'],
                fill=PatternFill("solid", fgColor="F8696B"),
            ),
        )

        status_col = get_column_letter(15)
        summary.conditional_formatting.add(
            f"{status_col}2:{status_col}{summary.max_row}",
            FormulaRule(formula=[f'${status_col}2="matched_existing_path"'], fill=PatternFill("solid", fgColor="C6EFCE"))
        )
        summary.conditional_formatting.add(
            f"{status_col}2:{status_col}{summary.max_row}",
            FormulaRule(formula=[f'LEFT(${status_col}2,7)="pending"'], fill=PatternFill("solid", fgColor="FFC7CE"))
        )
        summary.conditional_formatting.add(
            f"{status_col}2:{status_col}{summary.max_row}",
            FormulaRule(formula=[f'${status_col}2="broad_match"'], fill=PatternFill("solid", fgColor="FFEB9C"))
        )

    obj = wb["对象候选明细"]
    if obj.max_row >= 2:
        for col in range(16, 27):
            letter = get_column_letter(col)
            obj.conditional_formatting.add(
                f"{letter}2:{letter}{obj.max_row}",
                ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                               mid_type="num", mid_value=0.6, mid_color="FFEB84",
                               end_type="num", end_value=1, end_color="63BE7B")
            )
        selected_col = get_column_letter(28)
        obj.conditional_formatting.add(
            f"{selected_col}2:{selected_col}{obj.max_row}",
            FormulaRule(formula=[f'${selected_col}2=TRUE'], fill=PatternFill("solid", fgColor="C6EFCE"))
        )

    attrs = wb["属性明细"]
    if attrs.max_row >= 2:
        result_col = get_column_letter(13)
        attrs.conditional_formatting.add(
            f"{result_col}2:{result_col}{attrs.max_row}",
            FormulaRule(formula=[f'${result_col}2="保留"'], fill=PatternFill("solid", fgColor="C6EFCE"))
        )
        attrs.conditional_formatting.add(
            f"{result_col}2:{result_col}{attrs.max_row}",
            FormulaRule(formula=[f'${result_col}2="拒绝"'], fill=PatternFill("solid", fgColor="FFC7CE"))
        )
        score_col = get_column_letter(12)
        attrs.conditional_formatting.add(
            f"{score_col}2:{score_col}{attrs.max_row}",
            ColorScaleRule(start_type="num", start_value=0, start_color="F8696B",
                           mid_type="num", mid_value=0.8, mid_color="FFEB84",
                           end_type="num", end_value=1, end_color="63BE7B")
        )


def create_diagnostic_workbook(records, output_path):
    try:
        from openpyxl import Workbook
    except Exception as e:
        raise RuntimeError("Diagnostic Excel export requires openpyxl.") from e

    wb = Workbook()
    default_ws = wb.active
    wb.remove(default_ws)
    sheets = {
        "综合诊断": wb.create_sheet("综合诊断"),
        "对象候选明细": wb.create_sheet("对象候选明细"),
        "属性明细": wb.create_sheet("属性明细"),
        "运行诊断": wb.create_sheet("运行诊断"),
    }
    sheets["综合诊断"].append(SUMMARY_HEADERS)
    sheets["对象候选明细"].append(OBJECT_DETAIL_HEADERS)
    sheets["属性明细"].append(ATTRIBUTE_DETAIL_HEADERS)
    sheets["运行诊断"].append(RUN_DETAIL_HEADERS)

    counts = Counter()
    top1_scores = []
    margins = []
    for index, record in enumerate(records, start=1):
        payload = build_diagnostic_payload(record, index)
        sheets["综合诊断"].append(payload["summary_row"])
        for row in payload["object_rows"]:
            sheets["对象候选明细"].append(row)
        for row in payload["attribute_rows"]:
            sheets["属性明细"].append(row)
        sheets["运行诊断"].append(payload["run_row"])

        counts["records"] += 1
        counts[f"object:{payload['status08']}"] += 1
        counts[f"02c:{payload['status02c']}"] += 1
        counts["manual_review"] += int(payload["manual_review"])
        counts[f"coverage:{payload['coverage_status']}"] += 1
        counts["accepted_attributes"] += payload["accepted_attributes"]
        counts["rejected_attributes"] += payload["rejected_attributes"]
        if payload["top1_score"] is not None:
            top1_scores.append(payload["top1_score"])
        if payload["margin"] is not None:
            margins.append(payload["margin"])

    apply_diagnostic_style(wb)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return {
        "diagnostic_rows": counts["records"],
        "object_candidate_detail_rows": sheets["对象候选明细"].max_row - 1,
        "attribute_detail_rows": sheets["属性明细"].max_row - 1,
        "manual_review_rows": counts["manual_review"],
        "accepted_attributes": counts["accepted_attributes"],
        "rejected_attributes": counts["rejected_attributes"],
        "average_top1_score": round(sum(top1_scores) / len(top1_scores), 6) if top1_scores else None,
        "average_top1_top2_margin": round(sum(margins) / len(margins), 6) if margins else None,
        "coverage_status_counts": {
            key.split("coverage:", 1)[1]: value
            for key, value in counts.items()
            if key.startswith("coverage:")
        },
        "status_counts": {k: v for k, v in counts.items() if k.startswith("object:") or k.startswith("02c:")},
    }


def main():
    parser = argparse.ArgumentParser(description="Export GLB + JPG submission Excel files without modifying the frozen USD exporter.")
    parser.add_argument("--metadata-jsonl", default=str(DEFAULT_METADATA_JSONL), help="09 output asset_metadata_for_backend_v1.jsonl")
    parser.add_argument("--material-template", default=str(DEFAULT_MATERIAL_TEMPLATE), help="物料标签信息表 template xlsx")
    parser.add_argument("--tag-template", default=str(DEFAULT_TAG_TEMPLATE), help="标签模版 template xlsx")
    parser.add_argument("--material-out", default=str(DEFAULT_MATERIAL_OUT))
    parser.add_argument("--tag-out", default=str(DEFAULT_TAG_OUT))
    parser.add_argument("--diagnostic-out", default=str(DEFAULT_DIAGNOSTIC_OUT), help="额外的效果诊断 Excel")
    parser.add_argument("--id-delimiter", default=",", help="Delimiter for id sets in Excel cells")
    parser.add_argument("--dedupe-material-by-model", action="store_true", help="Keep only first row for each model file name")
    args = parser.parse_args()

    records = read_jsonl(args.metadata_jsonl)
    out_material = Path(args.material_out)
    out_tag = Path(args.tag_out)
    out_diagnostic = Path(args.diagnostic_out)
    out_material.parent.mkdir(parents=True, exist_ok=True)
    out_tag.parent.mkdir(parents=True, exist_ok=True)
    out_diagnostic.parent.mkdir(parents=True, exist_ok=True)

    material_wb, material_ws = load_or_create_workbook(args.material_template, MATERIAL_HEADERS)
    tag_wb, tag_ws = load_or_create_workbook(args.tag_template, TAG_HEADERS)

    counts = Counter()
    seen_models = set()
    diagnostic_records = []
    for r in records:
        row = material_row_from_record(r, args.id_delimiter)
        # 新顺序: [中文名, 英文名, 对象标签, 属性标签, 模型文件, 缩略图, 物理属性]
        model_name = row[4]  # 模型文件名位于索引4（第5列）
        if args.dedupe_material_by_model and model_name:
            if model_name in seen_models:
                counts["skip_duplicate_model"] += 1
                continue
            seen_models.add(model_name)
        material_ws.append(row)
        diagnostic_records.append(r)
        counts["material_rows"] += 1

    seen_tags = set()
    for r in diagnostic_records:
        cand = tag_candidate_from_record(r)
        if not cand:
            continue
        key = tuple(cand)
        if key in seen_tags:
            counts["skip_duplicate_new_tag"] += 1
            continue
        seen_tags.add(key)
        tag_ws.append(cand)
        counts["new_tag_rows"] += 1

    set_basic_widths(material_ws, {"A": 24, "B": 28, "C": 38, "D": 38, "E": 36, "F": 36, "G": 60})
    set_basic_widths(tag_ws, {"A": 48, "B": 24, "C": 28})

    material_wb.save(out_material)
    tag_wb.save(out_tag)
    diagnostic_stats = create_diagnostic_workbook(diagnostic_records, out_diagnostic)

    report = {
        "metadata_jsonl": str(args.metadata_jsonl),
        "material_out": str(out_material),
        "tag_out": str(out_tag),
        "diagnostic_out": str(out_diagnostic),
        "counts": dict(counts),
        "diagnostic_stats": diagnostic_stats,
        "model_delivery_format": "glb",
        "thumbnail_delivery_format": "jpg",
        "pairing_rule": "same basename: xxx.glb <-> xxx.jpg",
        "diagnostic_sheets": ["综合诊断", "对象候选明细", "属性明细", "运行诊断"],
        "note": (
            "This is the independent GLB+JPG exporter. It keeps the frozen USD exporter unchanged and enforces the filename contract xxx.glb <-> xxx.jpg. The diagnostic workbook joins 02A/02B/02C/03/08/09 "
            "outputs to expose object names, official tag names, confidence components, final 08 scores, accepted/rejected attributes, "
            "thresholds, margins, statuses, and source-file diagnostics. It supports effect inspection but does not itself assert ground-truth accuracy."
        ),
    }
    report_path = out_material.parent / "10_export_submit_excel_glb_jpg_report_v1.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()