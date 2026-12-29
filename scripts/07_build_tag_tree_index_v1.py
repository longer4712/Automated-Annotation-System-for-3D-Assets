from pathlib import Path
import os
import sys
import json
import time
import hashlib
from collections import Counter, defaultdict

import numpy as np
import torch

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
TAG_JSON = Path(os.environ.get("TAG_CATEGORY_JSON", "/home/frontop/tag_category.json"))
TAG_INDEX_DIR = BASE / "tag_index"
NODES_JSONL = TAG_INDEX_DIR / "tag_tree_nodes_v1.jsonl"
EMBEDDINGS_NPY = TAG_INDEX_DIR / "tag_tree_embeddings_v1.npy"
SUMMARY_JSON = TAG_INDEX_DIR / "tag_tree_index_summary_v1.json"
REPORT = BASE / "logs" / "07_build_tag_tree_index_report_v1.json"

EMB_CODE = Path(os.environ.get("QWEN3VL_EMB_CODE", "/home/frontop/Qwen3-VL-Embedding"))
EMB_MODEL = Path(os.environ.get("QWEN3VL_EMB_MODEL", "/home/frontop/models/Qwen3-VL-Embedding-8B"))
BATCH_SIZE = int(os.environ.get("TAG_EMBED_BATCH_SIZE", "16"))
SKIP_EMBEDDING = os.environ.get("SKIP_TAG_EMBEDDING", "0") == "1"
# v2: only OBJECT nodes are used for automatic object-class updates.
# Scene / attribute / action nodes are intentionally excluded from the index by default.
OBJECT_ONLY = os.environ.get("TAG_INDEX_OBJECT_ONLY", "1") == "1"

INSTRUCTION = "Represent the company OBJECT taxonomy node for hierarchical retrieval and asset metadata mapping."

# IMPORTANT: prefer business display names over technical fields such as category.
NAME_KEYS = [
    "name_cn", "cn_name", "display_name", "tag_name", "tagName", "categoryName",
    "name", "label", "title", "tag", "name_en", "en_name", "category_name"
]
ID_KEYS = ["_id", "id", "node_id", "tag_id", "category_id", "value", "key"]
PARENT_KEYS = ["parent_id", "parentId", "pid", "parent"]
CHILD_KEYS = [
    "children", "child", "child_list", "sub", "subs", "subtags",
    "sub_tags", "subcategories", "sub_categories", "categories",
    "items", "nodes", "options"
]

SCENE_KEYWORDS = {
    "场景", "空间", "区域", "住宅", "家庭", "客厅", "卧室", "厨房", "卫生间", "餐厅",
    "工业", "仓储", "物流", "医疗", "公共", "户外", "交通", "教育", "酒店", "车间", "产线", "工厂",
    "商超", "行政", "办公", "科研", "医院", "公园", "机场", "火车站", "学校", "大学"
}
OBJECT_KEYWORDS = {
    "物体", "物品", "对象", "家具", "家电", "设备", "工具", "器材", "用品", "桌", "椅", "沙发",
    "床", "柜", "冰箱", "电视", "锅", "叉车", "货架", "托盘", "箱", "瓶", "杯", "零件", "部件",
    "制造设备", "仓储设备", "电子设备", "医疗用品", "办公用具", "厨房用品"
}
ATTRIBUTE_KEYWORDS = {
    "属性", "材质", "颜色", "几何", "形状", "尺寸", "表面", "状态", "结构", "刚性", "柔性",
    "强度", "硬度", "透明", "反光", "纹理", "破损", "完整", "干燥", "潮湿", "金属", "塑料",
    "木材", "玻璃", "陶瓷", "橡胶", "纺织", "纸张", "静态属性", "动态属性", "高阶维度"
}
ACTION_KEYWORDS = {
    "动作", "可抓取", "抓取", "拿起", "放置", "推动", "推", "拉", "打开", "关闭", "按压",
    "提拉", "倾倒", "翻转", "切割", "装配", "焊接", "搬运", "分类", "操作", "交互", "原子动作", "复合动作"
}

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def to_str_id(x):
    if x is None or x == "":
        return None
    if isinstance(x, dict) and "$numberLong" in x:
        return str(x["$numberLong"])
    return str(x).strip()

def first_value(d, keys):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] not in [None, ""]:
            return d[k]
    return None

def clean_name(x):
    if x is None:
        return ""
    if isinstance(x, (int, float)):
        return str(x)
    s = str(x).strip()
    if len(s) > 80:
        s = s[:80]
    return s

def text_has_any(text, keywords):
    return any(k in text for k in keywords)

def normalize_category_to_domain(category, path_names=None, node_obj=None):
    """
    Convert company/Mongo category values to retrieval domains.
    Known samples: OBJECT_ATTRIBUTE -> attribute, OBJECT -> object.
    Extra guesses are conservative and fall back to path keyword inference.
    """
    cat = str(category or "").strip().upper()

    if cat in {"OBJECT", "OBJECT_CATEGORY", "ASSET_OBJECT", "ITEM", "物体", "对象"}:
        return "object"
    if cat in {"OBJECT_ATTRIBUTE", "ATTRIBUTE", "PROPERTY", "OBJECT_PROPERTY", "STATIC_ATTRIBUTE", "DYNAMIC_ATTRIBUTE", "ENV_ATTRIBUTE", "ENVIRONMENT_ATTRIBUTE", "属性"}:
        return "attribute"
    if cat in {"ACTION", "AFFORDANCE", "OPERATION", "ROBOT_ACTION", "ATOMIC_ACTION", "COMPOSITE_ACTION", "动作", "操作"}:
        return "action"
    if cat in {"SCENE", "SPACE", "AREA", "LOCATION", "ENVIRONMENT", "SITE", "场景", "空间", "区域"}:
        return "scene"

    joined = " / ".join([str(x) for x in (path_names or []) if x])
    if isinstance(node_obj, dict):
        joined += " / " + " / ".join([
            str(node_obj.get("name_cn") or ""),
            str(node_obj.get("name_en") or ""),
            str(node_obj.get("category") or ""),
        ])

    if text_has_any(joined, ACTION_KEYWORDS):
        return "action"
    if text_has_any(joined, ATTRIBUTE_KEYWORDS):
        return "attribute"
    if text_has_any(joined, SCENE_KEYWORDS):
        return "scene"
    if text_has_any(joined, OBJECT_KEYWORDS):
        return "object"
    return "object"

def stable_id(domain, path_names):
    raw = f"{domain}::{'/'.join(path_names)}".encode("utf-8")
    return f"{domain}_{hashlib.sha1(raw).hexdigest()[:12]}"

def has_flat_mongo_schema(obj):
    if not isinstance(obj, list) or not obj:
        return False
    hits = 0
    sample = obj[: min(len(obj), 50)]
    for x in sample:
        if isinstance(x, dict) and ("_id" in x) and ("level" in x or "path" in x or "parent_id" in x) and ("name_cn" in x or "name_en" in x):
            hits += 1
    return hits >= max(1, len(sample) // 2)

def split_path_ids(path_value):
    if not path_value:
        return []
    return [p for p in str(path_value).strip().split("/") if p]

def parse_flat_mongo_nodes(records):
    """
    Parse company TagCategory export: flat Mongo-style rows with _id, parent_id, level, path, category, name_cn/name_en.
    This is the preferred parser for /home/frontop/tag_category.json.
    """
    raw_by_id = {}
    for r in records:
        if not isinstance(r, dict):
            continue
        rid = to_str_id(r.get("_id") or r.get("id"))
        if rid:
            raw_by_id[rid] = r

    # Sort roots/children in business order; fallback to path/level.
    def sort_key(r):
        return (
            str(r.get("category") or ""),
            int(r.get("level") or len(split_path_ids(r.get("path"))) or 999),
            int(r.get("sort") or 10**9),
            clean_name(r.get("name_cn") or r.get("name_en")),
        )

    node_by_raw_id = {}
    nodes = []

    # First pass: create node shells with raw parent references.
    for r in sorted(raw_by_id.values(), key=sort_key):
        raw_id = to_str_id(r.get("_id") or r.get("id"))
        parent_raw_id = to_str_id(r.get("parent_id") or r.get("parentId") or r.get("pid"))
        path_ids = split_path_ids(r.get("path"))

        name_cn = clean_name(r.get("name_cn"))
        name_en = clean_name(r.get("name_en"))
        name = name_cn or name_en or clean_name(first_value(r, NAME_KEYS)) or raw_id

        # Build path names from path id list if possible. This is more reliable than walking parent links
        # when rows are not sorted or some intermediate node is not created yet.
        path_names = []
        for pid in path_ids:
            rr = raw_by_id.get(pid)
            if rr:
                path_names.append(clean_name(rr.get("name_cn")) or clean_name(rr.get("name_en")) or pid)
        if not path_names:
            path_names = [name]
        if path_names[-1] != name:
            path_names.append(name)

        category_raw = clean_name(r.get("category"))
        domain = normalize_category_to_domain(category_raw, path_names, r)

        node_id = f"{domain}_{raw_id}" if raw_id else stable_id(domain, path_names)
        parent_node_id = None
        if parent_raw_id:
            # Parent may belong to the same category/domain; find it later/now by raw id.
            # If domain differs unexpectedly, we still resolve by any node whose raw_id matches parent_raw_id.
            parent_node_id = None

        node = {
            "node_id": node_id,
            "name": name,
            "name_cn": name_cn,
            "name_en": name_en,
            "domain": domain,
            "category_raw": category_raw,
            "depth": int(r.get("level") or len(path_names) or 1),
            "parent_id": parent_node_id,
            "parent_raw_id": parent_raw_id,
            "path": path_names,
            "path_raw_ids": path_ids,
            "children": [],
            "raw_id": raw_id,
            "sort": r.get("sort"),
            "source": str(TAG_JSON),
        }
        node_by_raw_id[raw_id] = node
        nodes.append(node)

    # Second pass: resolve parent_id and children.
    for node in nodes:
        parent_raw_id = node.get("parent_raw_id")
        if parent_raw_id and parent_raw_id in node_by_raw_id:
            node["parent_id"] = node_by_raw_id[parent_raw_id]["node_id"]

    by_node_id = {n["node_id"]: n for n in nodes}
    for n in nodes:
        pid = n.get("parent_id")
        if pid and pid in by_node_id:
            by_node_id[pid].setdefault("children", []).append(n["node_id"])

    # Keep child order stable by sort field.
    sort_by_node_id = {n["node_id"]: (int(n.get("sort") or 10**9), n.get("name") or "") for n in nodes}
    for n in nodes:
        n["children"] = sorted(set(n.get("children", [])), key=lambda cid: sort_by_node_id.get(cid, (10**9, cid)))

    return nodes

# ---- generic fallback parser for nested or non-standard JSON ----
def extract_children_from_dict(d):
    children = []
    for k in CHILD_KEYS:
        if k in d and d[k] not in [None, "", []]:
            v = d[k]
            if isinstance(v, list):
                children.extend(v)
            elif isinstance(v, dict):
                for ck, cv in v.items():
                    if isinstance(cv, dict):
                        child = dict(cv)
                        if not first_value(child, NAME_KEYS):
                            child["name"] = ck
                        children.append(child)
                    elif isinstance(cv, list):
                        children.append({"name": ck, "children": cv})
                    else:
                        children.append({"name": ck, "value": cv})
            else:
                children.append(v)
    return children

def looks_like_metadata_key(k):
    return str(k) in set(NAME_KEYS + ID_KEYS + PARENT_KEYS + CHILD_KEYS + [
        "description", "desc", "remark", "created_at", "updated_at", "create_time", "update_time", "level", "depth", "sort", "order", "path", "_class", "category"
    ])

def normalize_tree_items(obj):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if first_value(obj, NAME_KEYS) or any(k in obj for k in CHILD_KEYS):
            return [obj]
        items = []
        for k, v in obj.items():
            if looks_like_metadata_key(k):
                continue
            if isinstance(v, dict):
                node = dict(v)
                if not first_value(node, NAME_KEYS):
                    node["name"] = k
                items.append(node)
            elif isinstance(v, list):
                items.append({"name": k, "children": v})
            else:
                items.append({"name": k, "value": v})
        return items
    return [{"name": clean_name(obj)}]

def collect_nodes_from_item(item, parent_id=None, parent_path=None, inherited_domain=None, nodes=None):
    if nodes is None:
        nodes = []
    if parent_path is None:
        parent_path = []

    if isinstance(item, str):
        name = clean_name(item)
        raw_obj = {"name": name}
        children = []
    elif isinstance(item, (int, float)):
        name = clean_name(item)
        raw_obj = {"name": name}
        children = []
    elif isinstance(item, dict):
        name = clean_name(first_value(item, NAME_KEYS))
        if not name:
            expanded = normalize_tree_items(item)
            if len(expanded) != 1 or expanded[0] is not item:
                for child in expanded:
                    collect_nodes_from_item(child, parent_id, parent_path, inherited_domain, nodes)
                return nodes
            name = clean_name(first_value(item, ID_KEYS)) or "unnamed_node"
        raw_obj = item
        children = extract_children_from_dict(item)
    elif isinstance(item, list):
        for child in item:
            collect_nodes_from_item(child, parent_id, parent_path, inherited_domain, nodes)
        return nodes
    else:
        name = clean_name(item)
        raw_obj = {"name": name}
        children = []

    if not name:
        return nodes

    path = parent_path + [name]
    category_raw = clean_name(raw_obj.get("category")) if isinstance(raw_obj, dict) else ""
    explicit_domain = normalize_category_to_domain(category_raw, path, raw_obj)
    domain = inherited_domain or explicit_domain
    if category_raw:
        domain = explicit_domain

    raw_id = to_str_id(first_value(raw_obj, ID_KEYS)) if isinstance(raw_obj, dict) else None
    node_id = f"{domain}_{raw_id}" if raw_id else stable_id(domain, path)
    depth = len(path)

    node = {
        "node_id": node_id,
        "name": name,
        "name_cn": clean_name(raw_obj.get("name_cn")) if isinstance(raw_obj, dict) else name,
        "name_en": clean_name(raw_obj.get("name_en")) if isinstance(raw_obj, dict) else "",
        "domain": domain,
        "category_raw": category_raw,
        "depth": depth,
        "parent_id": parent_id,
        "parent_raw_id": to_str_id(first_value(raw_obj, PARENT_KEYS)) if isinstance(raw_obj, dict) else None,
        "path": path,
        "children": [],
        "raw_id": raw_id or "",
        "sort": raw_obj.get("sort") if isinstance(raw_obj, dict) else None,
        "source": str(TAG_JSON),
    }
    nodes.append(node)

    child_ids = []
    for child in children:
        before = len(nodes)
        collect_nodes_from_item(child, node_id, path, domain, nodes)
        for added in nodes[before:]:
            if added.get("parent_id") == node_id:
                child_ids.append(added["node_id"])

    node["children"] = child_ids
    return nodes

def dedup_nodes(nodes):
    by_id = {}
    for node in nodes:
        nid = node["node_id"]
        if nid not in by_id:
            by_id[nid] = node
        else:
            old = by_id[nid]
            old_children = list(old.get("children", []))
            for c in node.get("children", []):
                if c not in old_children:
                    old_children.append(c)
            old["children"] = old_children
    return list(by_id.values())

def filter_object_only_nodes(nodes):
    if not OBJECT_ONLY:
        return nodes
    kept = []
    for n in nodes:
        cat = str(n.get("category_raw") or "").strip().upper()
        if n.get("domain") == "object" or cat == "OBJECT":
            kept.append(n)
    kept_ids = {n.get("node_id") for n in kept}
    for n in kept:
        if n.get("parent_id") not in kept_ids:
            n["parent_id"] = None
        n["children"] = [c for c in n.get("children", []) if c in kept_ids]
        n["taxonomy_update_scope"] = "OBJECT_only"
    return kept

def description_for_embedding(node):
    path_text = " > ".join(node.get("path", []))
    domain_cn = {
        "scene": "场景空间类别",
        "object": "具体物体类别",
        "attribute": "属性标签",
        "action": "动作或可操作性标签",
    }.get(node.get("domain"), node.get("domain"))

    cn = node.get("name_cn") or node.get("name") or ""
    en = node.get("name_en") or ""
    cat = node.get("category_raw") or ""
    children_hint = f"；该节点有 {len(node['children'])} 个子节点" if node.get("children") else ""
    bilingual = f"；中文名：{cn}"
    if en:
        bilingual += f"；英文名：{en}"
    if cat:
        bilingual += f"；原始category：{cat}"
    return f"{domain_cn}：{path_text}{bilingual}{children_hint}。用于企业 3D 资产自动标注、层级分类和 metadata 映射。"

def load_embedder():
    sys.path.insert(0, str(EMB_CODE / "src"))
    from models.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(
        model_name_or_path=str(EMB_MODEL),
        default_instruction=INSTRUCTION,
    )

def vector_norm(x):
    return float(np.linalg.norm(x))

def embed_texts(texts):
    if SKIP_EMBEDDING:
        return np.zeros((len(texts), 4096), dtype=np.float32)

    embedder = load_embedder()
    all_vecs = []

    for start_idx in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start_idx:start_idx + BATCH_SIZE]
        inputs = [{"text": t, "instruction": INSTRUCTION} for t in batch_texts]
        with torch.inference_mode():
            embeddings = embedder.process(inputs, normalize=True)

        if hasattr(embeddings, "detach"):
            vectors = embeddings.detach().cpu().float().numpy()
        else:
            vectors = np.asarray(embeddings, dtype=np.float32)

        all_vecs.append(vectors.astype(np.float32))
        print(f"embedded tag nodes {start_idx + len(batch_texts)}/{len(texts)}")

    if not all_vecs:
        return np.zeros((0, 4096), dtype=np.float32)
    return np.concatenate(all_vecs, axis=0).astype(np.float32)

def main():
    start = time.time()
    TAG_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    print("========== 07 Build Tag Tree Index V1 ==========")
    print(f"tag_category_json={TAG_JSON}")
    print(f"tag_index_dir={TAG_INDEX_DIR}")
    print(f"skip_embedding={SKIP_EMBEDDING}")
    print(f"object_only={OBJECT_ONLY}")
    print()

    if not TAG_JSON.exists():
        raise FileNotFoundError(f"tag_category.json not found: {TAG_JSON}")

    obj = load_json(TAG_JSON)

    if has_flat_mongo_schema(obj):
        parser_mode = "flat_mongo_tag_category"
        nodes = parse_flat_mongo_nodes(obj)
    else:
        parser_mode = "generic_nested_or_mixed"
        top_items = normalize_tree_items(obj)
        nodes = []
        for item in top_items:
            collect_nodes_from_item(item, nodes=nodes)
        nodes = dedup_nodes(nodes)

    original_domain_counts = Counter(n.get("domain") for n in nodes)
    original_category_counts = Counter(n.get("category_raw") for n in nodes)

    # v2: by default, automatic tag update only uses OBJECT category nodes.
    nodes = filter_object_only_nodes(nodes)

    # Keep deterministic order: domain -> path depth -> sort.
    nodes = sorted(nodes, key=lambda n: (
        {"scene": 0, "object": 1, "attribute": 2, "action": 3}.get(n.get("domain"), 9),
        int(n.get("depth") or 999),
        str(n.get("path") or []),
        int(n.get("sort") or 10**9),
    ))

    for node in nodes:
        node["description_for_embedding"] = description_for_embedding(node)

    texts = [n["description_for_embedding"] for n in nodes]
    embeddings = embed_texts(texts)
    np.save(EMBEDDINGS_NPY, embeddings.astype(np.float32))

    for i, node in enumerate(nodes):
        node["embedding_row"] = i
        node["embedding_dim"] = int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[0] else 0
        if embeddings.ndim == 2 and embeddings.shape[0] > i:
            node["embedding_norm"] = vector_norm(embeddings[i])
        else:
            node["embedding_norm"] = None

    with NODES_JSONL.open("w", encoding="utf-8") as f:
        for node in nodes:
            f.write(json.dumps(node, ensure_ascii=False) + "\n")

    domain_counts = Counter(n.get("domain") for n in nodes)
    category_counts = Counter(n.get("category_raw") for n in nodes)
    depth_counts = Counter(str(n.get("depth")) for n in nodes)
    root_counts = Counter(n.get("domain") for n in nodes if n.get("parent_id") is None)

    # Useful diagnostics: if OBJECT_ATTRIBUTE is not mostly attribute, something is wrong.
    warning = []
    if category_counts.get("OBJECT_ATTRIBUTE", 0) and domain_counts.get("attribute", 0) == 0:
        warning.append("OBJECT_ATTRIBUTE exists but no attribute domain nodes were built; check category mapping.")
    if category_counts.get("OBJECT", 0) and domain_counts.get("object", 0) == 0:
        warning.append("OBJECT exists but no object domain nodes were built; check category mapping.")

    summary = {
        "stage": "07_build_tag_tree_index_v1",
        "parser_mode": parser_mode,
        "tag_category_json": str(TAG_JSON),
        "nodes_jsonl": str(NODES_JSONL),
        "embeddings_npy": str(EMBEDDINGS_NPY),
        "num_nodes": len(nodes),
        "embedding_shape": list(embeddings.shape),
        "skip_embedding": SKIP_EMBEDDING,
        "index_scope": "OBJECT_only" if OBJECT_ONLY else "all_domains",
        "object_only": OBJECT_ONLY,
        "original_domain_counts_before_filter": dict(original_domain_counts),
        "original_category_counts_before_filter_top20": dict(original_category_counts.most_common(20)),
        "domain_counts": dict(domain_counts),
        "category_counts": dict(category_counts),
        "root_counts_by_domain": dict(root_counts),
        "depth_counts": dict(depth_counts),
        "warnings": warning,
        "sample_nodes": nodes[:20],
        "elapsed_seconds": round(time.time() - start, 2),
        "note": (
            "By default this v2 index keeps OBJECT nodes only, because automatic taxonomy updates are restricted to object classes. "
            "Scene, attribute and action tags are not used for automatic update. Nodes are still flat JSONL rows for retrieval, but every node keeps parent_id, children, depth, path, raw_id, and category_raw. "
            "Downstream object matching may use global legal-tag recall. After the final tag_id is selected, _id/parent_id/path/level are used to reconstruct the real tree path."
        ),
    }

    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("done")
    print(json.dumps({
        "parser_mode": parser_mode,
        "num_nodes": len(nodes),
        "index_scope": "OBJECT_only" if OBJECT_ONLY else "all_domains",
        "domain_counts": dict(domain_counts),
        "category_counts_top10": dict(category_counts.most_common(10)),
        "root_counts_by_domain": dict(root_counts),
        "warnings": warning,
        "nodes_jsonl": str(NODES_JSONL),
        "embeddings_npy": str(EMBEDDINGS_NPY),
        "summary": str(SUMMARY_JSON),
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
