"""
将 对象标签新增建议 Excel 中的新标签上传到本地 Milvus 向量库。

前置条件:
  0. 启动 Milvus:
     sudo docker start milvus-etcd milvus-minio milvus-standalone
  1. 已生成 对象标签新增建议_自动生成.xlsx (模块 13 输出)
  2. 标签树索引存在 (tag_index/tag_tree_nodes_v1.jsonl)

用法:
  conda activate qwen3vl_embed8b
  python scripts/14_upload_new_tags_to_milvus_v1.py \
    --suggestion-xlsx outputs/submit_excel/对象标签新增建议_自动生成.xlsx \
    --host 127.0.0.1 --port 19530
"""

from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
TAG_INDEX_DIR = BASE / "tag_index"
NODES_JSONL = TAG_INDEX_DIR / "tag_tree_nodes_v1.jsonl"

EMB_CODE = Path(os.environ.get("QWEN3VL_EMB_CODE", "/home/frontop/Qwen3-VL-Embedding"))
EMB_MODEL = Path(os.environ.get("QWEN3VL_EMB_MODEL", "/home/frontop/models/Qwen3-VL-Embedding-8B"))
EMBED_DIM = 4096

INSTRUCTION = "Represent the company OBJECT taxonomy node for hierarchical retrieval and asset metadata mapping."
COLLECTION_NAME = os.environ.get("MILVUS_OBJECT_COLLECTION", "tag_category_qwen3vl_8b_object_vector_v2")


# ==================== 工具函数 ====================

def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_existing_nodes():
    """从标签树索引加载现有节点，用于解析 parent path。"""
    if not NODES_JSONL.exists():
        print(f"[WARN] 未找到标签树索引: {NODES_JSONL}，新建节点将没有完整 path")
        return {}, {}
    nodes = read_jsonl(NODES_JSONL)
    by_raw_id = {}
    by_node_id = {}
    for n in nodes:
        rid = str(n.get("raw_id") or "").strip()
        nid = str(n.get("node_id") or "").strip()
        if rid:
            by_raw_id[rid] = n
        if nid:
            by_node_id[nid] = n
    return by_raw_id, by_node_id


def resolve_parent_path(parent_id, by_raw_id, by_node_id, new_name_cn):
    """递归解析父节点路径，返回完整 path 数组。"""
    parent = by_raw_id.get(parent_id) or by_node_id.get(parent_id)
    if not parent:
        return [new_name_cn] if new_name_cn else []

    parent_path = parent.get("path") or parent.get("path_cn") or []
    if isinstance(parent_path, str):
        parent_path = [x.strip() for x in parent_path.replace(">", "/").split("/") if x.strip()]

    result = list(parent_path)
    if new_name_cn:
        result.append(new_name_cn)
    return result


def description_for_new_tag(name_cn, name_en, path_names, parent_id):
    """生成与模块 07 格式一致的嵌入描述文本。"""
    path_text = " > ".join(str(x) for x in path_names) if path_names else name_cn
    domain_cn = "具体物体类别"
    parts = [f"{domain_cn}：{path_text}"]
    parts.append(f"；中文名：{name_cn}")
    if name_en:
        parts.append(f"；英文名：{name_en}")
    parts.append(f"；原始category：OBJECT")
    parts.append("。用于企业 3D 资产自动标注、层级分类和 metadata 映射。")
    return "".join(parts)


def load_embedder():
    sys.path.insert(0, str(EMB_CODE / "src"))
    from models.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(
        model_name_or_path=str(EMB_MODEL),
        default_instruction=INSTRUCTION,
    )


def generate_embeddings(embedder, texts, batch_size=16):
    all_vecs = []
    for start_idx in range(0, len(texts), batch_size):
        batch = texts[start_idx:start_idx + batch_size]
        inputs = [{"text": t, "instruction": INSTRUCTION} for t in batch]
        with torch.inference_mode():
            embeddings = embedder.process(inputs, normalize=True)
        if hasattr(embeddings, "detach"):
            vectors = embeddings.detach().cpu().float().numpy()
        else:
            vectors = np.asarray(embeddings, dtype=np.float32)
        all_vecs.append(vectors.astype(np.float32))
        print(f"  embedded {start_idx + len(batch)}/{len(texts)}")
    if not all_vecs:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    return np.concatenate(all_vecs, axis=0).astype(np.float32)


# ==================== Excel 读取 ====================

def read_suggestion_excel(xlsx_path: Path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise RuntimeError("需要 openpyxl。安装: pip install openpyxl")

    wb = load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    print(f"Excel headers: {headers}")

    col_map = {str(h or "").strip(): i + 1 for i, h in enumerate(headers)}
    required = ["parentID", "ID", "中文名", "英文名"]
    for r in required:
        if r not in col_map:
            raise ValueError(f"Excel 缺少必要列: {r}。实际列: {headers}")

    tags = []
    for row_idx in range(2, ws.max_row + 1):
        parent_id = str(ws.cell(row=row_idx, column=col_map["parentID"]).value or "").strip()
        tag_id = str(ws.cell(row=row_idx, column=col_map["ID"]).value or "").strip()
        name_cn = str(ws.cell(row=row_idx, column=col_map["中文名"]).value or "").strip()
        name_en = str(ws.cell(row=row_idx, column=col_map["英文名"]).value or "").strip()

        if not tag_id or not name_cn:
            print(f"  [SKIP] 第 {row_idx} 行: 缺少 ID 或中文名")
            continue

        # 跳过审核未通过的行 (如果有审核状态列)
        if "审核状态" in col_map:
            status = str(ws.cell(row=row_idx, column=col_map["审核状态"]).value or "").strip()
            if status == "待人工审核":
                print(f"  [SKIP] 第 {row_idx} 行 {name_cn}: 审核状态=待人工审核")
                continue

        tags.append({
            "parent_id": parent_id,
            "tag_id": tag_id,
            "name_cn": name_cn,
            "name_en": name_en,
        })

    return tags


# ==================== Milvus 操作 ====================

def ensure_collection(host, port):
    connections.connect(alias="default", host=host, port=port)

    if utility.has_collection(COLLECTION_NAME):
        print(f"Collection '{COLLECTION_NAME}' 已存在，使用现有 schema")
        return Collection(COLLECTION_NAME, using="default")

    # 创建新 collection
    print(f"Collection '{COLLECTION_NAME}' 不存在，创建中...")
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="tag_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="name_cn", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="name_en", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="level", dtype=DataType.INT64),
        FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="path", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="path_cn", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="path_en", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBED_DIM),
    ]
    schema = CollectionSchema(fields, description="OBJECT tag nodes with Qwen3-VL-Embedding vectors")
    collection = Collection(COLLECTION_NAME, schema=schema, using="default")

    index_params = {
        "metric_type": "IP",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 128},
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    print(f"Collection '{COLLECTION_NAME}' 创建完成，索引已建立")
    return collection


def dedup_existing(collection, tag_ids):
    """查询 Milvus 中已存在的 tag_id，返回去重后的新标签列表。"""
    if not tag_ids:
        return []
    existing_ids = set()
    expr = "tag_id in [" + ", ".join(f'"{t}"' for t in tag_ids) + "]"
    try:
        collection.load()
        results = collection.query(expr=expr, output_fields=["tag_id"], limit=len(tag_ids) + 100)
        for r in results:
            existing_ids.add(str(r.get("tag_id") or "").strip())
    except Exception as e:
        print(f"  [WARN] 去重查询失败: {e}")
    return existing_ids


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser(description="14: 将新标签上传到本地 Milvus 向量库")
    parser.add_argument("--suggestion-xlsx", required=True, help="对象标签新增建议 Excel 路径")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default="19530")
    parser.add_argument("--dry-run", action="store_true", help="仅打印将要插入的数据，不实际写入")
    args = parser.parse_args()

    xlsx_path = Path(args.suggestion_xlsx)
    if not xlsx_path.exists():
        raise FileNotFoundError(f"找不到 Excel 文件: {xlsx_path}")

    print("=" * 60)
    print("14: 新标签上传到本地 Milvus 向量库 V1")
    print(f"suggestion_xlsx = {xlsx_path}")
    print(f"milvus = {args.host}:{args.port}")
    print(f"collection = {COLLECTION_NAME}")
    print()

    # 1. 读取 Excel
    print("[1/5] 读取标签建议 Excel ...")
    tags = read_suggestion_excel(xlsx_path)
    print(f"  读取到 {len(tags)} 个待上传标签")
    if not tags:
        print("没有需要上传的标签，退出。")
        return

    # 2. 加载现有节点（解析 parent path）
    print("[2/5] 加载现有标签树索引 ...")
    by_raw_id, by_node_id = load_existing_nodes()
    print(f"  已有节点: {len(by_raw_id)} (by raw_id), {len(by_node_id)} (by node_id)")

    # 3. 构建描述文本并解析 path
    print("[3/5] 构建嵌入描述文本 ...")
    texts = []
    enriched_tags = []
    for tag in tags:
        path_names = resolve_parent_path(
            tag["parent_id"], by_raw_id, by_node_id, tag["name_cn"]
        )
        desc = description_for_new_tag(
            tag["name_cn"], tag["name_en"], path_names, tag["parent_id"]
        )
        texts.append(desc)

        # 计算 level: parent_level + 1，无父节点则 level=1
        parent = by_raw_id.get(tag["parent_id"]) or by_node_id.get(tag["parent_id"])
        try:
            parent_level = int(parent.get("depth") or parent.get("level") or 0)
        except Exception:
            parent_level = 0
        level = parent_level + 1 if parent else 1

        enriched_tags.append({
            **tag,
            "path_cn": " / ".join(path_names),
            "path_en": " / ".join([tag["name_en"]]) if tag["name_en"] else "",
            "level": level,
        })
        print(f"  {tag['name_cn']}: parent={tag['parent_id']}, level={level}, path={' > '.join(path_names)}")

    # 4. 生成向量
    print("[4/5] 加载 Qwen3-VL-Embedding 生成向量 ...")
    embedder = load_embedder()
    _ = embedder.process([{"text": "warmup", "instruction": INSTRUCTION}], normalize=True)
    vectors = generate_embeddings(embedder, texts)
    print(f"  向量矩阵 shape: {vectors.shape}")

    if args.dry_run:
        print("\n[Dry-run 模式] 以下是将要插入的数据 (未实际写入):")
        for i, tag in enumerate(enriched_tags):
            print(f"\n  [{i+1}] tag_id={tag['tag_id']}")
            print(f"      name_cn={tag['name_cn']}")
            print(f"      name_en={tag['name_en']}")
            print(f"      parent_id={tag['parent_id']}")
            print(f"      level={tag['level']}")
            print(f"      path_cn={tag['path_cn']}")
            print(f"      vector_norm={float(np.linalg.norm(vectors[i])):.6f}")
        return

    # 5. 写入 Milvus
    print("[5/5] 连接 Milvus 并写入 ...")
    connections.connect(alias="default", host=args.host, port=args.port)

    if not utility.has_collection(COLLECTION_NAME):
        raise RuntimeError(
            f"Milvus 中不存在 collection: {COLLECTION_NAME}\n"
            "请先运行 07_build_tag_tree_index_v1.py 构建标签树索引，"
            "或确认 MILVUS_OBJECT_COLLECTION 环境变量正确。"
        )

    collection = Collection(COLLECTION_NAME, using="default")
    collection.load()

    # 去重
    all_ids = [t["tag_id"] for t in enriched_tags]
    existing_ids = dedup_existing(collection, all_ids)
    new_tags = [t for t in enriched_tags if t["tag_id"] not in existing_ids]
    new_indices = [i for i, t in enumerate(enriched_tags) if t["tag_id"] not in existing_ids]

    print(f"  去重: 待上传 {len(enriched_tags)} → 已存在 {len(existing_ids)} → 实际新增 {len(new_tags)}")
    if existing_ids:
        for tid in sorted(existing_ids):
            print(f"    [SKIP] tag_id={tid} 已存在")

    if not new_tags:
        print("所有标签已存在，无需插入。")
        return

    # 插入
    insert_data = [
        [t["tag_id"] for t in new_tags],                                 # tag_id
        [t["name_cn"] for t in new_tags],                                 # name_cn
        [t["name_en"] for t in new_tags],                                 # name_en
        ["OBJECT" for _ in new_tags],                                     # category
        [t["level"] for t in new_tags],                                   # level
        [t["parent_id"] for t in new_tags],                               # parent_id
        [t["path_cn"] for t in new_tags],                                 # path
        [t["path_cn"] for t in new_tags],                                 # path_cn
        [t["path_en"] for t in new_tags],                                 # path_en
        [vectors[i].tolist() for i in new_indices],                       # embedding
    ]

    mr = collection.insert(insert_data)
    collection.flush()
    print(f"  写入完成! 新增 {mr.insert_count} 条记录")

    # 确保索引存在
    try:
        index_info = collection.index()
        if not index_info or len(index_info) == 0:
            print("  创建向量索引 ...")
            index_params = {
                "metric_type": "IP",
                "index_type": "IVF_FLAT",
                "params": {"nlist": min(128, max(1, len(tags) * 2))},
            }
            collection.create_index(field_name="embedding", index_params=index_params)
            print("  索引创建完成")
    except Exception:
        pass

    print()
    print(f"完成。新增 {mr.insert_count} 个标签到 {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
