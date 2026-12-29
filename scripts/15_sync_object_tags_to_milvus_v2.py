#!/usr/bin/env python3
"""15: 把新的对象标签库同步进本机 Milvus（原地更新 tag_category_qwen3vl_8b_object_vector_v2）。

数据源：dl/tag_new_20261110.json（由「对象标签.csv」转换而来，1875 条）
列：标签ID / 层级路径（斜杠分隔的完整中文路径）/ 中文名 / 英文名 / 类别 / 更新人 / 更新时间 / 创建时间

策略：
  * 旧库 1231 条 100% 被新库覆盖（无删除、无改名），仅新增 644 条。
  * 旧向量能复用就复用（tag_id 存在且 embedding_text 未变），只为「新增 + 路径变动」的节点重算。
  * 写入前强制备份旧集合，可回滚。
  * 用 upsert（tag_id 是主键），不删旧记录。

用法（在有 GPU 的终端，用 qwen3vl_embed8b 环境）：
  P=/home/frontop/miniconda3/envs/qwen3vl_embed8b/bin/python
  S=/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1/scripts/15_sync_object_tags_to_milvus_v2.py

  $P $S --verify          # 1. 先验证模型/instruction 与库内向量一致
  $P $S --dry-run         # 2. 看统计（需要算多少向量）
  $P $S --sync            # 3. 执行（自动备份 → 算向量 → upsert → 校验）
  $P $S --rollback backup/v2_backup_xxx.npz   # 需要时回滚
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
TAG_INDEX_DIR = BASE / "tag_index"
BACKUP_DIR = BASE / "tag_index" / "backup"

EMB_CODE = Path(os.environ.get("QWEN3VL_EMB_CODE", "/home/frontop/Qwen3-VL-Embedding"))
EMB_MODEL = Path(os.environ.get("QWEN3VL_EMB_MODEL", "/home/frontop/models/Qwen3-VL-Embedding-8B"))
EMBED_DIM = 4096
INSTRUCTION = "Represent the company OBJECT taxonomy node for hierarchical retrieval and asset metadata mapping."

COLLECTION_NAME = os.environ.get("MILVUS_OBJECT_COLLECTION", "tag_category_qwen3vl_8b_object_vector_v2")
MILVUS_HOST = os.environ.get("MILVUS_HOST", "127.0.0.1")
MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")

CLASS_RAW = "cn.frontop.entity.TagCategory"
CATEGORY = "OBJECT"
VERSION = "v2_qwen3vl_8b_object"
SOURCE = "internal_tag_category"
EMB_MODEL_NAME = "Qwen3-VL-Embedding-8B"

OUT_FIELDS = [
    "tag_id", "raw_class", "category", "level", "name_cn", "name_en",
    "parent_id", "path", "path_cn", "path_en", "sort",
    "create_time", "update_time", "source", "version", "frozen",
    "embedding_text", "embedding_model", "embedding_type",
]


# ---------------- 工具 ----------------

def connect():
    from pymilvus import connections
    connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT, timeout=15)


def get_collection(name=COLLECTION_NAME):
    from pymilvus import Collection
    return Collection(name, using="default")


def to_iso(s):
    """'2026-04-28 17:11:24' -> '2026-04-28T17:11:24.000Z'（对齐旧库格式）"""
    s = str(s or "").strip()
    if not s:
        return ""
    if s.endswith("Z") or "T" in s:
        return s
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        except ValueError:
            continue
    return s


def build_embedding_text(level, path_cn, path_en, name_cn, name_en):
    """与库内 v2 完全一致的文本模板。"""
    return (f"Category: {CATEGORY}. Level: {level}. "
            f"Chinese path: {path_cn}. English path: {path_en}. "
            f"Current tag Chinese name: {name_cn}. Current tag English name: {name_en}.")


def load_new_tags(json_path):
    rows = json.load(open(json_path, encoding="utf-8"))
    by_path = {}
    for r in rows:
        by_path.setdefault(r["层级路径"], r)

    # 旧库的 sort 只用于保持稳定顺序，新库没有该列 → 按路径顺序编号
    records = []
    dup_paths = {}
    for idx, r in enumerate(sorted(rows, key=lambda x: x["层级路径"]), start=1):
        path = str(r["层级路径"]).strip()
        segs = [s for s in path.split("/") if s]
        level = len(segs)
        path_ids = []
        path_en_segs = []
        for i in range(level):
            sub = "/".join(segs[: i + 1])
            node = by_path.get(sub)
            if node is None:
                print(f"  [WARN] 路径前缀缺失: {sub}（属于 {path}）")
                path_ids.append("")
                path_en_segs.append(segs[i])
            else:
                path_ids.append(str(node["标签ID"]))
                path_en_segs.append(str(node["英文名"]))
        parent_id = path_ids[-2] if level >= 2 and len(path_ids) >= 2 else ""
        path_cn = " > ".join(segs)
        path_en = " > ".join(path_en_segs)
        name_cn = str(r["中文名"]).strip()
        name_en = str(r["英文名"]).strip()
        records.append({
            "tag_id": str(r["标签ID"]),
            "raw_class": CLASS_RAW,
            "category": CATEGORY,
            "level": level,
            "name_cn": name_cn,
            "name_en": name_en,
            "parent_id": parent_id,
            "path": "/" + "/".join(path_ids),
            "path_cn": path_cn,
            "path_en": path_en,
            "sort": idx,
            "create_time": to_iso(r.get("创建时间")),
            "update_time": to_iso(r.get("更新时间")),
            "source": SOURCE,
            "version": VERSION,
            "frozen": True,
            "embedding_text": build_embedding_text(level, path_cn, path_en, name_cn, name_en),
            "embedding_model": EMB_MODEL_NAME,
            "embedding_type": "text",
            "_path_raw": path,
        })
        dup_paths.setdefault(path, []).append(str(r["标签ID"]))
    dups = {k: v for k, v in dup_paths.items() if len(v) > 1}
    return records, dups


def load_old_vectors():
    """从现有集合读出 tag_id -> (embedding_text, vector)"""
    col = get_collection()
    col.load()
    total = col.num_entities
    old = {}
    batch = 1000
    fetched = 0
    while fetched < total:
        rows = col.query(expr="", output_fields=["tag_id", "embedding_text", "vector"],
                         limit=batch, offset=fetched)
        if not rows:
            break
        for r in rows:
            old[str(r["tag_id"])] = (r.get("embedding_text") or "", np.asarray(r["vector"], dtype=np.float32))
        fetched += len(rows)
        print(f"  读取旧记录 {fetched}/{total}", flush=True)
    return old


def load_embedder():
    sys.path.insert(0, str(EMB_CODE / "src"))
    from models.qwen3_vl_embedding import Qwen3VLEmbedder
    print(f"  加载模型 {EMB_MODEL} ...", flush=True)
    return Qwen3VLEmbedder(model_name_or_path=str(EMB_MODEL), default_instruction=INSTRUCTION)


def embed_texts(embedder, texts, batch_size=8):
    import torch
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = [{"text": t, "instruction": INSTRUCTION} for t in batch]
        with torch.inference_mode():
            emb = embedder.process(inputs, normalize=True)
        v = emb.detach().cpu().float().numpy() if hasattr(emb, "detach") else np.asarray(emb, dtype=np.float32)
        out.append(v.astype(np.float32))
        print(f"  embedded {i + len(batch)}/{len(texts)}", flush=True)
    return np.concatenate(out, axis=0) if out else np.zeros((0, EMBED_DIM), dtype=np.float32)


def backup_collection(tag_note=""):
    col = get_collection()
    col.load()
    total = col.num_entities
    rows = []
    fetched = 0
    while fetched < total:
        part = col.query(expr="", output_fields=OUT_FIELDS + ["vector"], limit=1000, offset=fetched)
        if not part:
            break
        rows.extend(part)
        fetched += len(part)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    npz = BACKUP_DIR / f"v2_backup_{stamp}{tag_note}.npz"
    meta = BACKUP_DIR / f"v2_backup_{stamp}{tag_note}_meta.json"
    vecs = np.asarray([r["vector"] for r in rows], dtype=np.float32)
    metas = [{k: r.get(k) for k in OUT_FIELDS} for r in rows]
    np.savez_compressed(npz, vectors=vecs)
    json.dump(metas, open(meta, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"  备份完成: {npz}  ({len(rows)} 条, {vecs.nbytes/2**20:.0f} MiB)")
    print(f"  备份元数据: {meta}")
    return npz, meta


def verify(records, old):
    """用库内自身的 embedding_text 重新算向量，确认 instruction/模型与库一致。"""
    col = get_collection()
    col.load()
    samples = []
    for rec in records:
        if rec["tag_id"] in old:
            samples.append(rec)
        if len(samples) >= 3:
            break
    texts = [old[s["tag_id"]][0] for s in samples]
    print("  对 3 条已有标签重算向量并比对：")
    embedder = load_embedder()
    vecs = embed_texts(embedder, texts)
    ok = True
    for rec, v in zip(samples, vecs):
        ref = old[rec["tag_id"]][1]
        cos = float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref) + 1e-9))
        flag = "OK" if cos > 0.99 else "!! 不一致"
        if cos <= 0.99:
            ok = False
    print(f"    {rec['name_cn']:10s} 余弦={cos:.6f}  {flag}")
    print()
    if ok:
        print("  ✅ 向量空间一致，可以继续 --sync")
    else:
        print("  ❌ 余弦偏低，模型或 instruction 与库内不一致，请勿直接同步")
    return ok


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags-json", default="/home/frontop/WorkBuddy/2026-10-27-14-14-54/dl/tag_new_20261110.json")
    ap.add_argument("--verify", action="store_true", help="只验证模型/instruction 与库内向量一致")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写库")
    ap.add_argument("--sync", action="store_true", help="执行同步")
    ap.add_argument("--rollback", default="", help="从一个备份 npz 还原集合内容")
    ap.add_argument("--no-backup", action="store_true", help="跳过自动备份（不推荐）")
    ap.add_argument("--batch", type=int, default=200, help="upsert 批量")
    args = ap.parse_args()

    connect()
    col = get_collection()
    col.load()
    print(f"Milvus {MILVUS_HOST}:{MILVUS_PORT}  collection={COLLECTION_NAME}  现有 {col.num_entities} 条")

    if args.rollback:
        return do_rollback(args.rollback)

    records, dups = load_new_tags(args.tags_json)
    print(f"\n新库解析: {len(records)} 条  深度分布 "
          f"{ {k: sum(1 for r in records if r['level']==k) for k in sorted({r['level'] for r in records})} }")
    if dups:
        print(f"  ⚠ 重复路径 {len(dups)} 组（同名不同 ID，会都插入）:")
        for p, ids in dups.items():
            print(f"    {p}  ->  {ids}")

    old = load_old_vectors()
    print(f"\n旧库读取: {len(old)} 条")

    reuse, recompute = [], []
    for rec in records:
        prev = old.get(rec["tag_id"])
        if prev and prev[0] == rec["embedding_text"]:
            reuse.append(rec)
        else:
            recompute.append(rec)
    print(f"  复用旧向量 {len(reuse)} 条")
    print(f"  需重算     {len(recompute)} 条（新增 {sum(1 for r in recompute if r['tag_id'] not in old)}，"
          f"文本变动 {sum(1 for r in recompute if r['tag_id'] in old)}）")

    if args.verify:
        return verify(records, old)
    if args.dry_run:
        print("\n[dry-run] 未写入任何数据。")
        return

    if not args.sync:
        print("\n请指定 --verify / --dry-run / --sync 之一。")
        return

    if not args.no_backup:
        print("\n[1/4] 备份现有集合 ...")
        backup_collection()

    vecs = np.zeros((len(records), EMBED_DIM), dtype=np.float32)
    if reuse:
        for rec in reuse:
            vecs[records.index(rec)] = old[rec["tag_id"]][1]
    if recompute:
        print(f"\n[2/4] 生成 {len(recompute)} 条向量 ...")
        embedder = load_embedder()
        new_vecs = embed_texts(embedder, [r["embedding_text"] for r in recompute])
        for rec, v in zip(recompute, new_vecs):
            vecs[records.index(rec)] = v
    else:
        print("\n[2/4] 无需生成新向量")

    print(f"\n[3/4] 写入 {len(records)} 条 ...")
    total = 0
    for i in range(0, len(records), args.batch):
        chunk = records[i:i + args.batch]
        entities = []
        for j, rec in enumerate(chunk):
            e = {k: rec[k] for k in OUT_FIELDS}
            e["vector"] = vecs[i + j].tolist()
            entities.append(e)
        col.upsert(entities)
        total += len(chunk)
        print(f"  upsert {total}/{len(records)}", flush=True)
    col.flush()
    time.sleep(2)
    col.load()

    print(f"\n[4/4] 校验")
    print(f"  集合条数: {col.num_entities}（期望 {len(records)}）")
    sample = col.query(expr="", output_fields=["tag_id", "name_cn", "path_cn", "level"], limit=3)
    for s in sample:
        print(f"    样本: {s}")
    missing = [r["tag_id"] for r in records if not col.query(
        expr=f'tag_id == "{r["tag_id"]}"', output_fields=["tag_id"], limit=1)]
    print(f"  缺失记录: {len(missing)} {missing[:5]}")
    print("\n完成。")


def do_rollback(npz_path):
    p = Path(npz_path)
    if not p.exists():
        raise FileNotFoundError(p)
    meta_path = p.with_name(p.stem + "_meta.json")
    metas = json.load(open(meta_path, encoding="utf-8"))
    vecs = np.load(p)["vectors"]
    print(f"回滚: {p}  {len(metas)} 条")
    col = get_collection()
    col.load()
    col.delete(expr='tag_id != ""')
    col.flush()
    print(f"  已清空，现有 {col.num_entities} 条")
    entities = []
    for m, v in zip(metas, vecs):
        e = {k: m.get(k) for k in OUT_FIELDS}
        e["vector"] = np.asarray(v, dtype=np.float32).tolist()
        entities.append(e)
    for i in range(0, len(entities), 200):
        col.upsert(entities[i:i + 200])
    col.flush()
    col.load()
    print(f"  回滚后条数: {col.num_entities}")


if __name__ == "__main__":
    main()
