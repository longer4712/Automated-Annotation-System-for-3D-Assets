#!/usr/bin/env python3
"""把 09 产出的 metadata 落地成本地物料库（staging → local library）

这是「导入物料库」在本机的最后一公里：把散落在资产库里的模型文件、
缩略图、元数据整理成一个结构化的、可查询的物料库，并产出导入报告。
真实平台接入时，只需把本脚本的写入层换成平台 API / 数据库即可，
前面的物料表、模型包、校验逻辑都可复用。

目录结构:
  <dst>/
    materials.db             SQLite，一条记录 = 一个物料
    models/<asset_id>/       模型本体 + 贴图（保持 USD 的相对引用结构）
    thumbnails/<asset_id>.png
    metadata/<asset_id>.json 09 的原始元数据
    manifest.jsonl           导入清单（asset_id / 文件 / 标签 / 状态）
    import_report.json       统计与失败明细

用法:
  python import_to_local_library.py \
      --metadata-jsonl batch3_200_metadata.jsonl \
      --dst material_library \
      --mode copy           # copy=真实拷贝(默认) / link=硬链接(秒级,仅同盘可用)
"""
import argparse, json, os, shutil, sqlite3, sys, time

SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (
    asset_id            TEXT PRIMARY KEY,
    material_name       TEXT,
    object_path         TEXT,
    object_tag_ids      TEXT,
    attribute_tag_ids   TEXT,
    model_file          TEXT,
    model_format        TEXT,
    model_dir           TEXT,
    thumbnail_file      TEXT,
    physical_properties TEXT,
    dedup_decision      TEXT,
    review_status       TEXT,
    object_status       TEXT,
    imported_at         TEXT
);
CREATE INDEX IF NOT EXISTS idx_name ON materials(material_name);
CREATE INDEX IF NOT EXISTS idx_review ON materials(review_status);
"""


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-_.@" else "_" for c in s)


def copy_tree(src, dst, mode):
    """拷贝资产目录，跳过 .thumbs（缩略图另有来源）"""
    n = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != ".thumbs"]
        rel = os.path.relpath(root, src)
        out_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(out_dir, exist_ok=True)
        for f in files:
            s = os.path.join(root, f)
            d = os.path.join(out_dir, f)
            if os.path.exists(d):
                continue
            if mode == "link":
                try:
                    os.link(s, d)
                except OSError:
                    shutil.copy2(s, d)
            else:
                shutil.copy2(s, d)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-jsonl", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--mode", choices=["copy", "link"], default="copy")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.metadata_jsonl) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    print(f"待导入 {len(rows)} 条  mode={a.mode}  dst={a.dst}")

    for sub in ("models", "thumbnails", "metadata"):
        os.makedirs(os.path.join(a.dst, sub), exist_ok=True)
    db_path = os.path.join(a.dst, "materials.db")
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)

    ok, fail = [], []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        aid = safe_name(r.get("asset_id") or "")
        prob = []
        mp = r.get("model_path") or ""
        tp = r.get("thumbnail_path") or ""
        ef = r.get("excel_export_fields") or {}
        ot = r.get("object_taxonomy") or {}
        tr = r.get("taxonomy_review") or {}
        dd = r.get("milvus_dedup") or {}

        if not aid:
            prob.append("asset_id 为空")
        if not mp or not os.path.exists(mp):
            prob.append("模型文件不存在")
        if not tp or not os.path.exists(tp):
            prob.append("缩略图不存在")
        obj_ids = ef.get("object_tag_id_set") or []
        attr_ids = ef.get("attribute_tag_id_set") or []
        if not obj_ids:
            prob.append("对象标签为空")
        pp = r.get("physical_properties") or {}
        if not isinstance(pp, dict):
            prob.append("物理属性非字典")

        if prob:
            fail.append({"asset_id": aid, "problems": prob})
            continue

        try:
            mdir = os.path.join(a.dst, "models", aid)
            os.makedirs(mdir, exist_ok=True)
            nf = copy_tree(os.path.dirname(mp), mdir, a.mode)
            thumb_name = os.path.basename(tp)
            shutil.copy2(tp, os.path.join(a.dst, "thumbnails", aid + os.path.splitext(tp)[1]))
            with open(os.path.join(a.dst, "metadata", aid + ".json"), "w") as f:
                json.dump(r, f, ensure_ascii=False, indent=1)
            con.execute(
                "INSERT OR REPLACE INTO materials VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, ef.get("material_name") or "",
                 " > ".join(ot.get("path") or []),
                 ",".join(obj_ids), ",".join(attr_ids),
                 os.path.basename(mp), r.get("model_format") or "",
                 os.path.join("models", aid),
                 os.path.join("thumbnails", aid + os.path.splitext(tp)[1]),
                 json.dumps(pp, ensure_ascii=False),
                 dd.get("decision") or "", tr.get("review_status") or "",
                 ot.get("status") or "", time.strftime("%Y-%m-%d %H:%M:%S")))
            ok.append({"asset_id": aid, "files": nf, "model": os.path.basename(mp)})
        except Exception as e:
            fail.append({"asset_id": aid, "problems": [f"{type(e).__name__}: {e}"[:120]]})
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}  ok={len(ok)} fail={len(fail)}  {time.time()-t0:.0f}s", flush=True)

    con.commit()

    with open(os.path.join(a.dst, "manifest.jsonl"), "w") as f:
        for o in ok:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    dup = con.execute("SELECT COUNT(*) FROM materials WHERE dedup_decision='candidate_new_asset'").fetchone()[0]
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": os.path.abspath(a.metadata_jsonl),
        "mode": a.mode,
        "total_input": len(rows),
        "imported": len(ok),
        "failed": len(fail),
        "total_files": sum(o["files"] for o in ok),
        "elapsed_seconds": round(time.time() - t0, 1),
        "db": db_path,
        "by_review_status": dict(con.execute(
            "SELECT review_status, COUNT(*) FROM materials GROUP BY review_status").fetchall()),
        "by_dedup": dict(con.execute(
            "SELECT dedup_decision, COUNT(*) FROM materials GROUP BY dedup_decision").fetchall()),
        "failures": fail[:50],
    }
    with open(os.path.join(a.dst, "import_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print(f"\n导入完成: 成功 {len(ok)} / 失败 {len(fail)}  文件 {report['total_files']}  耗时 {report['elapsed_seconds']}s")
    if fail:
        for x in fail[:5]:
            print("  失败:", x["asset_id"], x["problems"])
    print(f"报告: {os.path.join(a.dst,'import_report.json')}")


if __name__ == "__main__":
    main()
