#!/usr/bin/env python3
"""01b 的 USD 版本替代：读包围盒几何（来自预计算索引），输出与 01b 完全相同的
   {output_dir}/geometry/geometry_v1.json，不改动下游 02a/02b。

为什么要这个：01b 用 trimesh 读模型，trimesh 不支持 USD，喂 usd_path 必然 failed。
本模块对 USD 资产走索引，其它格式仍可交给原 01b。

用法:
  python 01b_usd_geometry.py \
      --batch-manifest-jsonl batch_manifest_v1.jsonl \
      --geometry-index /media/frontop/1A6B6975E26D89CB/_physics/asset_geometry.jsonl \
      [--out-root /path/for/records/without/output_dir] \
      [--dry-run]

字段自适应：会依次尝试 output_dir / out_dir / output_directory / image_dir 等键；
模型路径按 glb>model>...>usd 的优先级找；资产名从路径里的 `.../<asset>/simready_usd/...` 提取。
"""
import argparse, json, os, re, sys

MODEL_FILE_KEYS = ["glb_path", "model_path", "model_file_path", "model_file",
                   "urdf_path", "usd_path", "usda_path", "usdc_path",
                   "asset_path", "obj_path", "ply_path", "fbx_path"]
OUTDIR_KEYS = ["output_dir", "out_dir", "output_directory", "image_dir", "work_dir", "dir"]
ASSET_RE = re.compile(r"([^/\\]+)[/\\]simready_usd[/\\]")


def load_index(path):
    idx = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            idx[r["asset"]] = r
    return idx


def pick(rec, keys):
    for k in keys:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return None


def asset_from_path(p):
    m = ASSET_RE.search(p or "")
    return m.group(1) if m else None


HASH_SUFFIX = re.compile(r"_[0-9a-f]{10}$")


def strip_hash(image_id):
    """00_prepare_batch_manifest 的 image_id = <stem>_<sha1[:10]>，去掉哈希还原 stem。"""
    if not image_id:
        return None
    return HASH_SUFFIX.sub("", str(image_id))


def load_source_manifest(path):
    by = {}
    if not path or not os.path.exists(path):
        return by
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("image_id"):
                by[str(r["image_id"])] = r
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-manifest-jsonl", required=True)
    ap.add_argument("--source-manifest-jsonl", default=None,
                    help="与 01b 同名参数；提供后从这里取模型路径，映射用的仍是 batch 的 image_id")
    ap.add_argument("--geometry-index",
                    default="/media/frontop/1A6B6975E26D89CB/_physics/asset_geometry.jsonl")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    idx = load_index(a.geometry_index)
    recs = [json.loads(l) for l in open(a.batch_manifest_jsonl) if l.strip()]
    src = load_source_manifest(a.source_manifest_jsonl)
    if not recs:
        print("batch manifest 是空的")
        return 1

    if a.dry_run:
        print(f"索引条目 {len(idx)}；批次记录 {len(recs)}")
        print(f"第一条记录的字段: {sorted(recs[0].keys())}")
        for k in OUTDIR_KEYS + MODEL_FILE_KEYS:
            if k in recs[0]:
                print(f"  命中键 {k} = {recs[0][k]}")
        return 0

    stat = {"ok": 0, "no_asset": 0, "not_in_index": 0, "no_outdir": 0}
    for r in recs:
        outdir = pick(r, OUTDIR_KEYS)
        if not outdir:
            iid = r.get("image_id") or r.get("id")
            if not (a.out_root and iid):
                stat["no_outdir"] += 1
                continue
            outdir = os.path.join(a.out_root, str(iid))

        model = pick(r, MODEL_FILE_KEYS) or ""
        if not model:
            srow = src.get(str(r.get("image_id"))) or {}
            model = pick(srow, MODEL_FILE_KEYS) or ""
        asset = (asset_from_path(model)
                 or r.get("asset")
                 or strip_hash(r.get("image_id"))
                 or strip_hash(model and os.path.basename(model).split(".")[0]))
        if not asset:
            stat["no_asset"] += 1
            continue
        hit = idx.get(asset)
        if not hit:
            stat["not_in_index"] += 1
            continue

        payload = {
            "image_id": r.get("image_id") or asset,
            "status": "ok",
            "model_path": hit["model_path"],
            "model_format": "usd",
            "geometry": dict(hit["geometry"]),
            "source": "usd_bbox_index",
        }
        d = os.path.join(outdir, "geometry")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "geometry_v1.json"), "w") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        stat["ok"] += 1

    print(f"写入 {stat['ok']} 个 geometry_v1.json")
    for k in ("no_asset", "not_in_index", "no_outdir"):
        if stat[k]:
            print(f"  跳过 {k}: {stat[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
