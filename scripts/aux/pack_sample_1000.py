#!/usr/bin/env python3
"""从 omniverse packs 抽样 1000 条 → 生成名册 + 800x800 图片

用法:
  python pack_sample_1000.py --picked /tmp/picked.json --dst <input_images> --csv <roster.csv>

设计要点:
- 图片命名 = <asset>.png；跨包同名时后出现的加 __<包短名>，保证平铺目录内唯一
- 缩略图来源 = <usd所在目录>/.thumbs/{256x256,512x512}/<usd名>.png，缺失则全包 glob 兜底
- 只读 packs，不改动原始数据
"""
import argparse, csv, json, os, glob, re, collections
from PIL import Image

PK = "/home/frontop/omniverse_assets/packs"

SHORT = {
    "Industrial_NVD@10012": "industrial",
    "Residential_NVD@10012": "residential",
    "Showcases_Content_NVD@1011": "showcases",
    "SimReady_Containers_Shipping_01_NVD@10010": "sr_containers01",
    "SimReady_Containers_Shipping_02_NVD@10010": "sr_containers02",
    "SimReady_Furniture_Misc_01_NVD@10010": "sr_furniture",
    "SimReady_Warehouse_01_NVD@10010": "sr_warehouse01",
    "SimReady_Warehouse_02_NVD@10010": "sr_warehouse02",
    "Warehouse_NVD@10013": "warehouse",
}


def find_thumb(pack, entry_rel):
    """在 usd 同目录 .thumbs 下找 <name>.usd.png"""
    usd_abs = os.path.join(PK, pack, entry_rel)
    d = os.path.dirname(usd_abs)
    name = os.path.basename(usd_abs)
    for sub in ("256x256", "512x512", ""):
        p = os.path.join(d, ".thumbs", sub, name + ".png") if sub else os.path.join(d, ".thumbs", name + ".png")
        if os.path.exists(p):
            return p
    # 兜底：同目录 .thumbs 递归
    got = glob.glob(os.path.join(d, ".thumbs", "**", name + ".png"), recursive=True)
    if got:
        return sorted(got)[0]
    # 再兜底：父目录 .thumbs（SimReady 偶见）
    parent = os.path.dirname(d)
    got = glob.glob(os.path.join(parent, ".thumbs", "**", name + ".png"), recursive=True)
    return sorted(got)[0] if got else None


def fit_square(im, side=800):
    im = im.convert("RGB")
    w, h = im.size
    s = min(side / w, side / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(im, ((side - nw) // 2, (side - nh) // 2))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picked", default="/tmp/picked.json")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--side", type=int, default=800)
    ap.add_argument("--skip-images", action="store_true")
    a = ap.parse_args()

    picked = json.load(open(a.picked))
    # 同名冲突：按 pack 名排序，第一个用本名，其余加包短名
    by_asset = collections.defaultdict(list)
    for r in picked:
        by_asset[r["asset"]].append(r)
    for asset, lst in by_asset.items():
        if len(lst) == 1:
            lst[0]["img_stem"] = asset
        else:
            for i, r in enumerate(sorted(lst, key=lambda x: x["pack"])):
                r["img_stem"] = asset if i == 0 else f"{asset}__{SHORT.get(r['pack'],'p')}"

    os.makedirs(a.dst, exist_ok=True)
    out = []
    ok = miss_img = 0
    for i, r in enumerate(picked, 1):
        thumb = find_thumb(r["pack"], r["entry_usd"])
        usd_abs = os.path.join(PK, r["pack"], r["entry_usd"])
        rec = {
            "image_stem": r["img_stem"],
            "asset": r["asset"],
            "pack": r["pack"],
            "entry_usd": r["entry_usd"],
            "entry_abs": usd_abs,
            "category_dir": r["category_dir"],
            "thumb_src": thumb or "",
            "image_path": os.path.join(a.dst, r["img_stem"] + ".png"),
            "image_status": "",
        }
        if not os.path.exists(usd_abs):
            rec["image_status"] = "usd_missing"
        elif not thumb:
            rec["image_status"] = "thumb_missing"
            miss_img += 1
        else:
            if not a.skip_images:
                with Image.open(thumb) as im:
                    fit_square(im, a.side).save(rec["image_path"], "PNG", compress_level=6)
            rec["image_status"] = "ok"
            ok += 1
        out.append(rec)
        if i % 200 == 0:
            print(f"  {i}/{len(picked)} …", flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\n名册: {a.csv}  ({len(out)} 行)")
    print(f"图片: {ok} 成功 / {miss_img} 缺缩略图")
    bad = [x for x in out if x["image_status"] != "ok"]
    if bad:
        print("异常条目:")
        for x in bad[:10]:
            print("   ", x["image_status"], x["image_stem"], x["entry_usd"][:80])


if __name__ == "__main__":
    main()
