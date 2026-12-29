#!/usr/bin/env python3
"""按名册提取 USD 几何（包围盒 / 体积 / 面数）

必须在 Isaac Sim 的 python.sh + pxr 环境里跑:
  L=/home/frontop/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311
  env PYTHONPATH="$L" LD_LIBRARY_PATH="$L/bin:$L/bin/deps" \
    /home/frontop/isaacsim/python.sh geom_from_roster.py --roster <roster.csv> --out <jsonl>

要点:
- 用默认 Usd.Stage.Open（**不要 LoadAll**）：包围盒取已授权 extent，展开 payload 会慢 10 倍以上
- 遍历必须带 TraverseInstanceProxies，否则 mesh/points 全 0（SimReady 大量用 instance）
- key 用 image_stem，与流水线 image_id 前缀一致
"""
import argparse, csv, json, os, sys
from pxr import Usd, UsdGeom, Gf


def extract(entry):
    rec = {"status": "failed", "error": ""}
    try:
        st = Usd.Stage.Open(entry)
        if not st:
            rec["error"] = "stage_open_failed"
            return rec
        pred = Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)
        prims = list(Usd.PrimRange(st.GetPseudoRoot(), pred))
        meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
        npts = nfaces = 0
        for p in meshes:
            m = UsdGeom.Mesh(p)
            pts = m.GetPointsAttr().Get()
            if pts:
                npts += len(pts)
            fc = m.GetFaceVertexCountsAttr().Get()
            if fc:
                nfaces += len(fc)
        # 世界包围盒（stage 单位）
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        rng = cache.ComputeWorldBound(st.GetPseudoRoot()).ComputeAlignedRange()
        mn, mx = rng.GetMin(), rng.GetMax()
        L0 = [max(mx[i] - mn[i], 0.0) for i in range(3)]
        bbox_source = "BBoxCache"
        if min(L0) <= 0.0 or L0[0] * L0[1] * L0[2] <= 1e-12:
            # 兜底：extent 未授权时 BBoxCache 返回空，改用逐 mesh 顶点的 local bbox × world 变换
            vmn, vmx = None, None
            for p in meshes:
                pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
                if not pts:
                    continue
                mx_ = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                lo = [min(v[i] for v in pts) for i in range(3)]
                hi = [max(v[i] for v in pts) for i in range(3)]
                for cx in (lo[0], hi[0]):
                    for cy in (lo[1], hi[1]):
                        for cz in (lo[2], hi[2]):
                            w = mx_.Transform(Gf.Vec3d(cx, cy, cz))
                            if vmn is None:
                                vmn = [w[0], w[1], w[2]]
                                vmx = [w[0], w[1], w[2]]
                            else:
                                for k in range(3):
                                    vmn[k] = min(vmn[k], w[k])
                                    vmx[k] = max(vmx[k], w[k])
            if vmn is not None:
                mn = Gf.Vec3d(*vmn)
                mx = Gf.Vec3d(*vmx)
                bbox_source = "vertex_fallback"
        # 关键：Omniverse packs 多为 cm 建模，metersPerUnit=0.01；HuggingFace simready 是 1.0
        mpu = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0)
        L = [max(mx[i] - mn[i], 0.0) * mpu for i in range(3)]
        mn = [mn[i] * mpu for i in range(3)]
        mx = [mx[i] * mpu for i in range(3)]
        rec.update({
            "status": "ok",
            "mesh_count": len(meshes),
            "num_vertices": npts,
            "num_faces": nfaces,
            "length_x": round(L[0], 6),
            "length_y": round(L[1], 6),
            "length_z": round(L[2], 6),
            "volume": round(L[0] * L[1] * L[2], 9),
            "bounds_min": [round(mn[i], 6) for i in range(3)],
            "bounds_max": [round(mx[i], 6) for i in range(3)],
            "unit": "meters",
            "meters_per_unit": mpu,
            "scale_factor": mpu,
            "scale_reason": "usd_stage_meters_per_unit",
            "prims": len(prims),
            "bbox_source": bbox_source,
        })
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.roster)))
    print(f"名册 {len(rows)} 条", flush=True)
    out = open(a.out, "w")
    ok = bad = 0
    for i, r in enumerate(rows, 1):
        g = extract(r["entry_abs"])
        rec = {
            "image_stem": r["image_stem"],
            "asset": r["asset"],
            "pack": r["pack"],
            "entry_abs": r["entry_abs"],
            "category_dir": r["category_dir"],
            "status": g.pop("status"),
            "geometry": g if g.get("error") == "" else None,
            "error": g.get("error", ""),
        }
        if rec["geometry"]:
            rec["geometry"].pop("error", None)
            ok += 1
        else:
            bad += 1
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 100 == 0:
            print(f"  {i}/{len(rows)}  ok={ok} bad={bad}", flush=True)
    out.close()
    print(f"\n完成: ok={ok}  failed={bad}  -> {a.out}")


if __name__ == "__main__":
    main()
