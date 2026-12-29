"""用 pxr 把 usd 转成 ply（trimesh 可读），供 01b 算几何。"""
import os, sys, json
from pathlib import Path
import numpy as np

BASE=Path("/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1")
MODEL_DIR=BASE/"input_models"
MODEL_SUFFIXES={".glb",".gltf",".usd",".usda",".usdc",".urdf",".obj",".ply",".fbx",".stl"}

def sanitize(stem):
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)

def find_usd(stem, name_map):
    real=name_map.get(stem, stem)
    for s in MODEL_SUFFIXES:
        p=MODEL_DIR/f"{real}{s}"
        if p.is_file(): return p
    folder=MODEL_DIR/real
    if folder.is_dir():
        for s in MODEL_SUFFIXES:
            p=folder/"simready_usd"/f"sm_{real}_01{s}"
            if p.is_file(): return p
        for p in folder.rglob("*"):
            if p.is_file() and p.stem==real and p.suffix.lower() in MODEL_SUFFIXES:
                return p
        cands=[p for p in folder.rglob("*.usd") if p.is_file()]
        if cands: return sorted(cands)[0]
    return None

def usd_to_arrays(path):
    from pxr import Usd, UsdGeom
    stage=Usd.Stage.Open(str(path))
    if not stage: raise ValueError(f"cannot open {path}")
    stage.Load()
    V=[]; F=[]; off=0
    # simready 的 mesh 在 payloads 里，Traverse 不深入 instance，
    # 用 PrimRange + TraverseInstanceProxies；再兜底直接扫子层
    try:
        prims=list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    except Exception:
        prims=list(stage.Traverse())
    if not any(p.IsA(UsdGeom.Mesh) for p in prims):
        # 兜底：从 ComputeAllDependencies 找所有 layer，逐个读 mesh
        from pxr import UsdUtils
        layers,assets,unres=UsdUtils.ComputeAllDependencies(str(path))
        for lay in layers:
            try:
                st2=Usd.Stage.Open(lay)
                if not st2: continue
                st2.Load()
                prims += list(Usd.PrimRange.Stage(st2, Usd.TraverseInstanceProxies()))
            except Exception: pass
    for prim in prims:
        if not prim or not prim.IsA(UsdGeom.Mesh): continue
        mesh=UsdGeom.Mesh(prim)
        pts=mesh.GetPointsAttr().Get()
        if not pts: continue
        v=np.asarray([[p[0],p[1],p[2]] for p in pts], dtype=np.float64)
        counts=mesh.GetFaceVertexCountsAttr().Get() or []
        indices=mesh.GetFaceVertexIndicesAttr().Get() or []
        f=[]; i=0
        for c in counts:
            poly=list(indices[i:i+c]); i+=c
            for k in range(1, len(poly)-1):
                f.append([poly[0]+off, poly[k]+off, poly[k+1]+off])
        if f:
            V.append(v); F.append(np.asarray(f, dtype=np.int64)); off+=len(v)
    if not V: raise ValueError("no mesh")
    return np.vstack(V), np.vstack(F)

def write_ply(path, V, F):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for p in V: f.write(f"{p[0]} {p[1]} {p[2]}\n")
        for t in F: f.write(f"3 {t[0]} {t[1]} {t[2]}\n")

def main():
    name_map={}
    for d in MODEL_DIR.iterdir():
        if d.is_dir() or (d.is_symlink() and d.is_dir()):
            name_map.setdefault(sanitize(d.name), d.name)
            name_map[d.name]=d.name
    # 找所有 image_id
    bm=BASE/"batch_manifest_v1.jsonl"
    stems=[]
    for line in open(bm, encoding="utf-8"):
        if not line.strip(): continue
        iid=json.loads(line)["image_id"]
        parts=iid.rsplit("_",1)
        stems.append(parts[0] if len(parts)==2 and len(parts[1])==10 else iid)
    print(f"待转 {len(stems)} 个")
    ok=0; fail=[]
    for s in stems:
        real=name_map.get(s,s)
        out=MODEL_DIR/f"{real}.ply"
        if out.exists() and out.stat().st_size>100:
            ok+=1; continue
        u=find_usd(s, name_map)
        if not u:
            fail.append((s,"找不到 usd")); continue
        try:
            V,F=usd_to_arrays(u)
            write_ply(out, V, F)
            ok+=1
        except Exception as e:
            fail.append((s,str(e)[:60]))
    print(f"成功 {ok}，失败 {len(fail)}")
    for x in fail[:5]: print(f"  {x}")

if __name__=="__main__":
    main()
