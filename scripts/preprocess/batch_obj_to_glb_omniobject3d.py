#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import shlex
import sys
import traceback
from datetime import datetime
from pathlib import Path

import bpy


DATASET_NAME = "omniobject3d"

DEFAULT_INPUT_ROOT = Path(
    "/home/frontop/physicalai_eval/external_datasets/"
    "omniobject3d_industrial_v1/"
    "one_to_one_obj_thumbnail_pairs_v1/"
    "obj_asset_dirs"
)

DEFAULT_OUTPUT_ROOT = Path(
    "/home/frontop/physicalai_eval/external_datasets/"
    "omniobject3d_industrial_v1/"
    "one_to_one_obj_thumbnail_pairs_v1/"
    "glb_asset_dirs"
)

TEXTURE_COMMANDS = {
    "map_kd",
    "map_ka",
    "map_ks",
    "map_ke",
    "map_ns",
    "map_d",
    "map_bump",
    "bump",
    "disp",
    "decal",
    "norm",
}


def parse_script_args() -> argparse.Namespace:
    """
    Blender 自己的参数位于 -- 之前，
    传给本脚本的参数位于 -- 之后。
    """
    argv = sys.argv

    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(
        description="omniobject3d OBJ + MTL + texture 批量转换 GLB"
    )

    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="OBJ 资产根目录",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="GLB 输出根目录",
    )

    parser.add_argument(
        "--asset-id",
        default=None,
        help=(
            "只处理指定资产目录，例如 bottle__bottle_001；"
            "不填写时处理整个输入根目录"
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已经存在的 GLB",
    )

    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="批处理结束后只要有失败项，就让命令返回非零状态码",
    )

    return parser.parse_args(argv)


def reset_blender_scene() -> None:
    """
    每处理一个 OBJ 前恢复为空场景。

    避免上一个资产的网格、材质和图片残留到下一个 GLB，
    也能降低大批量处理时的内存累积。
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)


def discover_obj_files(
    input_root: Path,
    asset_id: str | None,
) -> list[Path]:
    if asset_id:
        target = input_root / asset_id

        if not target.exists():
            raise FileNotFoundError(
                f"指定资产目录不存在：{target}"
            )

        search_root = target
    else:
        search_root = input_root

    return sorted(
        path
        for path in search_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".obj"
    )


def find_referenced_mtl_files(obj_path: Path) -> list[Path]:
    """
    从 OBJ 的 mtllib 行中寻找 MTL 文件。
    如果没有 mtllib，则尝试寻找同名 MTL。
    """
    mtl_paths: list[Path] = []

    try:
        lines = obj_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines()
    except Exception:
        lines = []

    for line in lines:
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        parts = stripped.split(maxsplit=1)

        if (
            len(parts) == 2
            and parts[0].lower() == "mtllib"
        ):
            try:
                names = shlex.split(parts[1])
            except ValueError:
                names = [parts[1].strip()]

            for name in names:
                candidate = (
                    obj_path.parent
                    / name.replace("\\", "/")
                )

                if candidate not in mtl_paths:
                    mtl_paths.append(candidate)

    if not mtl_paths:
        same_name = obj_path.with_suffix(".mtl")

        if same_name.exists():
            mtl_paths.append(same_name)

    return mtl_paths


def find_texture_references(
    mtl_path: Path,
) -> list[Path]:
    """
    提取 MTL 中常见贴图引用。

    OmniObject3D 当前示例通常类似：
        map_Kd Scan.jpg
    """
    texture_paths: list[Path] = []

    if not mtl_path.exists():
        return texture_paths

    lines = mtl_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines()

    for line in lines:
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        try:
            tokens = shlex.split(stripped)
        except ValueError:
            tokens = stripped.split()

        if len(tokens) < 2:
            continue

        command = tokens[0].lower()

        if command not in TEXTURE_COMMANDS:
            continue

        # 常见 MTL 中贴图文件一般位于最后一个参数
        texture_name = tokens[-1].replace("\\", "/")
        texture_path = mtl_path.parent / texture_name

        if texture_path not in texture_paths:
            texture_paths.append(texture_path)

    return texture_paths


def preflight_asset(obj_path: Path) -> dict:
    """
    转换前检查 OBJ、MTL 和纹理引用。
    发现缺失时记录警告，但仍允许 Blender 尝试导入。
    """
    warnings: list[str] = []

    mtl_paths = find_referenced_mtl_files(obj_path)

    if not mtl_paths:
        warnings.append("OBJ 中未发现可用的 MTL 引用")

    missing_mtls = [
        str(path)
        for path in mtl_paths
        if not path.exists()
    ]

    if missing_mtls:
        warnings.append(
            "缺少 MTL：" + "; ".join(missing_mtls)
        )

    texture_paths: list[Path] = []

    for mtl_path in mtl_paths:
        texture_paths.extend(
            find_texture_references(mtl_path)
        )

    # 去重
    texture_paths = list(
        dict.fromkeys(texture_paths)
    )

    missing_textures = [
        str(path)
        for path in texture_paths
        if not path.exists()
    ]

    if missing_textures:
        warnings.append(
            "缺少纹理：" + "; ".join(missing_textures)
        )

    return {
        "mtl_files": [str(path) for path in mtl_paths],
        "texture_files": [
            str(path) for path in texture_paths
        ],
        "missing_mtl_files": missing_mtls,
        "missing_texture_files": missing_textures,
        "warnings": warnings,
    }


def build_output_path(
    obj_path: Path,
    input_root: Path,
    output_root: Path,
) -> Path:
    """
    GLB 直接输出到 glb_asset_dirs 根目录。

    示例输入：
    obj_asset_dirs/bottle__bottle_001/Scan.obj

    示例输出：
    glb_asset_dirs/bottle__bottle_001.glb
    """
    asset_id = obj_path.parent.name
    return output_root / f"{asset_id}.glb"

def inspect_imported_scene() -> dict:
    objects = list(bpy.context.scene.objects)

    mesh_objects = [
        obj for obj in objects
        if obj.type == "MESH"
    ]

    renderable_objects = [
        obj for obj in objects
        if obj.type in {
            "MESH",
            "CURVE",
            "SURFACE",
            "META",
            "FONT",
        }
    ]

    material_names: set[str] = set()

    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material:
                material_names.add(
                    slot.material.name
                )

    image_records: list[dict] = []

    for image in bpy.data.images:
        if image.source != "FILE":
            continue

        raw_path = image.filepath
        absolute_path = bpy.path.abspath(raw_path)

        image_records.append({
            "name": image.name,
            "filepath": raw_path,
            "absolute_path": absolute_path,
            "exists": Path(absolute_path).exists(),
        })

    return {
        "object_count": len(objects),
        "mesh_count": len(mesh_objects),
        "renderable_object_count": len(
            renderable_objects
        ),
        "material_count": len(material_names),
        "material_names": sorted(material_names),
        "images": image_records,
    }


def validate_glb(output_path: Path) -> dict:
    if not output_path.exists():
        raise RuntimeError(
            f"GLB 未生成：{output_path}"
        )

    file_size = output_path.stat().st_size

    if file_size < 100:
        raise RuntimeError(
            f"GLB 文件过小，可能导出异常："
            f"{output_path}，大小={file_size}"
        )

    with output_path.open("rb") as file:
        magic = file.read(4)

    if magic != b"glTF":
        raise RuntimeError(
            f"GLB 文件头异常：{output_path}"
        )

    return {
        "output_size_bytes": file_size,
        "glb_magic_valid": True,
    }


def convert_one(
    obj_path: Path,
    output_path: Path,
) -> dict:
    preflight = preflight_asset(obj_path)

    reset_blender_scene()

    print(f"导入 OBJ：{obj_path}")

    import_result = bpy.ops.wm.obj_import(
        filepath=str(obj_path),
    )

    if "FINISHED" not in import_result:
        raise RuntimeError(
            f"OBJ 导入失败：{import_result}"
        )

    bpy.context.view_layer.update()

    scene_info = inspect_imported_scene()

    if scene_info["renderable_object_count"] == 0:
        raise RuntimeError(
            "OBJ 导入后没有发现可导出的几何对象"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 防止失败时留下旧的、不完整的文件
    if output_path.exists():
        output_path.unlink()

    print(f"导出 GLB：{output_path}")

    # GLB 默认会将纹理封装进单个二进制文件。
    # 场景每次都已清空，因此直接导出整个场景。
    export_result = bpy.ops.export_scene.gltf(
        filepath=str(output_path),
        export_format="GLB",
    )

    if "FINISHED" not in export_result:
        raise RuntimeError(
            f"GLB 导出失败：{export_result}"
        )

    validation = validate_glb(output_path)

    return {
        "preflight": preflight,
        "scene": scene_info,
        "validation": validation,
    }


def append_jsonl(
    log_path: Path,
    record: dict,
) -> None:
    with log_path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
            )
            + "\n"
        )


def main() -> None:
    args = parse_script_args()

    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    if not input_root.exists():
        raise FileNotFoundError(
            f"输入根目录不存在：{input_root}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    obj_files = discover_obj_files(
        input_root=input_root,
        asset_id=args.asset_id,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_dir = output_root / "_logs"
    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        log_dir
        / f"obj_to_glb_{timestamp}.jsonl"
    )

    print("========================================")
    print(f"数据集：{DATASET_NAME}")
    print(f"输入目录：{input_root}")
    print(f"输出目录：{output_root}")
    print(f"发现 OBJ：{len(obj_files)}")
    print(f"运行日志：{log_path}")
    print("========================================")

    if not obj_files:
        print("没有发现 OBJ 文件，任务结束")
        return

    success_count = 0
    skipped_count = 0
    failed_count = 0

    for index, obj_path in enumerate(
        obj_files,
        start=1,
    ):
        output_path = build_output_path(
            obj_path=obj_path,
            input_root=input_root,
            output_root=output_root,
        )

        asset_id = obj_path.parent.name

        print()
        print(
            f"[{index}/{len(obj_files)}] "
            f"资产：{asset_id}"
        )

        base_record = {
            "dataset_name": DATASET_NAME,
            "asset_id": asset_id,
            "source_obj": str(obj_path),
            "output_glb": str(output_path),
            "timestamp": datetime.now().isoformat(),
        }

        if output_path.exists() and not args.overwrite:
            skipped_count += 1

            record = {
                **base_record,
                "status": "skipped_existing",
                "output_size_bytes":
                    output_path.stat().st_size,
            }

            append_jsonl(log_path, record)

            print(
                f"跳过，GLB 已存在：{output_path}"
            )
            continue

        try:
            details = convert_one(
                obj_path=obj_path,
                output_path=output_path,
            )

            success_count += 1

            record = {
                **base_record,
                "status": "success",
                **details,
            }

            append_jsonl(log_path, record)

            print(f"转换成功：{output_path}")
            print(
                "输出大小："
                f"{details['validation']['output_size_bytes']} "
                "bytes"
            )

            warnings = details[
                "preflight"
            ]["warnings"]

            for warning in warnings:
                print(f"警告：{warning}")

        except Exception as exc:
            failed_count += 1

            record = {
                **base_record,
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }

            append_jsonl(log_path, record)

            print(f"转换失败：{exc}")

    print()
    print("============= 处理完成 =============")
    print(f"成功：{success_count}")
    print(f"跳过：{skipped_count}")
    print(f"失败：{failed_count}")
    print(f"日志：{log_path}")
    print("====================================")

    if failed_count and args.fail_on_error:
        raise RuntimeError(
            f"共有 {failed_count} 个资产转换失败，"
            f"请检查日志：{log_path}"
        )


if __name__ == "__main__":
    main()
