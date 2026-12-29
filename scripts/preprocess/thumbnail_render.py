import bpy
import math
import sys
import argparse
from pathlib import Path
from mathutils import Vector

INPUT_DIR = Path("/home/frontop/图片")
OUTPUT_DIR = Path("/home/frontop/图片/glb_thumbnails")
RESOLUTION = 800


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.armatures,
        bpy.data.actions,
    ):
        unused = [x for x in datablocks if x.users == 0]
        for x in unused:
            datablocks.remove(x)


def setup_render(output_path: str):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = RESOLUTION
    scene.render.resolution_y = RESOLUTION
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = True
    scene.render.filepath = output_path
    scene.view_settings.exposure = -1.2   # 整体压暗


def import_glb(filepath: str):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=filepath)
    after = set(bpy.data.objects)
    return list(after - before)


def get_mesh_objects(objects):
    return [obj for obj in objects if obj.type == "MESH"]


def compute_bbox_world(objects):
    mesh_objects = get_mesh_objects(objects)
    if not mesh_objects:
        raise RuntimeError("导入后没有发现 MESH 对象")
    coords = []
    for obj in mesh_objects:
        for corner in obj.bound_box:
            coords.append(obj.matrix_world @ Vector(corner))
    min_x = min(v.x for v in coords)
    min_y = min(v.y for v in coords)
    min_z = min(v.z for v in coords)
    max_x = max(v.x for v in coords)
    max_y = max(v.y for v in coords)
    max_z = max(v.z for v in coords)
    min_v = Vector((min_x, min_y, min_z))
    max_v = Vector((max_x, max_y, max_z))
    center = (min_v + max_v) / 2.0
    size = max_v - min_v
    radius = size.length / 2.0
    return min_v, max_v, center, size, radius


def center_model(imported_objects):
    top_level = [obj for obj in imported_objects if obj.parent is None]
    _, _, center, _, _ = compute_bbox_world(imported_objects)
    for obj in top_level:
        obj.location -= center


def add_camera_and_lights(imported_objects):
    _, _, center, size, radius = compute_bbox_world(imported_objects)
    target = Vector((0.0, 0.0, 0.0))
    view_dir = Vector((1.7, -1.7, 1.2)).normalized()
    fov = math.radians(40.0)
    distance = max(1.2, radius / math.tan(fov / 2.0) * 1.35)
    camera_location = target + view_dir * distance

    bpy.ops.object.camera_add(location=camera_location)
    camera = bpy.context.object
    bpy.context.scene.camera = camera
    camera.data.angle = fov
    camera.data.clip_start = 0.01
    camera.data.clip_end = max(100.0, distance * 10.0)
    direction = target - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # 主光 (Area) - 大幅度降低能量
    bpy.ops.object.light_add(type="AREA", location=(distance * 0.9, -distance * 0.9, distance * 0.8))
    key = bpy.context.object
    key.data.energy = 350
    key.data.size = max(2.0, radius * 1.2)
    direction = target - key.location
    key.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # 辅助光 (Sun)
    bpy.ops.object.light_add(type="SUN", location=(0, 0, distance * 2.0))
    sun = bpy.context.object
    sun.data.energy = 0.15
    sun.rotation_euler = (math.radians(35), 0.0, math.radians(45))

    # 世界环境（暗灰，低强度）
    world = bpy.data.worlds.new("ThumbWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.3, 0.3, 0.3, 1.0)
    bg.inputs[1].default_value = 0.1
    bpy.context.scene.world = world


def render_one(input_path: str, output_path: str):
    print(f"========== 开始处理: {input_path} ==========")
    clear_scene()
    imported = import_glb(str(input_path))

    # 调试信息（可选，可注释掉）
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bc_input = bsdf.inputs["Base Color"]
            if bc_input.is_linked:
                from_node = bc_input.links[0].from_node
                print(f"[{mat.name}] Base Color 来自节点: {from_node.name} ({from_node.type})")
            else:
                print(f"[{mat.name}] Base Color 默认值: {bc_input.default_value[:]}")

    if not imported:
        raise RuntimeError("导入失败，没有生成任何对象")

    center_model(imported)
    add_camera_and_lights(imported)
    setup_render(str(output_path))
    bpy.ops.render.render(write_still=True)
    print(f"输出成功: {output_path}")


def batch_mode():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    glb_files = [f for f in INPUT_DIR.glob("*.glb") if f.is_file()]
    if not glb_files:
        print(f"错误：在 {INPUT_DIR} 中没有找到任何 .glb 文件")
        return
    print(f"找到 {len(glb_files)} 个文件，开始批量处理...")
    success = 0
    failed = 0
    for path in glb_files:
        try:
            output = OUTPUT_DIR / f"{path.stem}.png"
            render_one(str(path), str(output))
            success += 1
        except Exception as e:
            failed += 1
            print(f"处理失败: {path}\n错误信息: {e}")
    print(f"========== 完成 ==========\n成功: {success}\n失败: {failed}")


def parse_args(args_str=None):
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="输入 GLB 文件路径")
    parser.add_argument("--output", type=str, help="输出 PNG 文件路径")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if args.input and args.output:
        render_one(args.input, args.output)
    else:
        batch_mode()