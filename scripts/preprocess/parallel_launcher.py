import subprocess
import sys
from pathlib import Path
from multiprocessing import Pool

# 配置
INPUT_DIR = Path("/home/frontop/图片/glb")
OUTPUT_DIR = Path("/home/frontop/图片/glb_thumbnails")
BLENDER_CMD = "/home/frontop/下载/blender-5.1.2-linux-x64/blender"  # 如果不在 PATH 中，请填写完整路径
RENDER_SCRIPT = Path("/home/frontop/physicalai_eval/tools/thumbnail_render.py")  # 上面那个脚本的路径
MAX_PROCS = 5  # 并行数量


def process_one(glb_file: Path):
    output_file = OUTPUT_DIR / f"{glb_file.stem}.png"
    cmd = [
        BLENDER_CMD,
        "--background",
        "--python", str(RENDER_SCRIPT),
        "--",
        "--input", str(glb_file),
        "--output", str(output_file),
    ]
    print(f"启动任务: {glb_file.name}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"失败: {glb_file.name}\n{result.stderr}")
        return False
    else:
        print(f"完成: {glb_file.name}")
        print(result.stdout)   # 打印材质/纹理调试信息
        return True


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    glb_files = [f for f in INPUT_DIR.glob("*.glb") if f.is_file()]
    if not glb_files:
        print(f"没有在 {INPUT_DIR} 找到 glb 文件")
        return

    print(f"共 {len(glb_files)} 个文件，使用 {MAX_PROCS} 个并行进程")

    with Pool(processes=MAX_PROCS) as pool:
        results = pool.map(process_one, glb_files)

    success = sum(results)
    failed = len(results) - success
    print(f"全部完成：成功 {success}，失败 {failed}")


if __name__ == "__main__":
    main()