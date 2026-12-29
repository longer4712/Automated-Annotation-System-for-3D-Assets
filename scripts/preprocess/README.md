# 预览图 / 缩略图预处理

这条支路负责两类工作：

1. 把 OmniObject3D 的 `Scan.obj` + `Scan.mtl` + 贴图批量转成 GLB；
2. 用 Blender 的 EEVEE 把 GLB 渲染成 800×800、透明背景的 PNG 缩略图。

它是主流水线上游的预处理环节，产物可作为 00 的输入图片，也用于提交表的 `thumbnail_file_name` 和本地物料库的 `thumbnails/`。

## 目录

```text
scripts/preprocess/
├── batch_obj_to_glb_omniobject3d.py   # Blender 内执行：OBJ → GLB
├── run_obj_to_glb_omniobject3d.sh     # 启动上面脚本的 shell 包装
├── thumbnail_render.py                # Blender 内执行：GLB → 800×800 PNG
└── parallel_launcher.py               # 5 进程并行调度缩略图渲染
```

## 环境

- Blender 5.1.2（Linux x64），路径示例：`/home/frontop/下载/blender-5.1.2-linux-x64/blender`
- 无需额外 Python 依赖包；脚本在 Blender 自带的 Python 中运行
- 需要图形/OpenGL 环境；无头服务器上建议使用带 GPU 的桌面环境或虚拟显示

## OBJ → GLB

输入目录按“一个资产一个文件夹”组织：

```text
obj_asset_dirs/
└── bottle__bottle_001/
    ├── Scan.obj
    ├── Scan.mtl
    └── Scan.jpg
```

运行：

```bash
bash scripts/preprocess/run_obj_to_glb_omniobject3d.sh
```

默认输出到 `glb_asset_dirs/`，每个资产一个 `<资产目录名>.glb`。脚本会：

- 从 OBJ 的 `mtllib` 行和同名 `.mtl` 找材质文件；
- 检查贴图引用是否存在；
- 每个资产前用 `bpy.ops.wm.read_factory_settings(use_empty=True)` 清空场景，避免上一个资产的网格/材质残留；
- 导入 OBJ，导出 GLB；
- 校验 GLB 文件头 `glTF` 和文件大小，过小或文件头异常会报错；
- 结果写入 JSONL 日志。

## GLB → 缩略图

把 `.glb` 放进输入目录（默认 `/home/frontop/图片/glb/`），然后：

```bash
python scripts/preprocess/parallel_launcher.py
```

`parallel_launcher.py` 用 `multiprocessing.Pool` 起 5 个进程，每个进程调用一次：

```bash
blender --background --python thumbnail_render.py -- --input <x.glb> --output <x.png>
```

渲染设置：

- 引擎：EEVEE
- 分辨率：800×800
- 输出：PNG、RGBA、透明背景（`film_transparent=True`）
- 视角：固定右前上方，方向 `(1.7, -1.7, 1.2)`，FOV 40°
- 距离：按模型包围盒半径自动计算，`distance = max(1.2, radius / tan(FOV/2) * 1.35)`
- 曝光：`-1.2`
- 主光：Area Light，能量 350，尺寸随模型半径变化
- 辅助光：Sun Light，能量 0.15
- 环境：暗灰世界，强度 0.1

输出默认在 `/home/frontop/图片/glb_thumbnails/`，文件名与 GLB 同 stem。当前样本 18 个 GLB，对应 18 张 800×800 RGBA PNG；同目录还保留了 18 张原始 JPG。

## 与提交模板的衔接

- 10 的 USD/PNG 版本使用 `.png` 缩略图；
- 10 的 GLB/JPG 版本要求 `.jpg`。如果走 GLB/JPG 模板，需要把 PNG 转成同名 JPG，或修改导出脚本的后缀逻辑；
- 透明背景 PNG 在深色/浅色 UI 上需要先合成底色，直接使用可能出现黑边或看不清。

## 迁移时要改的路径

- `thumbnail_render.py` 顶部 `INPUT_DIR` / `OUTPUT_DIR`（仅 batch 模式使用）
- `parallel_launcher.py` 的 `INPUT_DIR`、`OUTPUT_DIR`、`BLENDER_CMD`、`RENDER_SCRIPT`
- `batch_obj_to_glb_omniobject3d.py` 的 `DEFAULT_INPUT_ROOT` / `DEFAULT_OUTPUT_ROOT`
- `run_obj_to_glb_omniobject3d.sh` 的 `BLENDER`、`SCRIPT`

仓库保留作者环境的绝对路径，部署到新机器时请统一修改。
