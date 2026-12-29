#!/usr/bin/env bash
set -u

BLENDER="/home/frontop/下载/blender-5.1.2-linux-x64/blender"
SCRIPT="/home/frontop/physicalai_eval/tools/batch_obj_to_glb_omniobject3d.py"

if [[ ! -x "$BLENDER" ]]; then
    echo "错误：找不到 Blender 可执行文件：$BLENDER"
    exit 1
fi

if [[ ! -f "$SCRIPT" ]]; then
    echo "错误：找不到转换脚本：$SCRIPT"
    exit 1
fi

"$BLENDER" \
    -b \
    --python-exit-code 2 \
    --python "$SCRIPT" \
    -- \
    "$@"
