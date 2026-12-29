#!/usr/bin/env bash
# 批次3（1000 条，来自 omniverse packs 按比例抽样）执行脚本
#
# 与批次2 的差异：
#   1. 日志前缀 b3_，几何索引换成 pack_geom_index.jsonl（packs 的 mpu=0.01 已换算成米）
#   2. 05 去重带自动重试（Milvus 会不定时进入 Initializing，批次1/2 都因此中断过）
#   3. 每阶段打印耗时，结尾给总耗时
#
# 用法：
#   bash run_batch3.sh                        # 从 01 开始跑全部
#   bash run_batch3.sh --from 05_dedup        # 从指定阶段续跑
#   bash run_batch3.sh --from 02c_object_candidates
#   bash run_batch3.sh --dry-run              # 只打印命令，不执行
#   OBJECT_EMBED_BATCH=16 bash run_batch3.sh  # 02c 嵌入批次调小（OOM 时用）
set -u

BASE=/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1
PY_QWEN=/home/frontop/miniconda3/envs/qwen3vl_embed8b/bin/python
PY_SAM2=/home/frontop/miniconda3/envs/grounded_sam2/bin/python
PY_MILVUS=/home/frontop/miniconda3/envs/milvus_env/bin/python
GEOM=/home/frontop/WorkBuddy/2026-10-27-14-14-54/dl/01b_usd_geometry.py
GIDX="$BASE/pack_geom_index.jsonl"
T0=$(date +%s)

FROM=""
SKIP=0
DRYRUN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from)    shift; FROM="${1:-}"; SKIP=1 ;;
    --dry-run) DRYRUN=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "未知参数: $1"; exit 2 ;;
  esac
  shift
done

cd "$BASE" || exit 1
mkdir -p logs

run() {
  local tag="$1"; shift
  local log="$BASE/logs/b3_${tag}.log"
  if [ "$SKIP" = "1" ]; then
    if [ "$tag" = "$FROM" ]; then SKIP=0; else echo "=== 跳过 $tag（--from $FROM）==="; return 0; fi
  fi
  echo ""
  echo "========== [$(date +%H:%M:%S)] $tag =========="
  echo "CMD: $*"
  [ "$DRYRUN" = "1" ] && return 0
  local t=$(date +%s)
  "$@" > "$log" 2>&1
  local rc=$?
  local d=$(( $(date +%s) - t ))
  echo "退出码 $rc  耗时 ${d}s  日志 $log"
  tail -4 "$log"
  return $rc
}

# 带 Milvus 自愈的重试：最多 3 次，每次失败后等 30s 并复查端口
run_milvus() {
  local tag="$1"; shift
  local i
  for i in 1 2 3; do
    if [ "$i" -gt 1 ]; then
      echo "--- $tag 第 $i 次尝试（Milvus 抖动重试）---"
      sleep 30
      milvus_up || echo "  !! Milvus 仍不通，继续尝试（可能仍在 Initializing）"
    fi
    run "$tag" "$@" && return 0
    echo "  $tag 第 $i 次失败"
  done
  die "$tag 连续 3 次失败"
}

die() { echo ""; echo "!! $*"; exit 1; }
milvus_up() { timeout 3 bash -c 'nc -vz 127.0.0.1 19530' >/dev/null 2>&1; }
need_milvus() {
  [ "$DRYRUN" = "1" ] && { echo "Milvus: (dry-run 不检查)"; return 0; }
  milvus_up || die "Milvus 19530 不通。先执行：
     bash /media/frontop/1A6B6975E26D89CB/start_milvus.sh
   或 sudo docker start milvus-etcd milvus-minio milvus-standalone"
  echo "Milvus 19530 : 通"
}

# ---------------- 前置检查 ----------------
echo "========== 批次3：1000 条（omniverse packs）=========="
echo "manifest   : $(wc -l < batch_manifest_v1.jsonl) 条"
echo "input_images: $(ls input_images 2>/dev/null | grep -c '\.png$') 张"
echo "几何索引   : $(wc -l < "$GIDX" 2>/dev/null || echo 0) 条"

"$PY_QWEN" - "$BASE" <<'EOF' || exit 1
import json, os, sys
B = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(B, "batch_manifest_v1.jsonl"))]
miss = [r["image_id"] for r in rows if not os.path.exists(r["image_path"])]
if miss:
    print(f"!! {len(miss)} 条图片缺失，例如 {miss[:3]}")
    sys.exit(1)
dup = len({r["image_path"] for r in rows}) != len(rows)
if dup:
    print("!! 存在重复 image_path，02a 会互相覆盖")
    sys.exit(1)
print(f"校验通过：{len(rows)} 条，图片全部存在且不重复")
EOF

need_milvus
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "!! 看不到 GPU（沙箱限制或驱动异常）"

# ---------------- 01 区域检测 ----------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run 01_target_regions "$PY_SAM2" scripts/01_make_target_regions_grounded_sam2_all_v1.py || die "01 失败"

# ---------------- 01b 几何（已有则跳过）----------------
MISS=$("$PY_QWEN" - "$BASE" <<'EOF'
import json, os, sys
B = sys.argv[1]
n = 0
for line in open(os.path.join(B, "batch_manifest_v1.jsonl")):
    r = json.loads(line)
    if not os.path.exists(os.path.join(r["output_dir"], "geometry", "geometry_v1.json")):
        n += 1
print(n)
EOF
)
echo ""
echo "=== 01b 检查：缺 geometry $MISS / 1000 ==="
if [ "$MISS" != "0" ]; then
  [ -f "$GIDX" ] || die "几何索引不存在：$GIDX（先跑 dl/geom_from_roster.py）"
  run 01b_geometry "$PY_QWEN" "$GEOM" \
      --batch-manifest-jsonl "$BASE/batch_manifest_v1.jsonl" \
      --geometry-index "$GIDX" || die "01b 失败"
else
  echo "已全部就位，跳过 01b"
fi

# ---------------- 02a 属性语义 ----------------
need_milvus          # 02a 每条都要查属性库，Milvus 挂了会整批失败且单条重跑很贵
export ATTRIBUTE_MILVUS_HOST=127.0.0.1
export ATTRIBUTE_MILVUS_PORT=19530
export ATTRIBUTE_MILVUS_COLLECTION=tag_category_attribute_selectable_v1
export ATTRIBUTE_MILVUS_PYTHON="$PY_MILVUS"
export EXPECTED_SELECTABLE_ATTRIBUTE_COUNT=274
export ALLOW_ATTRIBUTE_CACHE_FALLBACK=0
export MAX_VLM_REGIONS=1
export MAX_NEW_TOKENS=512
export MAX_OBJECT_NAME_CANDIDATES=4
export MAX_ATTRIBUTE_PROMPT_CHARS=15000
export MAX_ATTRIBUTE_SELECTIONS=6
export ATTRIBUTE_ALLOWED_LEVELS=3,4
run 02a_vlm_semantic "$PY_QWEN" scripts/02a_run_vlm_semantic_regions_batch_v1.py || die "02a 失败"

# ---------------- 02b 属性置信度 ----------------
export MAX_VLM_REGIONS=1
export STAGE02B_MAX_NEW_TOKENS=384
run 02b_attribute_confidence "$PY_QWEN" scripts/02b_score_selected_attributes_batch_v1.py || die "02b 失败"

# ---------------- 02c 对象候选 ----------------
export OBJECT_REQUIRE_LEAF=1
export OBJECT_RECALL_TOPK_PER_NAME=5
export OBJECT_MAX_OFFICIAL_TAG_CANDIDATES=4
export STAGE02C_MAX_NEW_TOKENS="${STAGE02C_MAX_NEW_TOKENS:-768}"
export OBJECT_EMBED_BATCH="${OBJECT_EMBED_BATCH:-32}"
run 02c_object_candidates "$PY_QWEN" scripts/02c_score_object_candidates_batch_v1.py || die "02c 失败"

# ---------------- 03 审核门 ----------------
export ATTRIBUTE_CONFIDENCE_THRESHOLD=0.80
export REJECT_MISSING_ATTRIBUTE_CONFIDENCE=1
export REQUIRE_STAGE02B_CONFIDENCE_FILE=1
export KEEP_ATTRIBUTE_PARENT_IDS=0
export ATTRIBUTE_FINAL_ALLOWED_LEVELS=3,4
run 03_review_gate "$PY_QWEN" scripts/03_review_gate_regions_batch_v1.py || die "03 失败"

# ---------------- 04 向量 ----------------
run 04_embedding "$PY_QWEN" scripts/04_embedding_text_regions_batch_v1.py || die "04 失败"

# ---------------- 05 去重（带自愈重试）----------------
need_milvus
run_milvus 05_dedup "$PY_QWEN" scripts/05_dedup_decision_regions_batch_v1.py --python-cmd "$PY_MILVUS"

# ---------------- 06 汇总 ----------------
run 06_summary "$PY_QWEN" scripts/06_final_region_asset_summary_v1.py || die "06 失败"

# ---------------- 08 层级映射 ----------------
export OBJECT_FINAL_ALLOWED_DEPTHS="${OBJECT_FINAL_ALLOWED_DEPTHS:-4}"
export OBJECT_MIN_COMPLETE_DEPTH="${OBJECT_MIN_COMPLETE_DEPTH:-4}"
export FORCE_ASSIGN_OBJECT_TAG="${FORCE_ASSIGN_OBJECT_TAG:-1}"
export REQUIRE_STAGE02C_FILE="${REQUIRE_STAGE02C_FILE:-1}"
export ALLOW_08_EMERGENCY_LEXICAL_FALLBACK="${ALLOW_08_EMERGENCY_LEXICAL_FALLBACK:-1}"
run 08_taxonomy_mapping "$PY_QWEN" scripts/08_hierarchical_taxonomy_attribute_mapping_v1.py || die "08 失败"

# ---------------- 02d 缺失标签提案（最慢，1000 条约 1.5h）----------------
run 02d_missing_taxonomy "$PY_QWEN" scripts/02d_propose_missing_object_taxonomy_v1.py || die "02d 失败"

# ---------------- 11 提案审核 ----------------
run 11_taxonomy_review "$PY_QWEN" scripts/11_review_gate_missing_object_taxonomy_v1.py || die "11 失败"

# ---------------- 12 导出 Excel ----------------
run 12_taxonomy_excel "$PY_QWEN" scripts/12_export_missing_object_taxonomy_excel_v1.py || die "12 失败"

T=$(( $(date +%s) - T0 ))
echo ""
echo "========== 批次3 全流程完成，总耗时 $((T/3600))h$((T%3600/60))m =========="
echo "交付： outputs/submit_excel/后台效果诊断表_自动生成.xlsx"
echo "下一步：人工审 J 列 → 跑 13 → 同步资源库后跑 14"
echo "注意： 09/10 需 submit_templates 模板 + glb 格式，当前不具备"
