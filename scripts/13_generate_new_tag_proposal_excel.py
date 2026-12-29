from pathlib import Path
import json
import os
import time
import threading
from collections import Counter, defaultdict

BASE = Path(os.environ.get(
    "PIPELINE_BASE",
    "/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1",
))
DEFAULT_DIAG_XLSX = BASE / "outputs" / "submit_excel" / "后台效果诊断表_自动生成.xlsx"
DEFAULT_OUT_XLSX = BASE / "outputs" / "submit_excel" / "对象标签新增建议_自动生成.xlsx"
REPORT = BASE / "logs" / "13_generate_suggestion_from_diag_report_v1.json"

NODES_JSONL = Path(os.environ.get("OBJECT_TAG_NODES_JSONL", str(BASE / "tag_index" / "tag_tree_nodes_v1.jsonl")))


# ==================== Snowflake ====================
class Snowflake:
    def __init__(self, data_center_id=0, worker_id=0, twepoch=1288834974657):
        self.twepoch = twepoch
        self.data_center_id = data_center_id
        self.worker_id = worker_id
        self.sequence = 0
        self.last_timestamp = -1
        self.lock = threading.Lock()

    def _gen_time(self):
        return int(time.time() * 1000)

    def _til_next_millis(self, last_timestamp):
        timestamp = self._gen_time()
        while timestamp <= last_timestamp:
            timestamp = self._gen_time()
        return timestamp

    def next_id(self):
        with self.lock:
            timestamp = self._gen_time()
            if timestamp < self.last_timestamp:
                timestamp = self._til_next_millis(self.last_timestamp)
            if timestamp == self.last_timestamp:
                self.sequence = (self.sequence + 1) & 4095
                if self.sequence == 0:
                    timestamp = self._til_next_millis(self.last_timestamp)
            else:
                self.sequence = 0
            self.last_timestamp = timestamp
            return ((timestamp - self.twepoch) << 22) | (self.data_center_id << 17) | (self.worker_id << 12) | self.sequence


# ==================== 工具函数 ====================
def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_existing_nodes():
    if not NODES_JSONL.exists():
        raise FileNotFoundError(f"未找到标签节点文件: {NODES_JSONL}")
    nodes = read_jsonl(NODES_JSONL)
    by_node_id = {}
    by_raw_id = {}
    for node in nodes:
        nid = node.get("node_id")
        rid = str(node.get("raw_id") or "")
        if nid:
            by_node_id[nid] = node
        if rid:
            by_raw_id[rid] = node
    return by_node_id, by_raw_id


# ==================== 从诊断表提取新节点 ====================
def extract_new_nodes_from_diag(diag_path: Path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise RuntimeError("13 requires openpyxl. Install with: pip install openpyxl")

    wb = load_workbook(diag_path, data_only=True)
    if "后台效果诊断" not in wb.sheetnames:
        raise ValueError(f"诊断表 {diag_path} 中未找到 '后台效果诊断' sheet")
    ws = wb["后台效果诊断"]

    # 表头确定列索引
    headers = {}
    for col in range(1, ws.max_column + 1):
        val = ws.cell(row=1, column=col).value
        if val:
            headers[val.strip()] = col

    required = ["image_id", "region_id", "proposed_path"]
    for r in required:
        if r not in headers:
            raise ValueError(f"诊断表缺少必要的列: {r}")

    image_id_col = headers["image_id"]
    region_id_col = headers["region_id"]
    pp_col = headers["proposed_path"]

    new_nodes_raw = []

    for row_idx in range(2, ws.max_row + 1):
        image_id = ws.cell(row=row_idx, column=image_id_col).value
        region_id = ws.cell(row=row_idx, column=region_id_col).value
        pp_cell = ws.cell(row=row_idx, column=pp_col)

        # 获取纯文本路径（用于提取可能被人工修改过的中文名）
        cell_val = pp_cell.value
        if cell_val is None:
            continue
        if hasattr(cell_val, '__iter__') and not isinstance(cell_val, str):
            # 若为 CellRichText，取纯文本
            text_path = str(cell_val)
        else:
            text_path = str(cell_val)
        path_names = [name.strip() for name in text_path.split("→")]

        # 获取注释中的原始节点信息
        comment = pp_cell.comment
        if comment is None:
            # 无注释的行跳过（可能是没有新节点的行）
            continue
        try:
            original_nodes = json.loads(comment.text)
        except json.JSONDecodeError:
            print(f"警告：第 {row_idx} 行注释解析失败，跳过")
            continue

        if not isinstance(original_nodes, list):
            continue

        # 按顺序对齐：用路径中的名称更新原始节点中的 name_cn
        # 若数量不一致，保持原始节点名称不变，并给出警告
        if len(path_names) == len(original_nodes):
            for i, node_info in enumerate(original_nodes):
                node_info["name_cn"] = path_names[i]
        else:
            print(f"警告：第 {row_idx} 行路径节点数({len(path_names)})与注释节点数({len(original_nodes)})不一致，使用注释原始名称")

        # 收集 is_new = True 的节点
        for node_info in original_nodes:
            if node_info.get("is_new"):
                new_nodes_raw.append({
                    "level": node_info.get("level", ""),
                    "parent_ref": node_info.get("parent_ref", ""),
                    "temporary_id": node_info.get("temporary_id", ""),
                    "name_cn": node_info.get("name_cn", ""),
                    "name_en": node_info.get("name_en", ""),
                    "image_id": image_id,
                    "region_id": region_id,
                    "source": "diagnostic_comment",
                    "review_status": "approved",  # 诊断表导出的新节点默认可通过
                })

    return new_nodes_raw


def generate_unique_nodes(new_nodes_list, existing_by_node_id, existing_by_raw_id):
    snowflake = Snowflake()

    # 按 (level, parent_ref, name_cn, name_en) 分组去重
    group = defaultdict(list)
    for node in new_nodes_list:
        key = (node["level"], node["parent_ref"], node["name_cn"], node["name_en"])
        group[key].append(node)

    temp_to_snow = defaultdict(dict)  # image_id -> {temp_id: snowflake_id}
    unique_nodes = []

    for (level, parent_ref, name_cn, name_en), items in group.items():
        unique_id = str(snowflake.next_id())

        all_temp_ids = set()
        for it in items:
            tid = it.get("temporary_id")
            img = it.get("image_id", "")
            if tid and tid.startswith("new_temp_"):
                all_temp_ids.add(tid)
                temp_to_snow[img][tid] = unique_id  # 按图片隔离，避免跨图片碰撞

        sources = list(set(it["image_id"] for it in items))
        statuses = {it["review_status"] for it in items}
        final_status = "已通过" if "approved" in statuses else "待人工审核"

        unique_nodes.append({
            "level": level,
            "parent_ref": parent_ref,
            "temporary_ids": list(all_temp_ids),
            "id": unique_id,
            "name_cn": name_cn,
            "name_en": name_en,
            "review_status": final_status,
            "sources": sources,
            "count": len(sources),
        })

    # 解析 parent_id
    for node in unique_nodes:
        parent_ref = node["parent_ref"]
        parent_id = ""

        if parent_ref:
            if parent_ref.startswith("new_temp_"):
                # 按该节点的来源图片查找，避免跨图片 temp ID 碰撞
                for src in node.get("sources", []):
                    pid = temp_to_snow.get(src, {}).get(parent_ref, "")
                    if pid:
                        parent_id = pid
                        break
            else:
                pnode = existing_by_raw_id.get(parent_ref) or existing_by_node_id.get(parent_ref)
                if pnode:
                    parent_id = pnode.get("raw_id") or pnode.get("node_id", "")
                else:
                    parent_id = parent_ref  # 兜底
        node["parent_id"] = parent_id
        del node["parent_ref"]

    unique_nodes.sort(key=lambda x: (x["level"], x["parent_id"], x["name_cn"]))
    return unique_nodes


def create_suggestion_excel(nodes, out_path):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    except ImportError:
        raise RuntimeError("13 requires openpyxl. Install with: pip install openpyxl")

    wb = Workbook()
    ws = wb.active
    ws.title = "新增标签建议"

    headers = ["parentID", "ID", "中文名", "英文名", "审核状态"]
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True, name="宋体", size=11)
    body_font_cn = Font(name="宋体", size=11)
    body_font_en = Font(name="Times New Roman", size=11)
    thin_border = Border(
        left=Side(style="thin", color="D9E2F3"),
        right=Side(style="thin", color="D9E2F3"),
        top=Side(style="thin", color="D9E2F3"),
        bottom=Side(style="thin", color="D9E2F3"),
    )

    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border

    for row_idx, node in enumerate(nodes, start=2):
        values = [
            node["parent_id"],
            node["id"],
            node["name_cn"],
            node["name_en"],
            node["review_status"],
        ]
        for col_idx, val in enumerate(values, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.alignment = Alignment(horizontal="left", vertical="center")
            cell.border = thin_border
            if col_idx in (1, 2):
                cell.font = body_font_cn
            elif col_idx == 3:
                cell.font = body_font_cn
            elif col_idx == 4:
                cell.font = body_font_en
            else:
                cell.font = body_font_cn
                if val == "待人工审核":
                    cell.font = Font(name="宋体", size=11, color="FF0000")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = True

    col_widths = {"A": 28, "B": 24, "C": 22, "D": 28, "E": 14}
    for col_letter, width in col_widths.items():
        ws.column_dimensions[col_letter].width = width
    ws.row_dimensions[1].height = 28

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


# ==================== 主流程 ====================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate tag suggestion Excel from reviewed diagnostic table (stage 13).")
    parser.add_argument("--diag-xlsx", default=str(DEFAULT_DIAG_XLSX), help="Path to reviewed diagnostic Excel")
    parser.add_argument("--out-xlsx", default=str(DEFAULT_OUT_XLSX), help="Output suggestion Excel path")
    args = parser.parse_args()

    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    diag_path = Path(args.diag_xlsx)
    out_xlsx = Path(args.out_xlsx)

    print("========== 13 Generate Object Tag Suggestion Excel from Diagnostic Table ==========")
    print(f"diag_xlsx={diag_path}")
    print(f"out_xlsx={out_xlsx}")

    if not diag_path.exists():
        raise FileNotFoundError(f"诊断表不存在: {diag_path}")

    # 加载现有标签库（用于 parentID 解析）
    by_node_id, by_raw_id = load_existing_nodes()
    print(f"Loaded {len(by_node_id)} existing nodes from {NODES_JSONL}")

    # 从诊断表提取新节点
    raw_nodes = extract_new_nodes_from_diag(diag_path)
    print(f"Extracted {len(raw_nodes)} new node entries from diagnostic table")

    # 去重、分配 ID、解析父子关系
    unique_nodes = generate_unique_nodes(raw_nodes, by_node_id, by_raw_id)
    print(f"Unique new nodes after dedup: {len(unique_nodes)}")

    # 生成建议 Excel
    create_suggestion_excel(unique_nodes, out_xlsx)
    print(f"Tag suggestion Excel saved to {out_xlsx}")

    level_counts = Counter(node["level"] for node in unique_nodes)
    report = {
        "stage": "13_generate_suggestion_from_diag_v1",
        "diag_xlsx": str(diag_path),
        "out_xlsx": str(out_xlsx),
        "total_unique_new_nodes": len(unique_nodes),
        "by_level": {str(k): v for k, v in sorted(level_counts.items())},
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "ParentID resolved via temporary_id mapping from diagnostic comments. Suggestion sheet generated."
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nDone")
    print(json.dumps({
        "unique_new_nodes": len(unique_nodes),
        "by_level": {str(k): v for k, v in sorted(level_counts.items())},
        "out_xlsx": str(out_xlsx),
        "report": str(REPORT)
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()