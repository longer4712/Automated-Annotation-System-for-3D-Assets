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
BATCH_MANIFEST = BASE / "batch_manifest_v1.jsonl"
DEFAULT_DIAG_OUT = BASE / "outputs" / "submit_excel" / "后台效果诊断表_自动生成.xlsx"
REPORT = BASE / "logs" / "12_export_missing_object_taxonomy_excel_report_v1.json"

NODES_JSONL = Path(os.environ.get("OBJECT_TAG_NODES_JSONL", str(BASE / "tag_index" / "tag_tree_nodes_v1.jsonl")))

EXPORT_STATUSES = {"approved", "approved_with_normalization", "manual_review"}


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

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]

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


# ==================== 诊断表构建 ====================
DIAG_HEADERS = [
    "image_id", "region_id", "trigger_status",
    "02d_status", "source_material_name", "source_primary_name",
    "source_visual_desc", "duplicate_found", "duplicate_existing_tag",
    "proposed_path", "reused_existing_nodes", "new_nodes_count",
    "recursion_rounds", "top1_final_score", "02d_error",
    "11_review_status", "11_approved_count", "11_rejected_count",
    "11_manual_review_count", "11_conflicts_detected", "11_conflict_detail",
    "12_exported", "12_exported_nodes_count", "12_export_sheet_dist", "12_export_error",
]

def _yes_no(val): return "是" if val else "否"
def _truncate(text, n=50):
    s = str(text or "").strip()
    return s if len(s) <= n else s[:n] + "..."

def build_diagnostic_rows(rows):
    diag_rows = []
    for row in rows:
        image_id = row["image_id"]
        output_dir = Path(row["output_dir"])
        proposal_dir = output_dir / "missing_taxonomy_proposal"
        review_dir = output_dir / "missing_taxonomy_review"

        pd_files = sorted(proposal_dir.glob("*_missing_taxonomy_proposal_02d_v1.json")) if proposal_dir.exists() else []
        rv_files = sorted(review_dir.glob("*_missing_taxonomy_review_11_v1.json")) if review_dir.exists() else []

        all_region_ids = set()
        for p in pd_files: all_region_ids.add(p.stem.replace("_missing_taxonomy_proposal_02d_v1", ""))
        for p in rv_files: all_region_ids.add(p.stem.replace("_missing_taxonomy_review_11_v1", ""))

        for region_id in sorted(all_region_ids) if all_region_ids else ["region_0"]:
            pd_path = proposal_dir / f"{region_id}_missing_taxonomy_proposal_02d_v1.json"
            rv_path = review_dir / f"{region_id}_missing_taxonomy_review_11_v1.json"
            pd_obj = load_json(pd_path) if pd_path.exists() else {}
            rv_obj = load_json(rv_path) if rv_path.exists() else {}

            trigger = pd_obj.get("trigger_status") or ""
            status_02d = pd_obj.get("status") or ""
            src_obj = pd_obj.get("source_object") or {}
            dup_check = pd_obj.get("existing_duplicate_check") or {}
            dup_found = dup_check.get("found", False)
            dup_tag = dup_check.get("best_existing_tag_name_cn", "")
            path_entries = as_list(pd_obj.get("proposed_path"))
            prop_path_text = " → ".join(e.get("name_cn", "") for e in path_entries)

            # 构建富文本路径的同时，为每个新建节点注入详细信息（来自 new_nodes 列表）
            new_nodes_list = as_list(pd_obj.get("new_nodes"))
            # 建立一个从 name_cn 到新节点详情的映射（取第一个匹配）
            new_node_map = {}
            for nn in new_nodes_list:
                name = nn.get("name_cn", "").strip()
                if name and name not in new_node_map:
                    new_node_map[name] = nn

            prop_path_rich = []
            for e in path_entries:
                name_cn = e.get("name_cn", "")
                is_new = e.get("action") == "create_new"
                node_info = {
                    "name_cn": name_cn,
                    "is_new": is_new,
                    "temporary_id": "",
                    "level": "",
                    "name_en": "",
                    "parent_ref": ""
                }
                if is_new and name_cn in new_node_map:
                    nn = new_node_map[name_cn]
                    node_info.update({
                        "temporary_id": str(nn.get("temporary_id") or ""),
                        "level": nn.get("level", ""),
                        "name_en": str(nn.get("name_en") or ""),
                        "parent_ref": str(nn.get("parent_ref") or "")
                    })
                prop_path_rich.append(node_info)

            reuse_count = sum(1 for e in path_entries if e.get("action") == "reuse_existing")
            new_count = len(new_nodes_list)
            rounds = pd_obj.get("parent_search_rounds") or []
            recursion_count = len(rounds)
            top1_score = ""
            if rounds and rounds[0].get("candidates"):
                top1_score = rounds[0]["candidates"][0].get("final_score", "")
            error_02d = pd_obj.get("error", pd_obj.get("generation_error", ""))

            status_11 = rv_obj.get("review_status") or ""
            approved_n = len(as_list(rv_obj.get("approved_new_nodes")))
            rejected_n = len(as_list(rv_obj.get("rejected_new_nodes")))
            manual_n = len(as_list(rv_obj.get("manual_review_new_nodes")))
            det_issues = as_list(rv_obj.get("deterministic_issues"))
            conflicts_11 = _yes_no(len(det_issues) > 0)
            conflict_detail = "；".join(det_issues[:5])

            exported = _yes_no(status_11 in {"approved", "approved_with_normalization"} and new_count > 0)
            exported_count = approved_n
            sheet_dist = ""
            if exported == "是" and approved_n > 0:
                dist_parts = []
                for nn in as_list(rv_obj.get("approved_new_nodes")):
                    lv = nn.get("level", "?")
                    dist_parts.append(f"L{lv}")
                dist = Counter(dist_parts)
                sheet_dist = ", ".join(f"L{k}:{v}" for k, v in sorted(dist.items()))
            export_error = ""

            diag_rows.append({
                "values": [
                    image_id, region_id, trigger,
                    status_02d, src_obj.get("material_name", ""), src_obj.get("primary_object_name", ""),
                    _truncate(src_obj.get("visual_description", ""), 50),
                    _yes_no(dup_found), dup_tag if dup_found else "",
                    prop_path_text, reuse_count, new_count,
                    recursion_count, top1_score, _truncate(error_02d, 200),
                    status_11, approved_n, rejected_n, manual_n, conflicts_11, _truncate(conflict_detail, 300),
                    exported, exported_count, sheet_dist, export_error,
                ],
                "_rich_prop_path": prop_path_rich,
            })
    return diag_rows


def create_diagnostic_excel(diag_rows, out_path):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.cell.rich_text import TextBlock, CellRichText
        from openpyxl.cell.text import InlineFont
        from openpyxl.comments import Comment
    except ImportError:
        raise RuntimeError("12 requires openpyxl. Install with: pip install openpyxl")

    wb = Workbook()
    ws = wb.active
    ws.title = "后台效果诊断"

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True, name="微软雅黑", size=10)
    body_font = Font(name="微软雅黑", size=10)
    green_ifont = InlineFont(rFont="微软雅黑", sz=10, color="008000", b=True)
    arrow_ifont = InlineFont(rFont="微软雅黑", sz=10, color="888888")
    body_ifont = InlineFont(rFont="微软雅黑", sz=10)
    thin_border = Border(
        left=Side(style="thin", color="D9E2F3"),
        right=Side(style="thin", color="D9E2F3"),
        top=Side(style="thin", color="D9E2F3"),
        bottom=Side(style="thin", color="D9E2F3"),
    )
    PROPOSED_PATH_COL = 10

    # 写表头
    for col_idx, header in enumerate(DIAG_HEADERS, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border

    # 写数据行
    for row_idx, row_obj in enumerate(diag_rows, start=2):
        row_data = row_obj.get("values", row_obj) if isinstance(row_obj, dict) else row_obj
        rich_path = row_obj.get("_rich_prop_path", []) if isinstance(row_obj, dict) else []

        for col_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.border = thin_border
            cell.font = body_font

        # 写入 proposed_path 富文本
        if rich_path:
            blocks = []
            for node_info in rich_path:
                name = node_info["name_cn"]
                is_new = node_info["is_new"]
                if blocks:
                    blocks.append(TextBlock(arrow_ifont, " → "))
                blocks.append(TextBlock(green_ifont if is_new else body_ifont, name))
            path_cell = ws.cell(row=row_idx, column=PROPOSED_PATH_COL)
            path_cell.value = CellRichText(*blocks)
            path_cell.alignment = Alignment(vertical="top", wrap_text=True)
            path_cell.border = thin_border

            # 在单元格注释中存储完整的节点信息（JSON），供13模块使用
            comment_text = json.dumps(rich_path, ensure_ascii=False)
            path_cell.comment = Comment(comment_text, "system")

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    col_widths = {
        1: 34, 2: 12, 3: 22,
        4: 28, 5: 18, 6: 18,
        7: 30, 8: 10, 9: 18,
        10: 52, 11: 14, 12: 14,
        13: 14, 14: 10, 15: 36,
        16: 28, 17: 14, 18: 14,
        19: 14, 20: 10, 21: 36,
        22: 10, 23: 14, 24: 24, 25: 36,
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = width
    ws.row_dimensions[1].height = 36

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return wb


# ==================== 主流程 ====================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Export diagnostic Excel for missing taxonomy (stage 12).")
    parser.add_argument("--diag-xlsx", default=str(DEFAULT_DIAG_OUT), help="Diagnostic Excel output path")
    args = parser.parse_args()

    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)
    diag_out = Path(args.diag_xlsx)

    print("========== 12 Export Missing Object Taxonomy Diagnostic Excel V1 ==========")
    print(f"batch_manifest={BATCH_MANIFEST}")
    print(f"diagnostic_xlsx={diag_out}")

    by_node_id, by_raw_id = load_existing_nodes()
    print(f"Loaded {len(by_node_id)} existing nodes from {NODES_JSONL}")

    diag_rows = build_diagnostic_rows(rows)
    create_diagnostic_excel(diag_rows, diag_out)
    print(f"Diagnostic Excel saved to {diag_out} ({len(diag_rows)} rows)")

    report = {
        "stage": "12_export_missing_object_taxonomy_diagnostic_v1",
        "batch_manifest": str(BATCH_MANIFEST),
        "diagnostic_xlsx": str(diag_out),
        "diagnostic_rows": len(diag_rows),
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "Diagnostic table generated. Use stage 13 to produce tag suggestion Excel after manual review."
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nDone")
    print(json.dumps({
        "diagnostic_rows": len(diag_rows),
        "diag_xlsx": str(diag_out),
        "report": str(REPORT)
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()