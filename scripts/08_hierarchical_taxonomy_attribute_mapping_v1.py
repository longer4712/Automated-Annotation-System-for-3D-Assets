from pathlib import Path
import json
import os
import re
import time
from collections import Counter
from difflib import SequenceMatcher

BASE = Path('/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1')
BATCH_MANIFEST = BASE / 'batch_manifest_v1.jsonl'
TAG_INDEX_DIR = BASE / 'tag_index'
NODES_JSONL = Path(os.environ.get('OBJECT_TAG_NODES_JSONL', str(TAG_INDEX_DIR / 'tag_tree_nodes_v1.jsonl')))
REPORT = BASE / 'logs' / '08_hierarchical_taxonomy_attribute_mapping_report_v1.json'

# V2.2 policy:
# 1. A legal OBJECT tag is always assigned when the object index is available.
# 2. Thresholds only control auto-confirmed vs review-required, never whether output is empty.
# 3. Score raw 02C evidence directly to avoid double-counting its aggregate confidence.
VISUAL_WEIGHT = float(os.environ.get('OBJECT_VISUAL_WEIGHT', '0.30'))
CONSISTENCY_WEIGHT = float(os.environ.get('OBJECT_CONSISTENCY_WEIGHT', '0.30'))
EMBEDDING_WEIGHT = float(os.environ.get('OBJECT_EMBEDDING_WEIGHT', '0.15'))
NAME_WEIGHT = float(os.environ.get('OBJECT_NAME_WEIGHT', '0.10'))
FILENAME_WEIGHT = float(os.environ.get('OBJECT_FILENAME_WEIGHT', '0.03'))
CANDIDATE_PRIORITY_WEIGHT = float(os.environ.get('OBJECT_CANDIDATE_PRIORITY_WEIGHT', '0.10'))
SPECIFICITY_WEIGHT = float(os.environ.get('OBJECT_SPECIFICITY_WEIGHT', '0.02'))

# Contradiction penalties. These affect ranking but never suppress the final output.
ZERO_CONSISTENCY_PENALTY = float(os.environ.get('OBJECT_ZERO_CONSISTENCY_PENALTY', '0.18'))
LOW_CONSISTENCY_PENALTY = float(os.environ.get('OBJECT_LOW_CONSISTENCY_PENALTY', '0.08'))
LOW_VISUAL_PENALTY = float(os.environ.get('OBJECT_LOW_VISUAL_PENALTY', '0.08'))

# Auto-confirmation gates. Failure means fallback_assigned_* with review_required=True.
OBJECT_MATCH_THRESHOLD = float(os.environ.get('OBJECT_MATCH_THRESHOLD', '0.78'))
OBJECT_TOP1_TOP2_MARGIN = float(os.environ.get('OBJECT_TOP1_TOP2_MARGIN', '0.03'))
OBJECT_MIN_AUTO_VISUAL = float(os.environ.get('OBJECT_MIN_AUTO_VISUAL', '0.70'))
OBJECT_MIN_AUTO_CONSISTENCY = float(os.environ.get('OBJECT_MIN_AUTO_CONSISTENCY', '0.70'))
OBJECT_MIN_AUTO_EMBEDDING = float(os.environ.get('OBJECT_MIN_AUTO_EMBEDDING', '0.68'))
# 最终对象标签不再按固定层级过滤，只允许实际 OBJECT 叶子节点。
# 因此第2/3/4层只要没有 OBJECT 子节点都可输出；有子节点的宽泛目录节点禁止输出。
OBJECT_REQUIRE_LEAF = os.environ.get('OBJECT_REQUIRE_LEAF', '1') == '1'
# 保留该参数仅用于旧诊断字段兼容；叶子节点本身即视为完整节点，不再由深度决定完整性。
OBJECT_MIN_COMPLETE_DEPTH = int(os.environ.get('OBJECT_MIN_COMPLETE_DEPTH', '1'))
OBJECT_FINAL_TOPK = int(os.environ.get('OBJECT_FINAL_TOPK', '10'))

# Current project input is always a single-object image.
SINGLE_OBJECT_SUBJECT_OVERRIDE = os.environ.get('SINGLE_OBJECT_SUBJECT_OVERRIDE', '1') == '1'
REQUIRE_STAGE02C_FILE = os.environ.get('REQUIRE_STAGE02C_FILE', '1') == '1'
FORCE_ASSIGN_OBJECT_TAG = os.environ.get('FORCE_ASSIGN_OBJECT_TAG', '1') == '1'
ALLOW_08_EMERGENCY_LEXICAL_FALLBACK = (
    os.environ.get('ALLOW_08_EMERGENCY_LEXICAL_FALLBACK', '0') == '1'
)

# Resource-library coverage heuristic. This is NOT a calibrated probability.
# It compares the material/object name with the selected finest official tag.
TAXONOMY_COVERAGE_NAME_WEIGHT = float(os.environ.get('TAXONOMY_COVERAGE_NAME_WEIGHT', '0.65'))
TAXONOMY_COVERAGE_EMBEDDING_WEIGHT = float(os.environ.get('TAXONOMY_COVERAGE_EMBEDDING_WEIGHT', '0.35'))
TAXONOMY_COVERAGE_GREEN_NAME_THRESHOLD = float(os.environ.get('TAXONOMY_COVERAGE_GREEN_NAME_THRESHOLD', '0.75'))
TAXONOMY_COVERAGE_GREEN_MIN_NAME = float(os.environ.get('TAXONOMY_COVERAGE_GREEN_MIN_NAME', '0.60'))
TAXONOMY_COVERAGE_GREEN_MIN_EMBEDDING = float(os.environ.get('TAXONOMY_COVERAGE_GREEN_MIN_EMBEDDING', '0.80'))
TAXONOMY_COVERAGE_ORANGE_NAME_THRESHOLD = float(os.environ.get('TAXONOMY_COVERAGE_ORANGE_NAME_THRESHOLD', '0.35'))
TAXONOMY_COVERAGE_ORANGE_MIN_NAME = float(os.environ.get('TAXONOMY_COVERAGE_ORANGE_MIN_NAME', '0.20'))
TAXONOMY_COVERAGE_ORANGE_MIN_EMBEDDING = float(os.environ.get('TAXONOMY_COVERAGE_ORANGE_MIN_EMBEDDING', '0.78'))


def read_jsonl(path: Path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def clamp01(value):
    try:
        value = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, value))


def node_depth(node):
    try:
        return int(node.get('depth') or node.get('level') or 0)
    except Exception:
        return 0


def _child_node_id(value):
    if isinstance(value, dict):
        value = (
            value.get('node_id')
            or value.get('id')
            or value.get('raw_id')
            or value.get('_id')
        )
    if value is None:
        return ''
    return str(value).strip()


def node_children_count(node):
    if not isinstance(node, dict):
        return 0
    try:
        if node.get('_object_children_count') is not None:
            return int(node.get('_object_children_count'))
    except Exception:
        pass
    return len(as_list(node.get('children')))


def is_object_leaf(node):
    return isinstance(node, dict) and node_children_count(node) == 0


def is_allowed_final_node(node):
    if not isinstance(node, dict):
        return False
    return is_object_leaf(node) if OBJECT_REQUIRE_LEAF else True


def normalize_text(value):
    value = str(value or '').lower().strip()
    return re.sub(r'[\s_\-./]+', '', value)


def string_similarity(a, b):
    a0 = normalize_text(a)
    b0 = normalize_text(b)
    if not a0 or not b0:
        return 0.0
    score = SequenceMatcher(None, a0, b0).ratio()
    if a0 in b0 or b0 in a0:
        score = max(score, 0.88 if min(len(a0), len(b0)) >= 2 else score)
    ta = set(re.findall(r'[a-z0-9]+', str(a).lower()))
    tb = set(re.findall(r'[a-z0-9]+', str(b).lower()))
    if ta and tb:
        score = max(score, len(ta & tb) / max(1, len(ta | tb)))
    return clamp01(score)


def strict_name_similarity(a, b):
    """Coverage-only lexical similarity without the old substring boost.

    The normal retrieval similarity intentionally rewards containment, but that is
    unsuitable for coverage diagnosis: e.g. 床 vs 弹簧床垫 should not become 0.88
    merely because one string contains the other.
    """
    a0 = normalize_text(a)
    b0 = normalize_text(b)
    if not a0 or not b0:
        return 0.0
    if a0 == b0:
        return 1.0
    return clamp01(SequenceMatcher(None, a0, b0).ratio())


def assess_taxonomy_coverage(material_name, final_tag_name_cn, final_tag_name_en, selected_pair):
    """Estimate whether the resource library contains a sufficiently similar tag.

    Uses existing 02C retrieval embedding similarity plus a stricter lexical
    similarity between the exported material name and the selected finest tag.
    The result is a diagnostic hint, not a ground-truth correctness probability.
    """
    selected_pair = selected_pair if isinstance(selected_pair, dict) else {}
    material_name = str(material_name or '').strip()
    tag_cn = str(final_tag_name_cn or '').strip()
    tag_en = str(final_tag_name_en or '').strip()

    cn_score = strict_name_similarity(material_name, tag_cn)
    en_score = strict_name_similarity(
        selected_pair.get('candidate_name_en'),
        selected_pair.get('tag_name_en') or tag_en,
    )
    strict_score = max(cn_score, en_score)
    embedding_score = clamp01(selected_pair.get('embedding_similarity'))

    weight_sum = TAXONOMY_COVERAGE_NAME_WEIGHT + TAXONOMY_COVERAGE_EMBEDDING_WEIGHT
    if weight_sum <= 0:
        weight_sum = 1.0
    coverage_score = clamp01(
        (
            TAXONOMY_COVERAGE_NAME_WEIGHT * strict_score
            + TAXONOMY_COVERAGE_EMBEDDING_WEIGHT * embedding_score
        ) / weight_sum
    )

    exact_match = bool(
        normalize_text(material_name)
        and normalize_text(material_name) == normalize_text(tag_cn)
    )

    if (
        exact_match
        or strict_score >= TAXONOMY_COVERAGE_GREEN_NAME_THRESHOLD
        or (
            strict_score >= TAXONOMY_COVERAGE_GREEN_MIN_NAME
            and embedding_score >= TAXONOMY_COVERAGE_GREEN_MIN_EMBEDDING
        )
    ):
        status = '资源库有类似标签'
        color = 'green'
    elif (
        strict_score >= TAXONOMY_COVERAGE_ORANGE_NAME_THRESHOLD
        or (
            strict_score >= TAXONOMY_COVERAGE_ORANGE_MIN_NAME
            and embedding_score >= TAXONOMY_COVERAGE_ORANGE_MIN_EMBEDDING
        )
    ):
        status = '资源库可能没有类似标签'
        color = 'orange'
    else:
        status = '资源库大概率没有类似标签'
        color = 'red'

    return {
        'status': status,
        'color': color,
        'material_name': material_name,
        'selected_finest_tag_name_cn': tag_cn,
        'selected_finest_tag_name_en': tag_en,
        'strict_name_similarity': round(strict_score, 6),
        'embedding_similarity': round(embedding_score, 6),
        'coverage_score': round(coverage_score, 6),
        'exact_name_match': exact_match,
        'reason': (
            f'物料名称“{material_name or "<空>"}”与最细化标签“{tag_cn or tag_en or "<空>"}”比较；'
            f'严格名称相似度={strict_score:.3f}，向量相似度={embedding_score:.3f}，综合分={coverage_score:.3f}'
        ),
        'policy': 'selected_finest_tag_vs_material_name_v1',
        'note': '该判断只用于发现标签库覆盖风险，不等同于分类正确率。',
    }


def load_object_nodes():
    """Load OBJECT nodes and annotate actual OBJECT child relationships.

    parent_id is authoritative. The stored children list is merged only as a
    defensive fallback. A final node is eligible when it has zero OBJECT children,
    regardless of whether it is at depth 2, 3, or 4.
    """
    if not NODES_JSONL.exists():
        raise FileNotFoundError(f'missing OBJECT tag index; rerun 07 after taxonomy changes: {NODES_JSONL}')

    nodes = []
    for node in read_jsonl(NODES_JSONL):
        category = str(node.get('category_raw') or '').strip().upper()
        if node.get('domain') == 'object' or category == 'OBJECT':
            nodes.append(dict(node))

    object_ids = {
        str(node.get('node_id')).strip()
        for node in nodes
        if str(node.get('node_id') or '').strip()
    }
    children_by_parent = {node_id: set() for node_id in object_ids}

    for node in nodes:
        node_id = str(node.get('node_id') or '').strip()
        parent_id = str(node.get('parent_id') or '').strip()
        if node_id and parent_id in children_by_parent:
            children_by_parent[parent_id].add(node_id)

    for node in nodes:
        node_id = str(node.get('node_id') or '').strip()
        if node_id not in children_by_parent:
            continue
        for child in as_list(node.get('children')):
            child_id = _child_node_id(child)
            if child_id in object_ids:
                children_by_parent[node_id].add(child_id)

    for node in nodes:
        node_id = str(node.get('node_id') or '').strip()
        child_ids = sorted(children_by_parent.get(node_id, set()))
        node['_object_children'] = child_ids
        node['_object_children_count'] = len(child_ids)
        node['is_leaf'] = len(child_ids) == 0

    by_node_id = {node.get('node_id'): node for node in nodes if node.get('node_id')}
    by_raw_id = {str(node.get('raw_id')): node for node in nodes if node.get('raw_id') is not None}
    max_depth = max([node_depth(node) or 1 for node in nodes] or [1])
    final_nodes = [node for node in nodes if is_allowed_final_node(node)]
    if not final_nodes:
        raise RuntimeError(
            'No legal OBJECT leaf nodes exist in the current index. '
            'Check node_id/parent_id/children in tag_tree_nodes_v1.jsonl.'
        )
    return nodes, final_nodes, by_node_id, by_raw_id, max_depth


def compact_node(node):
    if not isinstance(node, dict):
        return None
    return {
        'node_id': node.get('node_id'),
        'raw_id': str(node.get('raw_id') or ''),
        'name': node.get('name'),
        'name_cn': node.get('name_cn') or node.get('name'),
        'name_en': node.get('name_en'),
        'depth': node.get('depth'),
        'parent_id': node.get('parent_id'),
        'path': node.get('path', []),
        'path_raw_ids': [str(x) for x in as_list(node.get('path_raw_ids')) if str(x)],
        'category_raw': node.get('category_raw'),
        'children_count': node_children_count(node),
        'is_leaf': is_object_leaf(node),
    }


def find_02c_json(row, region_id):
    return Path(row['output_dir']) / 'object_candidate_confidence' / f'{region_id}_object_candidate_confidence_02c_v1.json'


def path_nodes_for_selected(node, by_node_id):
    """Reconstruct the real company parent chain from the selected legal node."""
    if not isinstance(node, dict):
        return []
    chain = []
    current = node
    seen = set()
    while isinstance(current, dict):
        node_id = current.get('node_id')
        if not node_id or node_id in seen:
            break
        seen.add(node_id)
        chain.append(current)
        parent_id = current.get('parent_id')
        if not parent_id:
            break
        current = by_node_id.get(parent_id)
    return list(reversed(chain))


def candidate_priority_score(pair):
    """Prefer the more concrete 02A names without forcing unsupported fine-grained tags."""
    try:
        rank = int(pair.get('candidate_specificity_rank') or pair.get('candidate_index') or 4)
    except Exception:
        rank = 4
    return {1: 1.00, 2: 0.75, 3: 0.50, 4: 0.25}.get(rank, 0.20)


def score_pair(pair, max_depth):
    stage02c = clamp01(pair.get('stage02c_confidence'))
    visual = clamp01(pair.get('visual_support_confidence', stage02c))
    consistency = clamp01(pair.get('name_tag_consistency', stage02c))
    embedding = clamp01(pair.get('embedding_similarity'))
    name_score = clamp01(pair.get('name_similarity'))
    filename_score = clamp01(pair.get('filename_support'))
    specificity_support = clamp01(pair.get('specificity_support'))
    priority_score = candidate_priority_score(pair)

    try:
        depth = max(1, int(pair.get('tag_depth') or 1))
    except Exception:
        depth = 1
    depth_factor = min(1.0, depth / max(1, max_depth))
    specificity_score = specificity_support * depth_factor

    base_score = (
        VISUAL_WEIGHT * visual
        + CONSISTENCY_WEIGHT * consistency
        + EMBEDDING_WEIGHT * embedding
        + NAME_WEIGHT * name_score
        + FILENAME_WEIGHT * filename_score
        + CANDIDATE_PRIORITY_WEIGHT * priority_score
        + SPECIFICITY_WEIGHT * specificity_score
    )

    contradiction_penalty = 0.0
    penalty_reasons = []
    if consistency < 0.25:
        contradiction_penalty += ZERO_CONSISTENCY_PENALTY
        penalty_reasons.append('name_tag_consistency<0.25')
    elif consistency < 0.50:
        contradiction_penalty += LOW_CONSISTENCY_PENALTY
        penalty_reasons.append('name_tag_consistency<0.50')
    if visual < 0.25:
        contradiction_penalty += LOW_VISUAL_PENALTY
        penalty_reasons.append('visual_support<0.25')

    final = clamp01(base_score - contradiction_penalty)
    result = dict(pair)
    result.update({
        'stage02c_confidence': round(stage02c, 6),
        'visual_support_confidence': round(visual, 6),
        'name_tag_consistency': round(consistency, 6),
        'embedding_similarity': round(embedding, 6),
        'name_similarity': round(name_score, 6),
        'filename_support': round(filename_score, 6),
        'specificity_support': round(specificity_support, 6),
        'candidate_priority_score': round(priority_score, 6),
        'depth_factor': round(depth_factor, 6),
        'specificity_score': round(specificity_score, 6),
        'base_score_before_penalty': round(clamp01(base_score), 6),
        'contradiction_penalty': round(contradiction_penalty, 6),
        'penalty_reasons': penalty_reasons,
        'final_score': round(final, 6),
    })
    return result


def aggregate_by_tag(pair_scores, max_depth):
    """A tag may be recalled from multiple 02A names; keep its strongest supported pairing."""
    by_tag = {}
    for pair in pair_scores:
        if not isinstance(pair, dict):
            continue
        node_id = str(pair.get('tag_node_id') or '').strip()
        tag_id = str(pair.get('tag_id') or '').strip()
        if not node_id and not tag_id:
            continue
        scored = score_pair(pair, max_depth)
        key = node_id or tag_id
        old = by_tag.get(key)
        if old is None or scored['final_score'] > old['final_score']:
            by_tag[key] = scored
    return sorted(by_tag.values(), key=lambda x: x['final_score'], reverse=True)


def build_level_records(path_nodes, final_candidate):
    records = []
    for level, node in enumerate(path_nodes, start=1):
        records.append({
            'level': level,
            'hypothesis': {
                'predicted_name_cn': node.get('name_cn') or node.get('name'),
                'predicted_name_en': node.get('name_en') or '',
                'llm_semantic_score': final_candidate.get('stage02c_confidence'),
                'reason': '由最终tag_id反查真实父链',
            },
            'selected_existing_node': compact_node(node),
            'stage02c_confidence': final_candidate.get('stage02c_confidence'),
            'visual_support_confidence': final_candidate.get('visual_support_confidence'),
            'name_tag_consistency': final_candidate.get('name_tag_consistency'),
            'embedding_similarity': final_candidate.get('embedding_similarity'),
            'name_similarity': final_candidate.get('name_similarity'),
            'filename_support': final_candidate.get('filename_support'),
            'specificity_support': final_candidate.get('specificity_support'),
            'candidate_priority_score': final_candidate.get('candidate_priority_score'),
            'final_similarity': final_candidate.get('final_score'),
            'top_candidates': [],
        })
    return records


def object_names_from_vlm(vlm):
    result = []
    for index, item in enumerate(as_list(vlm.get('object_name_candidates')), start=1):
        if not isinstance(item, dict):
            continue
        cn = str(item.get('name_cn') or '').strip()
        en = str(item.get('name_en') or '').strip()
        if cn or en:
            result.append({
                'candidate_index': index,
                'candidate_specificity_rank': int(item.get('specificity_rank') or index),
                'candidate_name_cn': cn,
                'candidate_name_en': en,
                'candidate_evidence': str(item.get('evidence') or '').strip(),
            })
    if result:
        return result[:4]

    legacy = []
    for value in [
        vlm.get('primary_object_name'), vlm.get('primary_label'),
        *as_list(vlm.get('candidate_names_cn')),
        *as_list(vlm.get('candidate_names_en')),
        *as_list(vlm.get('candidate_object_names')),
    ]:
        text = str(value or '').strip()
        if text and text not in legacy:
            legacy.append(text)
        if len(legacy) >= 4:
            break
    for index, text in enumerate(legacy, start=1):
        result.append({
            'candidate_index': index,
            'candidate_specificity_rank': index,
            'candidate_name_cn': text if re.search(r'[\u4e00-\u9fff]', text) else '',
            'candidate_name_en': '' if re.search(r'[\u4e00-\u9fff]', text) else text,
            'candidate_evidence': 'legacy fallback',
        })
    return result


def filter_pair_scores_to_leaf_nodes(pair_scores, by_node_id, by_raw_id):
    kept = []
    dropped = []
    for pair in pair_scores:
        if not isinstance(pair, dict):
            continue
        node = (
            by_node_id.get(pair.get('tag_node_id'))
            or by_raw_id.get(str(pair.get('tag_id') or ''))
        )
        if node and is_allowed_final_node(node):
            item = dict(pair)
            item['tag_depth'] = node_depth(node)
            item['tag_is_leaf'] = True
            item['tag_children_count'] = 0
            kept.append(item)
        else:
            dropped.append({
                'tag_id': pair.get('tag_id'),
                'tag_node_id': pair.get('tag_node_id'),
                'tag_name_cn': pair.get('tag_name_cn'),
                'tag_depth': node_depth(node) if node else pair.get('tag_depth'),
                'tag_children_count': node_children_count(node) if node else None,
                'drop_reason': 'node_missing' if node is None else 'non_leaf_object_node',
            })
    return kept, dropped


def emergency_lexical_candidates(vlm, nodes, limit=4):
    """Last-resort legal-tag recall so normal single-object inputs never export an empty tag."""
    names = object_names_from_vlm(vlm)
    scored = []
    for candidate in names:
        query_names = [candidate.get('candidate_name_cn'), candidate.get('candidate_name_en')]
        for node in nodes:
            node_names = [node.get('name_cn'), node.get('name'), node.get('name_en')]
            best = 0.0
            for query in query_names:
                for target in node_names:
                    best = max(best, string_similarity(query, target))
            if best <= 0:
                continue
            scored.append({
                **candidate,
                'tag_node_id': node.get('node_id'),
                'tag_id': str(node.get('raw_id') or ''),
                'tag_name_cn': node.get('name_cn') or node.get('name'),
                'tag_name_en': node.get('name_en'),
                'tag_depth': node_depth(node),
                'embedding_similarity': 0.0,
                'name_similarity': round(best, 6),
                'visual_support_confidence': 0.0,
                'name_tag_consistency': round(best, 6),
                'specificity_support': 0.0,
                'filename_support': 0.0,
                'stage02c_confidence': 0.0,
                'reason': '08 emergency lexical fallback',
                'fallback_source': '08_lexical',
            })
    by_tag = {}
    for item in scored:
        key = item.get('tag_node_id') or item.get('tag_id')
        old = by_tag.get(key)
        if old is None or item['name_similarity'] > old['name_similarity']:
            by_tag[key] = item
    ranked = sorted(by_tag.values(), key=lambda x: x['name_similarity'], reverse=True)
    return ranked[:limit]


def generic_leaf_fallback(nodes):
    """Critical final fallback restricted to legal OBJECT leaf nodes."""
    eligible = [node for node in nodes if is_allowed_final_node(node)]
    preferred_words = ['其他', '通用', '物品', '对象', '用品', '原材料']
    chosen = None
    for word in preferred_words:
        for node in eligible:
            text = ' '.join(str(node.get(k) or '') for k in ['name', 'name_cn', 'name_en'])
            if word in text:
                chosen = node
                break
        if chosen:
            break
    if chosen is None:
        chosen = eligible[0] if eligible else None
    if not chosen:
        return []
    return [{
        'candidate_index': 4,
        'candidate_specificity_rank': 4,
        'candidate_name_cn': chosen.get('name_cn') or chosen.get('name'),
        'candidate_name_en': chosen.get('name_en'),
        'candidate_evidence': 'critical leaf fallback',
        'tag_node_id': chosen.get('node_id'),
        'tag_id': str(chosen.get('raw_id') or ''),
        'tag_name_cn': chosen.get('name_cn') or chosen.get('name'),
        'tag_name_en': chosen.get('name_en'),
        'tag_depth': node_depth(chosen),
        'embedding_similarity': 0.0,
        'name_similarity': 0.0,
        'visual_support_confidence': 0.0,
        'name_tag_consistency': 0.0,
        'specificity_support': 0.0,
        'filename_support': 0.0,
        'stage02c_confidence': 0.0,
        'reason': 'critical leaf fallback',
        'fallback_source': '08_generic_leaf',
    }]


def decide_assignment_status(top1, top2, selected_is_leaf, subject_overridden):
    margin = top1['final_score'] - top2['final_score'] if top2 else 1.0
    auto_failures = []
    if top1['final_score'] < OBJECT_MATCH_THRESHOLD:
        auto_failures.append('score_below_auto_threshold')
    if top2 is not None and margin < OBJECT_TOP1_TOP2_MARGIN:
        auto_failures.append('top1_top2_margin_too_small')
    if top1.get('visual_support_confidence', 0.0) < OBJECT_MIN_AUTO_VISUAL:
        auto_failures.append('visual_support_too_low')
    if top1.get('name_tag_consistency', 0.0) < OBJECT_MIN_AUTO_CONSISTENCY:
        auto_failures.append('name_tag_consistency_too_low')
    # Exact/near-exact names may compensate for weaker embedding values.
    if (
        top1.get('embedding_similarity', 0.0) < OBJECT_MIN_AUTO_EMBEDDING
        and top1.get('name_similarity', 0.0) < 0.85
    ):
        auto_failures.append('retrieval_support_too_low')
    if subject_overridden:
        auto_failures.append('subject_type_overridden_by_single_object_policy')

    if not selected_is_leaf:
        auto_failures.append('selected_node_is_not_leaf')

    if not auto_failures:
        return 'matched_existing_path', False, auto_failures

    if 'name_tag_consistency_too_low' in auto_failures or 'visual_support_too_low' in auto_failures:
        status = 'fallback_assigned_semantic_risk'
    elif 'top1_top2_margin_too_small' in auto_failures:
        status = 'fallback_assigned_ambiguous'
    elif 'score_below_auto_threshold' in auto_failures:
        status = 'fallback_assigned_low_confidence'
    else:
        status = 'fallback_assigned_review'
    return status, True, auto_failures


def choose_first_existing_candidate(ranked, by_node_id, by_raw_id):
    for item in ranked:
        node = by_node_id.get(item.get('tag_node_id')) or by_raw_id.get(str(item.get('tag_id') or ''))
        if node:
            return item, node
    return None, None


def decide_object(row, region, nodes, by_node_id, by_raw_id, max_depth):
    vlm = region.get('image_understanding') or region.get('vlm_parsed') or {}
    original_subject_type = str(vlm.get('subject_type') or region.get('subject_type') or 'unknown').strip().lower()
    subject_type = original_subject_type
    subject_overridden = False

    region_id = region.get('region_id')
    source_02c = find_02c_json(row, region_id)
    pair_scores = []
    dropped_nonleaf_candidates = []
    source_mode = None
    source_02c_status = None

    if source_02c.exists():
        payload = load_json(source_02c)
        source_02c_status = payload.get('status')
        pair_scores = [x for x in as_list(payload.get('pair_scores')) if isinstance(x, dict)]
        if pair_scores:
            source_mode = '02c_pair_scores'
        else:
            # Preserve output completeness even when VLM pair scoring failed/was partial.
            official = [x for x in as_list(payload.get('official_tag_candidates')) if isinstance(x, dict)]
            for item in official:
                fallback = dict(item)
                fallback.setdefault('visual_support_confidence', 0.0)
                fallback.setdefault('name_tag_consistency', fallback.get('name_similarity', 0.0))
                fallback.setdefault('specificity_support', 0.0)
                fallback.setdefault('filename_support', 0.0)
                fallback.setdefault('stage02c_confidence', 0.0)
                fallback['fallback_source'] = '02c_official_tag_candidates_without_scores'
                pair_scores.append(fallback)
            if pair_scores:
                source_mode = '02c_official_candidates_fallback'
    elif REQUIRE_STAGE02C_FILE and not FORCE_ASSIGN_OBJECT_TAG:
        source_mode = 'missing_02c_no_force_assignment'

    pair_scores, dropped_nonleaf_candidates = filter_pair_scores_to_leaf_nodes(
        pair_scores, by_node_id, by_raw_id
    )

    if original_subject_type not in {'object', 'part'}:
        if SINGLE_OBJECT_SUBJECT_OVERRIDE and (pair_scores or object_names_from_vlm(vlm)):
            subject_type = 'object'
            subject_overridden = True
        elif not FORCE_ASSIGN_OBJECT_TAG:
            return {
                'status': 'skipped_non_object_subject',
                'subject_type': original_subject_type,
                'original_subject_type': original_subject_type,
                'final_tag_id': None,
                'matched_existing_path': [],
                'matched_existing_node_ids': [],
                'levels': [],
                'review_required': True,
                'reason': 'Non-object subject and force assignment disabled.',
                'source_02c_json': str(source_02c),
            }

    if not pair_scores and ALLOW_08_EMERGENCY_LEXICAL_FALLBACK:
        pair_scores = emergency_lexical_candidates(vlm, nodes, limit=4)
        if pair_scores:
            source_mode = '08_emergency_lexical_fallback'

    if not pair_scores and ALLOW_08_EMERGENCY_LEXICAL_FALLBACK and FORCE_ASSIGN_OBJECT_TAG:
        pair_scores = generic_leaf_fallback(nodes)
        source_mode = '08_critical_generic_leaf_fallback'

    if not pair_scores:
        raise RuntimeError(
            'No usable OBJECT leaf candidates for '
            f'image_id={row.get("image_id")}, region_id={region_id}. '
            f'02C exists={source_02c.exists()}, 02C status={source_02c_status}. '
            'Rerun 02C successfully before 08. Emergency lexical fallback is disabled by default.'
        )

    ranked = aggregate_by_tag(pair_scores, max_depth)
    top1, node = choose_first_existing_candidate(ranked, by_node_id, by_raw_id)
    if top1 is None or node is None:
        # Only possible when the 07 index itself is empty/corrupt.
        return {
            'status': 'critical_no_legal_object_node',
            'subject_type': subject_type,
            'original_subject_type': original_subject_type,
            'final_tag_id': None,
            'matched_existing_path': [],
            'matched_existing_node_ids': [],
            'levels': [],
            'review_required': True,
            'reason': 'No legal OBJECT node exists in the current 07 index.',
            'source_02c_json': str(source_02c),
        }

    # Remove any top candidates whose nodes disappeared from the current index.
    valid_ranked = []
    for item in ranked:
        candidate_node = by_node_id.get(item.get('tag_node_id')) or by_raw_id.get(str(item.get('tag_id') or ''))
        if candidate_node and is_allowed_final_node(candidate_node):
            valid_ranked.append(item)
    ranked = valid_ranked
    top1 = ranked[0]
    top2 = ranked[1] if len(ranked) >= 2 else None
    node = by_node_id.get(top1.get('tag_node_id')) or by_raw_id.get(str(top1.get('tag_id') or ''))
    if not is_allowed_final_node(node):
        raise RuntimeError(
            f"08 selected a non-leaf OBJECT node: tag={node.get('name_cn') or node.get('name')}, "
            f"depth={node_depth(node)}, children_count={node_children_count(node)}"
        )
    margin = top1['final_score'] - top2['final_score'] if top2 else 1.0

    path_nodes = path_nodes_for_selected(node, by_node_id)
    depth = node_depth(node) or len(path_nodes) or 1
    status, review_required, auto_failures = decide_assignment_status(
        top1, top2, is_object_leaf(node), subject_overridden
    )

    matched_path = [x.get('name_cn') or x.get('name') or x.get('name_en') for x in path_nodes]
    matched_node_ids = [x.get('node_id') for x in path_nodes]
    levels = build_level_records(path_nodes, top1)

    final_name_cn = top1.get('candidate_name_cn') or node.get('name_cn') or node.get('name')
    final_name_en = top1.get('candidate_name_en') or node.get('name_en')
    material_name_for_coverage = (
        vlm.get('primary_object_name')
        or vlm.get('primary_label')
        or final_name_cn
        or final_name_en
    )
    taxonomy_coverage = assess_taxonomy_coverage(
        material_name_for_coverage,
        node.get('name_cn') or node.get('name'),
        node.get('name_en'),
        top1,
    )

    return {
        'status': status,
        'assignment_mode': 'auto_confirmed' if status == 'matched_existing_path' else 'forced_or_review_assignment',
        'subject_type': subject_type,
        'original_subject_type': original_subject_type,
        'single_object_subject_override': subject_overridden,
        'primary_object_name': final_name_cn or final_name_en,
        'final_object_name_cn': final_name_cn,
        'final_object_name_en': final_name_en,
        'final_tag_id': str(node.get('raw_id') or ''),
        'final_tag_node_id': node.get('node_id'),
        'final_tag_name_cn': node.get('name_cn') or node.get('name'),
        'final_tag_name_en': node.get('name_en'),
        'matched_existing_path': matched_path,
        'matched_existing_node_ids': matched_node_ids,
        'path': matched_path,
        'node_ids': matched_node_ids,
        'levels': levels,
        'selected_existing_node': compact_node(node),
        'selected_name_tag_pair': top1,
        'top_candidates': ranked[:OBJECT_FINAL_TOPK],
        'top1_top2_margin': round(margin, 6) if top2 else None,
        'taxonomy_coverage': taxonomy_coverage,
        'suggested_new_level': None,
        'suggested_new_object_name': None,
        'suggested_parent_node': None,
        'review_required': review_required,
        'auto_confirmation_failures': auto_failures,
        'reason': (
            'A legal OBJECT tag is always assigned. Thresholds only determine '
            'auto-confirmed versus review-required. Hierarchy is reconstructed from the real selected node.'
        ),
        'source_mode': source_mode,
        'source_02c_status': source_02c_status,
        'final_node_policy': 'object_leaf_only',
        'require_object_leaf': OBJECT_REQUIRE_LEAF,
        'selected_is_leaf': is_object_leaf(node),
        'dropped_nonleaf_candidates': dropped_nonleaf_candidates,
        'dropped_nonfinal_depth_candidates': dropped_nonleaf_candidates,
        'source_02c_json': str(source_02c),
        'decision_rule': {
            'formula': (
                'final_score = visual_weight*visual_support_confidence '
                '+ consistency_weight*name_tag_consistency '
                '+ embedding_weight*embedding_similarity '
                '+ name_weight*name_similarity '
                '+ filename_weight*filename_support '
                '+ candidate_priority_weight*candidate_priority_score '
                '+ specificity_weight*(specificity_support*depth_factor) '
                '- contradiction_penalty'
            ),
            'weights': {
                'visual_support_confidence': VISUAL_WEIGHT,
                'name_tag_consistency': CONSISTENCY_WEIGHT,
                'embedding_similarity': EMBEDDING_WEIGHT,
                'name_similarity': NAME_WEIGHT,
                'filename_support': FILENAME_WEIGHT,
                'candidate_priority': CANDIDATE_PRIORITY_WEIGHT,
                'supported_specificity': SPECIFICITY_WEIGHT,
            },
            'penalties': {
                'zero_consistency': ZERO_CONSISTENCY_PENALTY,
                'low_consistency': LOW_CONSISTENCY_PENALTY,
                'low_visual': LOW_VISUAL_PENALTY,
            },
            'auto_confirmation_gates': {
                'match_threshold': OBJECT_MATCH_THRESHOLD,
                'top1_top2_margin': OBJECT_TOP1_TOP2_MARGIN,
                'minimum_visual_support': OBJECT_MIN_AUTO_VISUAL,
                'minimum_name_tag_consistency': OBJECT_MIN_AUTO_CONSISTENCY,
                'minimum_embedding_or_exact_name': OBJECT_MIN_AUTO_EMBEDDING,
                'minimum_complete_depth_legacy_only': OBJECT_MIN_COMPLETE_DEPTH,
                'require_object_leaf': OBJECT_REQUIRE_LEAF,
            },
            'final_node_policy': 'object_leaf_only',
            'require_object_leaf': OBJECT_REQUIRE_LEAF,
            'output_policy': (
                'Always assign one legal OBJECT leaf tag; depth is not used as a filter; '
                'gates only control review status.'
            ),
        },
        'source_object_name_candidates': vlm.get('object_name_candidates', []),
        'note': '08 updates OBJECT only. No attribute, scene, or action tag is created or changed.',
    }


def main():
    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    nodes, final_nodes, by_node_id, by_raw_id, max_depth = load_object_nodes()
    rows = read_jsonl(BATCH_MANIFEST)

    total_weight = (
        VISUAL_WEIGHT + CONSISTENCY_WEIGHT + EMBEDDING_WEIGHT + NAME_WEIGHT
        + FILENAME_WEIGHT + CANDIDATE_PRIORITY_WEIGHT + SPECIFICITY_WEIGHT
    )

    print('========== 08 Always-Assigned Object Tag Fusion + Path Reconstruction V2.2 ==========')
    print(f'nodes_jsonl={NODES_JSONL}')
    print(f'object_nodes={len(nodes)}')
    print(f'eligible_final_nodes={len(final_nodes)}')
    leaf_depth_counts = Counter(node_depth(node) for node in final_nodes)
    print(f'require_object_leaf={OBJECT_REQUIRE_LEAF}')
    print(f'eligible_leaf_depth_counts={dict(sorted(leaf_depth_counts.items()))}')
    print(f'max_depth={max_depth}')
    print(f'force_assign_object_tag={FORCE_ASSIGN_OBJECT_TAG}')
    print(f'allow_08_emergency_lexical_fallback={ALLOW_08_EMERGENCY_LEXICAL_FALLBACK}')
    print(f'single_object_subject_override={SINGLE_OBJECT_SUBJECT_OVERRIDE}')
    print(f'weight_sum={total_weight:.4f}')
    print(f'object_match_threshold={OBJECT_MATCH_THRESHOLD}')
    print(f'top1_top2_margin={OBJECT_TOP1_TOP2_MARGIN}')
    print(
        'taxonomy_coverage_policy='
        f'name_weight:{TAXONOMY_COVERAGE_NAME_WEIGHT},'
        f'embedding_weight:{TAXONOMY_COVERAGE_EMBEDDING_WEIGHT},'
        f'green_name:{TAXONOMY_COVERAGE_GREEN_NAME_THRESHOLD},'
        f'orange_name:{TAXONOMY_COVERAGE_ORANGE_NAME_THRESHOLD}'
    )
    print()

    counts = Counter()
    image_outputs = []

    for row in rows:
        image_id = row['image_id']
        out_dir = Path(row['output_dir'])
        final_path = out_dir / 'final_region_asset_summary_v1.json'
        mapping_dir = out_dir / 'taxonomy_attribute_mapping'
        mapping_dir.mkdir(parents=True, exist_ok=True)
        final_summary = load_json(final_path)
        region_mappings = []

        for region in as_list(final_summary.get('flat_regions')):
            region_id = region.get('region_id')
            try:
                decision = decide_object(row, region, final_nodes, by_node_id, by_raw_id, max_depth)
            except Exception as e:
                # 02C 失败/无可用候选时跳过该 region，不中断整批
                print(f"[skip] {image_id} {region_id}: {str(e)[:100]}")
                decision = {
                    'subject_type': 'object',
                    'status': 'skipped_02c_failed',
                    'error': str(e)[:160],
                    'review_required': True,
                    'tag_id': None,
                    'tag': None,
                    'path': [],
                    'auto_confirmation_failures': ['02c_failed_or_no_candidates'],
                    'source_02c_json': None,
                }
            review_reasons = []
            if decision.get('review_required'):
                review_reasons.append(f"object_taxonomy:{decision.get('status')}")
                review_reasons.extend(decision.get('auto_confirmation_failures') or [])
            review_status = 'needs_review' if review_reasons else 'approved'

            mapping = {
                'image_id': image_id,
                'region_id': region_id,
                'subject_type': decision.get('subject_type'),
                'source_final_summary': str(final_path),
                'source_vlm_json': region.get('vlm_json'),
                'source_review_json': region.get('review_json'),
                'source_02c_json': decision.get('source_02c_json'),
                'query_texts': {'object': '02A four names -> 02C legal tag scoring -> 08 always-assigned weighted fusion'},
                'object_taxonomy_decision': decision,
                'object_taxonomy': decision,
                'scene_taxonomy': {'status': 'not_used'},
                'attribute_taxonomy': [],
                'action_affordance_taxonomy': [],
                'taxonomy_review': {
                    'review_status': review_status,
                    'review_reasons': review_reasons,
                    'allow_update_domains': ['object'],
                    'disallow_update_domains': ['scene', 'attribute', 'action'],
                    'do_not_write_new_tags_to_formal_db': True,
                },
                'thresholds': {
                    'object_match_threshold': OBJECT_MATCH_THRESHOLD,
                    'object_top1_top2_margin': OBJECT_TOP1_TOP2_MARGIN,
                    'object_min_auto_visual': OBJECT_MIN_AUTO_VISUAL,
                    'object_min_auto_consistency': OBJECT_MIN_AUTO_CONSISTENCY,
                    'object_min_auto_embedding': OBJECT_MIN_AUTO_EMBEDDING,
                    'object_min_complete_depth': OBJECT_MIN_COMPLETE_DEPTH,
                    'require_object_leaf': OBJECT_REQUIRE_LEAF,
                },
                'note': 'OBJECT tag/path are never empty under a valid 07 index. Review flags preserve uncertainty.',
            }

            out_path = mapping_dir / f'{region_id}_taxonomy_attribute_mapping_v1.json'
            out_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding='utf-8')
            mapping['mapping_json'] = str(out_path)
            region_mappings.append(mapping)

            status = decision.get('status')
            coverage_status = (decision.get('taxonomy_coverage') or {}).get('status')
            counts[status] += 1
            if coverage_status:
                counts[f'coverage:{coverage_status}'] += 1
            counts[f'review:{review_status}'] += 1
            if decision.get('final_tag_id'):
                counts['nonempty_object_tag'] += 1
            else:
                counts['empty_object_tag'] += 1
            print(
                f"{image_id} {region_id} status={status} "
                f"tag_id={decision.get('final_tag_id')} tag={decision.get('final_tag_name_cn')} "
                f"path={decision.get('path')} review={review_status} "
                f"coverage={coverage_status}"
            )

        summary = {
            'image_id': image_id,
            'source_final_summary': str(final_path),
            'num_regions': len(region_mappings),
            'region_mappings': [
                {
                    'region_id': item['region_id'],
                    'subject_type': item['subject_type'],
                    'object_status': item['object_taxonomy_decision'].get('status'),
                    'assignment_mode': item['object_taxonomy_decision'].get('assignment_mode'),
                    'object_path': item['object_taxonomy_decision'].get('path'),
                    'final_object_name_cn': item['object_taxonomy_decision'].get('final_object_name_cn'),
                    'final_tag_id': item['object_taxonomy_decision'].get('final_tag_id'),
                    'final_tag_name_cn': item['object_taxonomy_decision'].get('final_tag_name_cn'),
                    'review_required': item['object_taxonomy_decision'].get('review_required'),
                    'taxonomy_coverage': item['object_taxonomy_decision'].get('taxonomy_coverage'),
                    'taxonomy_review_status': item['taxonomy_review'].get('review_status'),
                    'mapping_json': item['mapping_json'],
                }
                for item in region_mappings
            ],
            'allow_update_domains': ['object'],
            'do_not_write_new_tags_to_formal_db': True,
        }
        summary_path = mapping_dir / 'taxonomy_attribute_mapping_v1.json'
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        image_outputs.append(summary)

    report = {
        'stage': '08_always_assigned_object_tag_fusion_v2_2',
        'batch_manifest': str(BATCH_MANIFEST),
        'nodes_jsonl': str(NODES_JSONL),
        'object_nodes': len(nodes),
        'eligible_final_nodes': len(final_nodes),
        'eligible_leaf_nodes': len(final_nodes),
        'eligible_leaf_depth_counts': dict(sorted(leaf_depth_counts.items())),
        'final_node_policy': 'object_leaf_only',
        'require_object_leaf': OBJECT_REQUIRE_LEAF,
        'force_assign_object_tag': FORCE_ASSIGN_OBJECT_TAG,
        'allow_08_emergency_lexical_fallback': ALLOW_08_EMERGENCY_LEXICAL_FALLBACK,
        'single_object_subject_override': SINGLE_OBJECT_SUBJECT_OVERRIDE,
        'weights': {
            'visual_support_confidence': VISUAL_WEIGHT,
            'name_tag_consistency': CONSISTENCY_WEIGHT,
            'embedding_similarity': EMBEDDING_WEIGHT,
            'name_similarity': NAME_WEIGHT,
            'filename_support': FILENAME_WEIGHT,
            'candidate_priority': CANDIDATE_PRIORITY_WEIGHT,
            'supported_specificity': SPECIFICITY_WEIGHT,
            'weight_sum': round(total_weight, 6),
        },
        'penalties': {
            'zero_consistency': ZERO_CONSISTENCY_PENALTY,
            'low_consistency': LOW_CONSISTENCY_PENALTY,
            'low_visual': LOW_VISUAL_PENALTY,
        },
        'thresholds': {
            'object_match_threshold': OBJECT_MATCH_THRESHOLD,
            'object_top1_top2_margin': OBJECT_TOP1_TOP2_MARGIN,
            'object_min_auto_visual': OBJECT_MIN_AUTO_VISUAL,
            'object_min_auto_consistency': OBJECT_MIN_AUTO_CONSISTENCY,
            'object_min_auto_embedding': OBJECT_MIN_AUTO_EMBEDDING,
            'object_min_complete_depth': OBJECT_MIN_COMPLETE_DEPTH,
            'require_object_leaf': OBJECT_REQUIRE_LEAF,
        },
        'counts': dict(counts),
        'image_outputs': image_outputs,
        'elapsed_seconds': round(time.time() - started, 2),
        'do_not_write_new_tags_to_formal_db': True,
        'output_policy': (
            'Always assign one legal OBJECT leaf tag and reconstruct its real hierarchy; depth is not used as a filter; '
            'uncertainty is retained through status/review fields.'
        ),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('done')
    print(json.dumps({'counts': dict(counts), 'report': str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
