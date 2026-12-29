from pathlib import Path
import gc
import json
import os
import re
import sys
import time
import traceback
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

BASE = Path('/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1')
BATCH_MANIFEST = BASE / 'batch_manifest_v1.jsonl'
TAG_INDEX_DIR = BASE / 'tag_index'
NODES_JSONL = Path(os.environ.get('OBJECT_TAG_NODES_JSONL', str(TAG_INDEX_DIR / 'tag_tree_nodes_v1.jsonl')))
EMBEDDINGS_NPY = Path(os.environ.get('OBJECT_TAG_EMBEDDINGS_NPY', str(TAG_INDEX_DIR / 'tag_tree_embeddings_v1.npy')))

EMB_CODE = Path(os.environ.get('QWEN3VL_EMB_CODE', '/home/frontop/Qwen3-VL-Embedding'))
EMB_MODEL = Path(os.environ.get('QWEN3VL_EMB_MODEL', '/home/frontop/models/Qwen3-VL-Embedding-8B'))
VLM_MODEL = Path(os.environ.get('QWEN3_VL_MODEL_DIR', '/home/frontop/models/Qwen3-VL-8B-Instruct'))

REPORT = BASE / 'logs' / '02c_object_candidate_confidence_report_v1.json'

MAX_VLM_REGIONS = int(os.environ.get('MAX_VLM_REGIONS', '1'))
OBJECT_RECALL_TOPK_PER_NAME = int(os.environ.get('OBJECT_RECALL_TOPK_PER_NAME', '5'))
OBJECT_MAX_OFFICIAL_TAG_CANDIDATES = int(os.environ.get('OBJECT_MAX_OFFICIAL_TAG_CANDIDATES', '4'))
# 只允许 OBJECT 叶子节点参与召回。叶子节点按实际 OBJECT 父子关系判定，
# 与 depth/level 无关：第2、3、4层只要没有 OBJECT 子节点都可以进入候选。
OBJECT_REQUIRE_LEAF = os.environ.get('OBJECT_REQUIRE_LEAF', '1') == '1'
MAX_NEW_TOKENS = int(os.environ.get('STAGE02C_MAX_NEW_TOKENS', '768'))

EMBED_INSTRUCTION = 'Represent a concrete object name for retrieval against a company OBJECT taxonomy node.'

SYSTEM_TEXT = (
    'You are an object-candidate confidence evaluator for robotics and external 3D asset metadata. '
    'The previous stage proposed four natural-language object names. Retrieval supplied at most four unique legal company OBJECT tag candidates. '
    'Each official tag is linked to the strongest supporting natural-language name. Score only the supplied records. '
    'Do not add, remove, replace, reorder, or rename any record. '
    'Do not infer or output taxonomy paths or parent levels. Return compact valid JSON only.'
)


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


def normalize_vec(value):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(value)
    if norm > 0:
        value = value / norm
    return value.astype(np.float32)


def extract_json(text: str):
    if text is None:
        raise ValueError('empty output')
    value = text.strip()
    value = re.sub(r'^```(?:json)?\s*', '', value, flags=re.IGNORECASE)
    value = re.sub(r'\s*```$', '', value)
    try:
        return json.loads(value)
    except Exception:
        pass
    start = value.find('{')
    end = value.rfind('}')
    if start >= 0 and end > start:
        return json.loads(value[start:end + 1])
    raise ValueError('no JSON object found')


def normalize_text(value):
    value = str(value or '').lower().strip()
    value = re.sub(r'[\s_\-./]+', '', value)
    return value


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


def filename_hint(image_path):
    name = Path(str(image_path or '')).name
    lower = name.lower()
    for suffix in ['.png', '.jpg', '.jpeg', '.webp', '.bmp']:
        if lower.endswith(suffix):
            name = name[:-len(suffix)]
            lower = name.lower()
            break
    for suffix in ['.usd', '.usda', '.usdc', '.urdf', '.glb', '.gltf', '.obj', '.ply']:
        if lower.endswith(suffix):
            name = name[:-len(suffix)]
            break
    value = re.sub(r'[_\-.]+', ' ', name)
    value = re.sub(r'\b(?:sm|sk|mesh|asset)\b', ' ', value, flags=re.IGNORECASE)
    value = re.sub(r'\b[a-z]\d{1,3}\b', ' ', value, flags=re.IGNORECASE)
    value = re.sub(r'\b\d+\b', ' ', value)
    return re.sub(r'\s+', ' ', value).strip()


def find_02a_json(row, region_id):
    vlm_dir = Path(row['vlm_output_dir'])
    candidates = [
        vlm_dir / f'{region_id}_vlm_semantic_02a_v1.json',
        vlm_dir / f'{region_id}_vlm_semantic_v1.json',
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError('02A output not found: ' + ', '.join(str(x) for x in candidates))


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


def load_nodes_and_embeddings():
    """Load OBJECT nodes and keep only actual leaf nodes for 02C retrieval.

    Leaf detection does not depend on depth. A node is a leaf when no other
    OBJECT node points to it as parent and its valid OBJECT children list is empty.
    This allows children-less nodes at depth 2/3/4 while excluding broad parents.
    """
    if not NODES_JSONL.exists():
        raise FileNotFoundError(f'missing OBJECT nodes; rerun 07 after taxonomy changes: {NODES_JSONL}')
    if not EMBEDDINGS_NPY.exists():
        raise FileNotFoundError(f'missing OBJECT embeddings; rerun 07 after taxonomy changes: {EMBEDDINGS_NPY}')

    nodes_all = read_jsonl(NODES_JSONL)
    embeddings_all = np.load(EMBEDDINGS_NPY).astype(np.float32)
    if len(nodes_all) != embeddings_all.shape[0]:
        raise ValueError(f'node count mismatch: nodes={len(nodes_all)}, embeddings={embeddings_all.shape}')

    object_rows = []
    for index, node in enumerate(nodes_all):
        category = str(node.get('category_raw') or '').strip().upper()
        if node.get('domain') == 'object' or category == 'OBJECT':
            object_rows.append((index, dict(node)))

    object_ids = {
        str(node.get('node_id')).strip()
        for _, node in object_rows
        if str(node.get('node_id') or '').strip()
    }
    children_by_parent = {node_id: set() for node_id in object_ids}

    # parent_id is treated as the authoritative relationship.
    for _, node in object_rows:
        node_id = str(node.get('node_id') or '').strip()
        parent_id = str(node.get('parent_id') or '').strip()
        if node_id and parent_id in children_by_parent:
            children_by_parent[parent_id].add(node_id)

    # Merge valid children entries as a defensive fallback for older indexes.
    for _, node in object_rows:
        node_id = str(node.get('node_id') or '').strip()
        if node_id not in children_by_parent:
            continue
        for child in as_list(node.get('children')):
            child_id = _child_node_id(child)
            if child_id in object_ids:
                children_by_parent[node_id].add(child_id)

    selected_nodes = []
    selected_rows = []
    leaf_depth_counts = Counter()
    total_leaf_nodes = 0

    for source_index, node in object_rows:
        node_id = str(node.get('node_id') or '').strip()
        child_ids = sorted(children_by_parent.get(node_id, set()))
        is_leaf = len(child_ids) == 0

        item = dict(node)
        item['_object_children'] = child_ids
        item['_object_children_count'] = len(child_ids)
        item['is_leaf'] = is_leaf

        if is_leaf:
            total_leaf_nodes += 1
            try:
                leaf_depth_counts[int(item.get('depth') or item.get('level') or 0)] += 1
            except Exception:
                leaf_depth_counts[0] += 1

        if OBJECT_REQUIRE_LEAF and not is_leaf:
            continue

        item['_row'] = len(selected_nodes)
        selected_nodes.append(item)
        selected_rows.append(source_index)

    if not selected_nodes:
        raise RuntimeError(
            'No eligible OBJECT nodes remain after leaf filtering. '
            'Check node_id/parent_id/children in tag_tree_nodes_v1.jsonl.'
        )

    embeddings = embeddings_all[selected_rows]
    stats = {
        'object_nodes_total': len(object_rows),
        'leaf_object_nodes': total_leaf_nodes,
        'nonleaf_object_nodes': len(object_rows) - total_leaf_nodes,
        'eligible_object_nodes': len(selected_nodes),
        'leaf_depth_counts': dict(sorted(leaf_depth_counts.items())),
        'require_leaf': OBJECT_REQUIRE_LEAF,
    }
    return selected_nodes, embeddings, stats


def object_candidates_from_02a(parsed):
    result = []
    seen = set()
    for index, item in enumerate(as_list(parsed.get('object_name_candidates')), start=1):
        if not isinstance(item, dict):
            continue
        cn = str(item.get('name_cn') or '').strip()
        en = str(item.get('name_en') or '').strip()
        key = (cn.lower(), en.lower())
        if not any(key) or key in seen:
            continue
        seen.add(key)
        result.append({
            'candidate_index': index,
            'name_cn': cn,
            'name_en': en,
            'specificity_rank': int(item.get('specificity_rank') or index),
            'evidence': str(item.get('evidence') or '').strip(),
        })
    if result:
        return result[:4]

    # Compatibility fallback for pre-v2 02A JSON.
    names = []
    names.extend(as_list(parsed.get('candidate_names_cn')))
    names.extend(as_list(parsed.get('candidate_names_en')))
    names.extend(as_list(parsed.get('candidate_object_names')))
    primary = parsed.get('primary_object_name') or parsed.get('primary_label')
    if primary:
        names.insert(0, primary)
    for name in names:
        text = str(name or '').strip()
        if not text:
            continue
        cn = text if re.search(r'[\u4e00-\u9fff]', text) else ''
        en = '' if cn else text
        key = (cn.lower(), en.lower())
        if key in seen:
            continue
        seen.add(key)
        result.append({
            'candidate_index': len(result) + 1,
            'name_cn': cn,
            'name_en': en,
            'specificity_rank': len(result) + 1,
            'evidence': 'legacy fallback',
        })
        if len(result) >= 4:
            break
    return result


def load_embedder():
    sys.path.insert(0, str(EMB_CODE / 'src'))
    from models.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(model_name_or_path=str(EMB_MODEL), default_instruction=EMBED_INSTRUCTION)


def embed_candidate_names(embedder, candidates, batch_size=None):
    """按 batch_size 分批嵌入，避免一次性把全部候选名送进 GPU 导致 OOM。

    embedder.process() 内部会把整批文本 pad 成 [N, L] 张量做一次 forward，
    显存占用与 N 成正比。509 张图约 2000 条候选名，单次 forward 峰值会超过 24GB 卡。
    分批后峰值降到 1/62，结果按原顺序拼接——顺序必须与 candidates 一致，
    因为 gather_tasks 用 refs 的 (start, count) 切片取回每条任务的向量，错位会静默错配标签。
    """
    if batch_size is None:
        batch_size = int(os.environ.get('OBJECT_EMBED_BATCH', '32'))
    batch_size = max(1, batch_size)

    texts = []
    for item in candidates:
        text = ' / '.join(x for x in [item.get('name_cn'), item.get('name_en')] if x)
        texts.append(f'concrete object: {text}')
    inputs = [{'text': text, 'instruction': EMBED_INSTRUCTION} for text in texts]

    if not inputs:
        return np.zeros((0, 0), dtype=np.float32)

    chunks = []
    with torch.inference_mode():
        for i in range(0, len(inputs), batch_size):
            vectors = embedder.process(inputs[i:i + batch_size], normalize=True)
            if hasattr(vectors, 'detach'):
                vectors = vectors.detach().cpu().float().numpy()
            else:
                vectors = np.asarray(vectors, dtype=np.float32)
            chunks.append(vectors)

    vectors = np.concatenate(chunks, axis=0)
    if vectors.shape[0] != len(inputs):
        raise RuntimeError(
            f'embedding count mismatch: got {vectors.shape[0]}, expected {len(inputs)}'
        )
    return np.asarray([normalize_vec(x) for x in vectors], dtype=np.float32)


def node_name_similarity(candidate, node):
    query_names = [candidate.get('name_cn'), candidate.get('name_en')]
    node_names = [node.get('name'), node.get('name_cn'), node.get('name_en')]
    best = 0.0
    for query in query_names:
        for target in node_names:
            best = max(best, string_similarity(query, target))
    return best


def recall_official_tag_candidates(candidates, query_vectors, nodes, embeddings):
    """Recall internally with TopK per name, then expose at most four UNIQUE official tags.

    The internal pool may contain 4 * TopK rows, but 02C never asks the VLM to score
    all of them. Rows are merged globally by tag_node_id. For every official tag we
    keep the strongest supporting 02A name, then retain only the top-N unique tags.
    """
    pooled = []
    for candidate, query_vec in zip(candidates, query_vectors):
        scores = embeddings @ normalize_vec(query_vec)
        order = np.argsort(-scores)[:OBJECT_RECALL_TOPK_PER_NAME]
        for rank, row_index in enumerate(order, start=1):
            node = nodes[int(row_index)]
            embedding_similarity = clamp01(float(scores[int(row_index)]))
            name_similarity = node_name_similarity(candidate, node)
            recall_score = 0.60 * embedding_similarity + 0.40 * name_similarity
            pooled.append({
                'candidate_index': candidate['candidate_index'],
                'candidate_name_cn': candidate.get('name_cn'),
                'candidate_name_en': candidate.get('name_en'),
                'candidate_evidence': candidate.get('evidence'),
                'candidate_specificity_rank': candidate.get('specificity_rank'),
                'tag_node_id': node.get('node_id'),
                'tag_id': str(node.get('raw_id') or ''),
                'tag_name_cn': node.get('name_cn') or node.get('name'),
                'tag_name_en': node.get('name_en'),
                'tag_depth': node.get('depth'),
                'tag_is_leaf': bool(node.get('is_leaf')),
                'tag_children_count': int(node.get('_object_children_count') or 0),
                'retrieval_rank_for_name': rank,
                'embedding_similarity': round(embedding_similarity, 6),
                'name_similarity': round(name_similarity, 6),
                'recall_score': round(clamp01(recall_score), 6),
            })

    # Merge globally by official tag. The same tag recalled by multiple names remains
    # one candidate, linked to the strongest supporting 02A name.
    by_tag = {}
    support_names = {}
    for item in pooled:
        key = str(item.get('tag_node_id') or item.get('tag_id') or '').strip()
        if not key:
            continue
        support_names.setdefault(key, []).append({
            'candidate_index': item.get('candidate_index'),
            'name_cn': item.get('candidate_name_cn'),
            'name_en': item.get('candidate_name_en'),
            'recall_score': item.get('recall_score'),
            'embedding_similarity': item.get('embedding_similarity'),
            'name_similarity': item.get('name_similarity'),
        })
        old = by_tag.get(key)
        quality = (
            item.get('recall_score') or 0.0,
            item.get('name_similarity') or 0.0,
            item.get('embedding_similarity') or 0.0,
            -(item.get('candidate_specificity_rank') or 999),
        )
        if old is None:
            by_tag[key] = item
        else:
            old_quality = (
                old.get('recall_score') or 0.0,
                old.get('name_similarity') or 0.0,
                old.get('embedding_similarity') or 0.0,
                -(old.get('candidate_specificity_rank') or 999),
            )
            if quality > old_quality:
                by_tag[key] = item

    result = []
    for key, item in by_tag.items():
        row = dict(item)
        row['supporting_object_names'] = sorted(
            support_names.get(key, []),
            key=lambda x: (
                x.get('recall_score') or 0.0,
                x.get('name_similarity') or 0.0,
                x.get('embedding_similarity') or 0.0,
            ),
            reverse=True,
        )
        result.append(row)

    result.sort(
        key=lambda x: (
            x.get('recall_score') or 0.0,
            x.get('name_similarity') or 0.0,
            x.get('embedding_similarity') or 0.0,
        ),
        reverse=True,
    )
    result = result[:OBJECT_MAX_OFFICIAL_TAG_CANDIDATES]
    for index, item in enumerate(result, start=1):
        item['pair_order'] = index
        item['pair_id'] = f"tag_{item.get('tag_id') or item.get('tag_node_id')}"
    return result


def build_prompt(parsed, pairs, model_filename_hint):
    pair_lines = []
    for pair in pairs:
        pair_lines.append(
            f"{pair['pair_order']}. pair_id={pair['pair_id']} | "
            f"candidate_name_cn={pair.get('candidate_name_cn') or ''} | "
            f"candidate_name_en={pair.get('candidate_name_en') or ''} | "
            f"official_tag_id={pair.get('tag_id') or ''} | "
            f"official_tag_name_cn={pair.get('tag_name_cn') or ''} | "
            f"official_tag_name_en={pair.get('tag_name_en') or ''}"
        )
    pair_text = '\n'.join(pair_lines)
    return f'''
You will receive two images of the same single object: a context crop and a masked crop.

Weak model-filename evidence (auxiliary only):
{model_filename_hint or '<none>'}

02A visual description:
{parsed.get('visual_description') or ''}

The following official-tag candidates are frozen. Each one is a UNIQUE existing legal company OBJECT tag linked to its strongest supporting 02A name.
{pair_text}

For every supplied official-tag candidate, score these four values independently from 0.00 to 1.00:
- visual_support_confidence: whether the image supports the natural-language candidate name.
- name_tag_consistency: whether the candidate name and official tag name refer to the same object/category.
- specificity_support: whether the image/visible text/filename supports the candidate's level of detail. Do not reward unsupported fine-grained guesses.
- filename_support: whether the weak filename evidence supports this pair. Filename evidence must never override a visual contradiction.

Strict rules:
- Return every supplied pair_id exactly once and in the same order.
- There are at most four unique official tags.
- Do not add, omit, replace, merge, or rename a record.
- Do not output parent categories, taxonomy paths, or any new tag id.
- A broad official tag may be consistent but should receive lower specificity_support than a directly supported specific tag.
- Pure geometry names should receive low visual_support_confidence when a semantic object identity is visible.
- Keep reason under 20 Chinese characters.

Return valid JSON only:
{{
  "pair_scores": [
    {{
      "pair_id": "exact supplied pair_id",
      "visual_support_confidence": 0.00,
      "name_tag_consistency": 0.00,
      "specificity_support": 0.00,
      "filename_support": 0.00,
      "reason": "简短原因"
    }}
  ]
}}
'''.strip()


def parse_pair_scores(raw_output, frozen_pairs):
    parse_mode = 'full_json'
    try:
        parsed = extract_json(raw_output)
        score_rows = as_list(parsed.get('pair_scores'))
    except Exception:
        # Recovery for a missing comma between otherwise valid score objects.
        # This is safe because each score row is flat and pair_id is frozen.
        parse_mode = 'recovered_flat_objects'
        score_rows = []
        pattern = re.compile(r'\{[^{}]*"pair_id"\s*:\s*"[^"]+"[^{}]*\}', re.DOTALL)
        for match in pattern.finditer(str(raw_output or '')):
            try:
                row = json.loads(match.group(0))
            except Exception:
                continue
            if isinstance(row, dict):
                score_rows.append(row)
        if not score_rows:
            raise
    by_id = {}
    for row in score_rows:
        if not isinstance(row, dict):
            continue
        pair_id = str(row.get('pair_id') or '').strip()
        if pair_id and pair_id not in by_id:
            by_id[pair_id] = row

    merged = []
    missing = []
    for pair in frozen_pairs:
        score = by_id.get(pair['pair_id'])
        if score is None:
            missing.append(pair['pair_id'])
            score = {}
        item = dict(pair)
        item.update({
            'visual_support_confidence': round(clamp01(score.get('visual_support_confidence')), 6),
            'name_tag_consistency': round(clamp01(score.get('name_tag_consistency')), 6),
            'specificity_support': round(clamp01(score.get('specificity_support')), 6),
            'filename_support': round(clamp01(score.get('filename_support')), 6),
            'reason': str(score.get('reason') or '').strip(),
        })
        item['stage02c_confidence'] = round(
            0.55 * item['visual_support_confidence']
            + 0.35 * item['name_tag_consistency']
            + 0.10 * item['specificity_support'],
            6,
        )
        merged.append(item)

    extra = [pair_id for pair_id in by_id if pair_id not in {x['pair_id'] for x in frozen_pairs}]
    return merged, missing, extra, parse_mode


def gather_tasks(rows, nodes, embeddings):
    tasks = []
    all_candidates = []
    refs = []

    for row in rows:
        target_manifest = load_json(Path(row['target_region_dir']) / 'target_region_manifest.json')
        for region in as_list(target_manifest.get('regions'))[:MAX_VLM_REGIONS]:
            region_id = region['region_id']
            source_02a = find_02a_json(row, region_id)
            obj = load_json(source_02a)
            parsed = obj.get('parsed') or {}
            candidates = object_candidates_from_02a(parsed)
            tasks.append({
                'row': row,
                'region': region,
                'region_id': region_id,
                'source_02a_json': source_02a,
                'parsed': parsed,
                'candidates': candidates,
            })
            refs.append((len(all_candidates), len(candidates)))
            all_candidates.extend(candidates)

    if not all_candidates:
        return tasks

    print('[1/3] loading object-name embedder for global recall ...')
    embedder = load_embedder()
    vectors = embed_candidate_names(embedder, all_candidates)
    del embedder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for task, (start, count) in zip(tasks, refs):
        task_vectors = vectors[start:start + count]
        task['pairs'] = recall_official_tag_candidates(task['candidates'], task_vectors, nodes, embeddings)
    return tasks


def main():
    started = time.time()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)
    nodes, embeddings, node_stats = load_nodes_and_embeddings()

    print('========== 02C Object Candidate Confidence V1 ==========')
    print(f'rows={len(rows)}')
    print(f'object_nodes_total={node_stats["object_nodes_total"]}')
    print(f'leaf_object_nodes={node_stats["leaf_object_nodes"]}')
    print(f'eligible_object_nodes={len(nodes)}')
    print(f'leaf_depth_counts={node_stats["leaf_depth_counts"]}')
    print(f'require_object_leaf={OBJECT_REQUIRE_LEAF}')
    print(f'recall_topk_per_name={OBJECT_RECALL_TOPK_PER_NAME}')
    print(f'max_official_tag_candidates={OBJECT_MAX_OFFICIAL_TAG_CANDIDATES}')
    print(f'max_new_tokens={MAX_NEW_TOKENS}')
    print()

    tasks = gather_tasks(rows, nodes, embeddings)

    print('[2/3] loading Qwen3-VL for frozen pair scoring ...')
    processor = AutoProcessor.from_pretrained(str(VLM_MODEL), trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(VLM_MODEL), torch_dtype='auto', device_map='auto', trust_remote_code=True
    )
    model.eval()

    counts = Counter()
    outputs = []

    print('[3/3] scoring object name-tag pairs ...')
    for task in tasks:
        row = task['row']
        region = task['region']
        region_id = task['region_id']
        image_id = row['image_id']
        out_dir = Path(row['output_dir']) / 'object_candidate_confidence'
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f'{region_id}_object_candidate_confidence_02c_v1.json'

        context_path = Path(region['context_crop_path'])
        masked_path = Path(region['masked_crop_path'])
        pairs = task.get('pairs') or []

        raw_output = ''
        try:
            if not pairs:
                raise RuntimeError('no recalled legal OBJECT tag pairs')
            prompt = build_prompt(task['parsed'], pairs, filename_hint(row.get('image_path')))
            messages = [
                {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM_TEXT}]},
                {'role': 'user', 'content': [
                    {'type': 'image', 'image': str(context_path)},
                    {'type': 'image', 'image': str(masked_path)},
                    {'type': 'text', 'text': prompt},
                ]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors='pt'
            )
            inputs = inputs.to(next(model.parameters()).device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
            raw_output = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            pair_scores, missing, extra, parse_mode = parse_pair_scores(raw_output, pairs)
            parse_ok = len(missing) == 0 and len(extra) == 0
            result = {
                'image_id': image_id,
                'region_id': region_id,
                'status': 'ok' if parse_ok else 'partial_pair_score_output',
                'source_02a_json': str(task['source_02a_json']),
                'context_image_path': str(context_path),
                'masked_image_path': str(masked_path),
                'model_filename_evidence': filename_hint(row.get('image_path')),
                'object_name_candidates': task['candidates'],
                'official_tag_candidate_count': len(pairs),
                'official_tag_candidates': pairs,
                'pair_scores': pair_scores,
                'missing_pair_ids': missing,
                'extra_pair_ids': extra,
                'raw_output': raw_output,
                'json_parse_mode': parse_mode,
                'json_parse_ok': parse_ok,
                'note': '02C scores frozen name-tag pairs only. It never generates or completes taxonomy paths.',
            }
            counts['ok' if parse_ok else 'partial'] += 1
        except Exception as error:
            counts['failed'] += 1
            result = {
                'image_id': image_id,
                'region_id': region_id,
                'status': 'failed',
                'source_02a_json': str(task['source_02a_json']),
                'model_filename_evidence': filename_hint(row.get('image_path')),
                'object_name_candidates': task.get('candidates', []),
                'official_tag_candidates': pairs,
                'pair_scores': [],
                'raw_output': raw_output,
                'error': repr(error),
                'traceback': traceback.format_exc(),
                'json_parse_ok': False,
            }

        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        outputs.append({
            'image_id': image_id,
            'region_id': region_id,
            'status': result['status'],
            'output_json': str(out_path),
            'pair_count': len(result.get('pair_scores') or []),
        })
        print(f"{image_id} {region_id} status={result['status']} pairs={len(result.get('pair_scores') or [])}")

    report = {
        'stage': '02c_score_object_candidates_batch_v1',
        'batch_manifest': str(BATCH_MANIFEST),
        'nodes_jsonl': str(NODES_JSONL),
        'embeddings_npy': str(EMBEDDINGS_NPY),
        'object_nodes': len(nodes),
        'object_nodes_total': node_stats['object_nodes_total'],
        'leaf_object_nodes': node_stats['leaf_object_nodes'],
        'nonleaf_object_nodes': node_stats['nonleaf_object_nodes'],
        'leaf_depth_counts': node_stats['leaf_depth_counts'],
        'require_object_leaf': OBJECT_REQUIRE_LEAF,
        'candidate_policy': 'OBJECT leaf nodes only; depth is not used as a filter.',
        'recall_topk_per_name': OBJECT_RECALL_TOPK_PER_NAME,
        'max_official_tag_candidates': OBJECT_MAX_OFFICIAL_TAG_CANDIDATES,
        'counts': dict(counts),
        'outputs': outputs,
        'elapsed_seconds': round(time.time() - started, 2),
        'note': '02C recalls only legal OBJECT leaf nodes, exposes at most four unique tags, and scores frozen records. Depth is not used as a filter.',
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('done')
    print(json.dumps({'counts': dict(counts), 'report': str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
