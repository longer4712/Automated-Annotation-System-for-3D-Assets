from pathlib import Path
import os
import json
import re
import time
import traceback

import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

BASE = Path('/home/frontop/physicalai_eval/vlm_semantic_module_v0/general_image_pipeline_v1')
BATCH_MANIFEST = BASE / 'batch_manifest_v1.jsonl'
MODEL_DIR = Path(os.environ.get('QWEN3_VL_MODEL_DIR', '/home/frontop/models/Qwen3-VL-8B-Instruct'))
LOG_DIR = BASE / 'logs'
REPORT = LOG_DIR / '02b_attribute_confidence_report_v1.json'

MAX_VLM_REGIONS = int(os.environ.get('MAX_VLM_REGIONS', '1'))
MAX_NEW_TOKENS = int(os.environ.get('STAGE02B_MAX_NEW_TOKENS', '512'))

SYSTEM_TEXT = (
    'You are an attribute-confidence evaluator for robotics and external 3D asset metadata. '
    'The attributes have already been selected by a previous stage. '
    'You must only score the supplied attributes. '
    'Do not add, remove, replace, merge, rename, or reorder any attribute. '
    'Return compact valid JSON only, without markdown fences.'
)


def read_jsonl(path: Path):
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_json(text: str):
    if text is None:
        raise ValueError('empty output')
    s = text.strip()
    s = re.sub(r'^```(?:json)?\s*', '', s, flags=re.IGNORECASE)
    s = re.sub(r'\s*```$', '', s)
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find('{')
    end = s.rfind('}')
    if start >= 0 and end > start:
        return json.loads(s[start:end + 1])
    raise ValueError('no JSON object found')


def as_list(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def parse_confidence(value):
    try:
        score = float(value)
    except Exception:
        return None
    if not 0.0 <= score <= 1.0:
        return None
    return round(score, 6)


# 修正：全小写集合，以匹配 .lower() 后的输入
VALID_COLLIDER_TYPES = {
    "boundingcube",
    "boundingsphere",
    "convexhull",
    "convexdecomposition"
}

PHYSICAL_DEFAULTS = {
    "mass_kg": 1.0,
    "density_kg_m3": 1000,
    "static_friction": 0.5,
    "dynamic_friction": 0.4,
    "restitution": 0.3,
    "collider_type": "boundingcube",   # 改为全小写
    "rigidbody_enabled": True,
    "stiffness_n_m": 1000,
    "linear_damping": 0.1,
    "angular_damping": 0.1,
}


def validate_physical_properties(raw_parsed):
    phys = raw_parsed.get("physical_properties") if isinstance(raw_parsed, dict) else {}
    if not isinstance(phys, dict):
        phys = {}

    result = {}

    # mass_kg: must be valid positive float
    try:
        v = float(phys.get("mass_kg"))
        result["mass_kg"] = round(v, 6) if v > 0 else None
    except (TypeError, ValueError):
        result["mass_kg"] = None

    # density_kg_m3: must be valid >= 1
    try:
        v = float(phys.get("density_kg_m3"))
        result["density_kg_m3"] = round(v, 6) if v >= 1 else None
    except (TypeError, ValueError):
        result["density_kg_m3"] = None

    # static_friction: must be in [0, 1]
    try:
        v = float(phys.get("static_friction"))
        result["static_friction"] = round(v, 6) if 0.0 <= v <= 1.0 else None
    except (TypeError, ValueError):
        result["static_friction"] = None

    # dynamic_friction: must be in [0, 1]
    try:
        v = float(phys.get("dynamic_friction"))
        result["dynamic_friction"] = round(v, 6) if 0.0 <= v <= 1.0 else None
    except (TypeError, ValueError):
        result["dynamic_friction"] = None

    # restitution: must be in [0, 1]
    try:
        v = float(phys.get("restitution"))
        result["restitution"] = round(v, 6) if 0.0 <= v <= 1.0 else None
    except (TypeError, ValueError):
        result["restitution"] = None

    # collider_type: 直接转小写后与小写集合比对
    ct = str(phys.get("collider_type") or "").strip().lower()
    result["collider_type"] = ct if ct in VALID_COLLIDER_TYPES else None

    # rigidbody_enabled: must be bool or parseable to bool
    rb = phys.get("rigidbody_enabled")
    if isinstance(rb, bool):
        result["rigidbody_enabled"] = rb
    elif str(rb).lower() in ("true", "1"):
        result["rigidbody_enabled"] = True
    elif str(rb).lower() in ("false", "0"):
        result["rigidbody_enabled"] = False
    else:
        result["rigidbody_enabled"] = None

    # stiffness_n_m: must be valid >= 1
    try:
        v = float(phys.get("stiffness_n_m"))
        result["stiffness_n_m"] = round(v, 6) if v >= 1 else None
    except (TypeError, ValueError):
        result["stiffness_n_m"] = None

    # linear_damping: must be in [0, 1.5]
    try:
        v = float(phys.get("linear_damping"))
        result["linear_damping"] = round(v, 6) if 0.0 <= v <= 1.5 else None
    except (TypeError, ValueError):
        result["linear_damping"] = None

    # angular_damping: must be in [0, 1.5]
    try:
        v = float(phys.get("angular_damping"))
        result["angular_damping"] = round(v, 6) if 0.0 <= v <= 1.5 else None
    except (TypeError, ValueError):
        result["angular_damping"] = None

    return result


def find_02a_region_json(vlm_dir: Path, region_id: str):
    candidates = [
        vlm_dir / f'{region_id}_vlm_semantic_02a_v1.json',
        vlm_dir / f'{region_id}_vlm_semantic_v1.json',
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError('02A region output not found. Tried: ' + ', '.join(str(x) for x in candidates))


def selected_attribute_records(parsed):
    selected_ids = []
    seen = set()
    for x in as_list(parsed.get('attribute_tag_id_set')):
        tid = str(x or '').strip()
        if tid and tid not in seen:
            seen.add(tid)
            selected_ids.append(tid)

    db_tags = {}
    for item in as_list(parsed.get('database_attribute_tags')):
        if not isinstance(item, dict):
            continue
        tid = str(item.get('tag_id') or item.get('raw_id') or item.get('id') or '').strip()
        if tid:
            db_tags[tid] = item

    records = []
    for tid in selected_ids:
        item = db_tags.get(tid, {})
        records.append({
            'tag_id': tid,
            'name_cn': str(item.get('name_cn') or item.get('name') or '').strip(),
            'name_en': str(item.get('name_en') or '').strip(),
            'path': as_list(item.get('path')),
            'level': item.get('level'),
        })
    return records


def build_prompt(primary_object_name, visual_description, selected_attributes, geometry=None):
    lines = []
    for idx, item in enumerate(selected_attributes, start=1):
        path_text = ' / '.join(str(x) for x in item.get('path', []) if str(x).strip())
        lines.append(
            f"{idx}. tag_id={item['tag_id']} | "
            f"name_cn={item.get('name_cn') or ''} | "
            f"name_en={item.get('name_en') or ''} | "
            f"path={path_text}"
        )
    attrs_text = '\n'.join(lines)

    geometry_text = ""
    physical_task = ""
    if geometry and geometry.get("status") == "ok":
        geo = geometry["geometry"]
        geometry_text = f"""
3D Model Geometry (from source model file via Trimesh, units in meters):
- length_x: {geo.get('length_x', 'unknown')}
- length_y: {geo.get('length_y', 'unknown')}
- length_z: {geo.get('length_z', 'unknown')}
- bbox_volume (m³): {geo.get('volume', 'unknown')}
"""
        # prompt 中仍然保留混合大小写的展示，便于模型理解
        physical_task = """Physical property prediction task:
Based on the two images, the 3D model geometry, and the object identity, predict realistic physical properties for robotics simulation. EVERY field MUST have a concrete value — never output null.

Value ranges and reference guide:

| Property          | Type    | Range / Options                          | Reference Values                                              |
|-------------------|---------|------------------------------------------|---------------------------------------------------------------|
| mass_kg           | number  | > 0 (typically 0.01–10000)               | = bbox_volume(m³) × density_kg_m3. Wooden chair ~35kg         |
| density_kg_m3     | number  | 10–20000                                 | Wood 600-900, Water ~1000, Plastic ~900-1200, Al ~2700, Steel ~7800, Glass ~2500, Rubber ~1200, Ceramic ~2400, Foam ~50 |
| static_friction   | number  | 0.01–1.0                                 | Rubber/concrete 0.8, Wood/wood 0.4, Metal/metal 0.3, Plastic 0.2, Glass/glass 0.1 |
| dynamic_friction  | number  | 0.01–1.0                                 | Usually 70-90% of static_friction for same material pair       |
| restitution       | number  | 0.0–1.0                                  | Rubber ball 0.8, Wood 0.3, Metal 0.1, Ceramic 0.05, Plastic 0.4 |
| collider_type     | string  | "boundingCube" / "boundingSphere" / "convexHull" / "convexDecomposition" | boundingCube: axis-aligned box; boundingSphere: bounding sphere; convexHull: convex hull of the mesh; convexDecomposition: mesh split into convex pieces |
| rigidbody_enabled | boolean | true / false                             | true for movable/physical objects; false for static scenery, large structures, or background elements |
| stiffness_n_m     | number  | 1–1000000                                | Spring stiffness (N/m). Rubber/soft ~100-1000, Wood ~1000-10000, Plastic ~5000-20000, Metal ~50000-500000, Ceramic/Glass ~100000-1000000 |
| linear_damping    | number  | 0.0–1.5                                  | Resistance to linear motion. Soft/rubber ~0.2-0.5, Wood/plastic ~0.05-0.15, Metal/rigid ~0.01-0.05 |
| angular_damping   | number  | 0.0–1.5                                  | Resistance to rotation. Usually similar to linear_damping for the same material |

Choose collider_type based on the object's 3D shape:
- "boundingCube": axis-aligned box, suitable for most rectangular or arbitrarily shaped objects, computationally cheapest.
- "boundingSphere": bounding sphere, suitable for objects that are roughly spherical.
- "convexHull": convex hull of the mesh, accurate for shapes that are mostly convex (e.g., a rock, a bottle) but not extremely concave.
- "convexDecomposition": decomposes the mesh into multiple convex parts, required for objects with significant concavities (e.g., a chair, a detailed tool).

Important: Predict based on the actual object's material, size, and shape shown in the images. Do NOT copy example reference values from the table — use them only as typical ranges to help you decide. The object in the image may have very different properties.
"""
    elif selected_attributes:
        geometry_text = "\n3D Model Geometry: not available (rely on visual estimation only)\n"

    return f'''
You will receive two images of the same single object:
1. A context crop.
2. A masked crop.

The previous stage has already selected the attributes below.
Your only task is to assign an independent visual-support confidence to every supplied attribute.
{physical_task + chr(10) if physical_task else ""}Object name from the previous stage:
{primary_object_name}

Short visual description from the previous stage:
{visual_description}
{geometry_text}
Selected attributes from stage 02A, in fixed order:
{attrs_text if attrs_text else "(no attributes selected)"}

Strict rules:
- Score every supplied tag_id exactly once.
- Preserve the exact tag_id values and their original order.
- Do not add any tag_id.
- Do not omit any tag_id, even when confidence is 0.00.
- Do not replace or rename an attribute.
- Do not apply any threshold. Stage 03 performs the final threshold gate.
- Confidence must be based on how strongly the image itself supports that specific attribute.
- Do not raise confidence merely because the attribute is plausible for the object category.
- Hidden, physical, functional, environmental, or scale-dependent properties require low confidence unless directly visible.

Scoring guide:
- 0.90-1.00: directly visible, clear, and unambiguous.
- 0.70-0.89: strongly supported, but some visual uncertainty remains.
- 0.40-0.69: plausible, but mainly inferred from object type or incomplete evidence.
- 0.10-0.39: weak visual support or largely unverifiable from the image.
- 0.00-0.09: unsupported or contradicted by the image.

Return ONLY this JSON object.
{{
  "attribute_confidences": [
    {{
      "tag_id": "copy the exact supplied tag_id",
      "confidence": 0.0
    }}
  ],
  "physical_properties": {{
    "mass_kg": "REPLACE_WITH_YOUR_ESTIMATE",
    "density_kg_m3": "REPLACE_WITH_YOUR_ESTIMATE",
    "static_friction": "REPLACE_WITH_YOUR_ESTIMATE",
    "dynamic_friction": "REPLACE_WITH_YOUR_ESTIMATE",
    "restitution": "REPLACE_WITH_YOUR_ESTIMATE",
    "collider_type": "REPLACE_WITH_YOUR_ESTIMATE",
    "rigidbody_enabled": "REPLACE_WITH_YOUR_ESTIMATE",
    "stiffness_n_m": "REPLACE_WITH_YOUR_ESTIMATE",
    "linear_damping": "REPLACE_WITH_YOUR_ESTIMATE",
    "angular_damping": "REPLACE_WITH_YOUR_ESTIMATE"
  }}
}}
CRITICAL: Every "REPLACE_WITH_YOUR_ESTIMATE" string must be replaced with an actual value. Use the range table above. Leaving any placeholder is an error.
'''.strip()


def validate_scores(raw_parsed, selected_attributes):
    selected_ids = [x['tag_id'] for x in selected_attributes]
    incoming = {}

    if isinstance(raw_parsed, dict):
        for item in as_list(raw_parsed.get('attribute_confidences')):
            if not isinstance(item, dict):
                continue
            tid = str(item.get('tag_id') or '').strip()
            if tid not in selected_ids:
                continue
            score = parse_confidence(item.get('confidence'))
            if tid not in incoming or (
                score is not None and (incoming[tid] is None or score > incoming[tid])
            ):
                incoming[tid] = score

    return [
        {
            'tag_id': item['tag_id'],
            'name_cn': item.get('name_cn'),
            'name_en': item.get('name_en'),
            'confidence': incoming.get(item['tag_id']),
        }
        for item in selected_attributes
    ]


def score_one_region(model, processor, image_id, region_id, source_02a_json: Path, out_dir: Path, geometry=None):
    source = json.loads(source_02a_json.read_text(encoding='utf-8'))
    parsed_02a = source.get('parsed') or {}
    selected_attributes = selected_attribute_records(parsed_02a)

    context_path = Path(source.get('context_image_path') or '')
    masked_path = Path(source.get('masked_image_path') or '')

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{region_id}_attribute_confidence_02b_v1.json'

    has_geometry = geometry and geometry.get("status") == "ok"

    if not selected_attributes and not has_geometry:
        out = {
            'stage': '02B_attribute_confidence',
            'image_id': image_id,
            'region_id': region_id,
            'source_02a_json': str(source_02a_json),
            'status': 'ok_empty_selected_attributes',
            'selected_attribute_tag_id_set': [],
            'attribute_confidences': [],
            'physical_properties': dict(PHYSICAL_DEFAULTS),
            'json_parse_ok': True,
            'parse_error': None,
            'raw_output': None,
            'model_dir': str(MODEL_DIR),
            'note': '02A selected no attributes and no geometry available, so 02B had nothing to score.',
        }
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
        return out_path, out

    if not context_path.exists():
        raise FileNotFoundError(f'missing context image: {context_path}')
    if not masked_path.exists():
        raise FileNotFoundError(f'missing masked image: {masked_path}')

    prompt = build_prompt(
        parsed_02a.get('primary_object_name') or parsed_02a.get('primary_label') or '',
        parsed_02a.get('visual_description') or '',
        selected_attributes,
        geometry=geometry,
    )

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
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors='pt',
    )
    device = next(model.parameters()).device
    inputs = inputs.to(device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    generated_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    raw_output = processor.batch_decode(
        generated_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    parse_ok = True
    parse_error = None
    physical_properties = {
        "mass_kg": None, "density_kg_m3": None, "static_friction": None,
        "dynamic_friction": None, "restitution": None,
        "collider_type": None, "rigidbody_enabled": None,
        "stiffness_n_m": None, "linear_damping": None, "angular_damping": None,
    }
    try:
        raw_parsed = extract_json(raw_output)
        scores = validate_scores(raw_parsed, selected_attributes)
        physical_properties = validate_physical_properties(raw_parsed)
    except Exception as e:
        parse_ok = False
        parse_error = repr(e)
        scores = [
            {
                'tag_id': item['tag_id'],
                'name_cn': item.get('name_cn'),
                'name_en': item.get('name_en'),
                'confidence': None,
            }
            for item in selected_attributes
        ]

    out = {
        'stage': '02B_attribute_confidence',
        'image_id': image_id,
        'region_id': region_id,
        'source_02a_json': str(source_02a_json),
        'status': 'ok' if parse_ok else 'parse_failed',
        'selected_attribute_tag_id_set': [x['tag_id'] for x in selected_attributes],
        'attribute_confidences': scores,
        'physical_properties': physical_properties,
        'json_parse_ok': parse_ok,
        'parse_error': parse_error,
        'raw_output': raw_output,
        'model_dir': str(MODEL_DIR),
        'max_new_tokens': MAX_NEW_TOKENS,
        'geometry_available': has_geometry,
        'policy': {
            '02a_attribute_selection_is_authoritative': True,
            '02b_may_add_attributes': False,
            '02b_may_remove_attributes': False,
            '02b_applies_threshold': False,
            'missing_or_invalid_confidence': None,
            'final_threshold_stage': '03_review_gate',
            'physical_properties_predicted': has_geometry,
        },
    }
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return out_path, out


def main():
    start = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(BATCH_MANIFEST)

    tasks = []
    for row in rows:
        image_id = row['image_id']
        vlm_dir = Path(row['vlm_output_dir'])
        out_dir = Path(row['output_dir']) / 'attribute_confidence'

        region_ids = []
        summary_path = vlm_dir / 'vlm_semantic_regions_summary_v1.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            region_ids = [
                str(x.get('region_id'))
                for x in as_list(summary.get('region_outputs'))[:MAX_VLM_REGIONS]
                if x.get('region_id')
            ]
        if not region_ids:
            region_ids = ['region_0']

        geometry_path = Path(row['output_dir']) / 'geometry' / 'geometry_v1.json'
        geometry = None
        if geometry_path.exists():
            try:
                geometry = json.loads(geometry_path.read_text(encoding='utf-8'))
            except Exception:
                pass

        for region_id in region_ids:
            source_02a_json = find_02a_region_json(vlm_dir, region_id)
            source = json.loads(source_02a_json.read_text(encoding='utf-8'))
            selected = selected_attribute_records(source.get('parsed') or {})
            tasks.append({
                'image_id': image_id,
                'region_id': region_id,
                'source_02a_json': source_02a_json,
                'out_dir': out_dir,
                'selected_count': len(selected),
                'geometry': geometry,
            })

    has_any_geometry = any(
        t.get('geometry') and t['geometry'].get('status') == 'ok'
        for t in tasks
    )
    needs_model = any(x['selected_count'] > 0 for x in tasks) or has_any_geometry

    print('========== 02B Independent Attribute Confidence ==========')
    print(f'model_dir={MODEL_DIR}')
    print(f'tasks={len(tasks)}')
    print(f"tasks_with_selected_attributes={sum(x['selected_count'] > 0 for x in tasks)}")
    print(f"tasks_with_geometry={sum(1 for t in tasks if t.get('geometry') and t['geometry'].get('status') == 'ok')}")
    print(f'max_new_tokens={MAX_NEW_TOKENS}')
    print()

    processor = None
    model = None
    if needs_model:
        print('[1/2] loading Qwen3-VL ...')
        processor = AutoProcessor.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(MODEL_DIR),
            torch_dtype='auto',
            device_map='auto',
            trust_remote_code=True,
        )
        model.eval()
    else:
        print('[1/2] no selected attributes or geometry in any task; model loading skipped')

    print('[2/2] scoring frozen 02A attributes ...')
    ok = parse_failed = failed = 0
    outputs = []

    for task in tasks:
        image_id = task['image_id']
        region_id = task['region_id']
        try:
            out_path, out = score_one_region(
                model,
                processor,
                image_id,
                region_id,
                task['source_02a_json'],
                task['out_dir'],
                geometry=task.get('geometry'),
            )
            if out.get('json_parse_ok'):
                ok += 1
            else:
                parse_failed += 1
            outputs.append({
                'image_id': image_id,
                'region_id': region_id,
                'output_json': str(out_path),
                'status': out.get('status'),
                'selected_attribute_tag_id_set': out.get('selected_attribute_tag_id_set', []),
                'attribute_confidences': out.get('attribute_confidences', []),
            })
            print(
                f"{image_id} {region_id} status={out.get('status')} "
                f"selected={len(out.get('selected_attribute_tag_id_set', []))}"
            )
        except Exception as e:
            failed += 1
            task['out_dir'].mkdir(parents=True, exist_ok=True)
            err_path = task['out_dir'] / f'{region_id}_attribute_confidence_02b_v1_error.json'
            err = {
                'stage': '02B_attribute_confidence',
                'image_id': image_id,
                'region_id': region_id,
                'status': 'failed',
                'source_02a_json': str(task['source_02a_json']),
                'error': repr(e),
                'traceback': traceback.format_exc(),
            }
            err_path.write_text(json.dumps(err, ensure_ascii=False, indent=2), encoding='utf-8')
            outputs.append({
                'image_id': image_id,
                'region_id': region_id,
                'output_json': str(err_path),
                'status': 'failed',
                'error': repr(e),
            })
            print(f'{image_id} {region_id} failed: {repr(e)}')

    report = {
        'stage': '02b_score_selected_attributes_batch_v1',
        'model_dir': str(MODEL_DIR),
        'batch_manifest': str(BATCH_MANIFEST),
        'counts': {
            'total_tasks': len(tasks),
            'ok': ok,
            'parse_failed': parse_failed,
            'failed': failed,
        },
        'elapsed_seconds': round(time.time() - start, 2),
        'outputs': outputs,
        'note': (
            '02B only scores attributes frozen by 02A. '
            'It never adds, removes, replaces, or threshold-filters attributes. '
            'Stage 03 must merge these scores by tag_id and apply the final threshold.'
        ),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print()
    print('done')
    print(json.dumps(report['counts'], ensure_ascii=False, indent=2))
    print(f'report={REPORT}')


if __name__ == '__main__':
    main()