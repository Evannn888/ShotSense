"""Join completed development engineering receipts to the reviewed blind sheets.

This is a descriptive diagnosis, not a style score or independent human study.
It reads the private key only after the completed blind review audit.
"""
from __future__ import annotations

import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ROUTES = {
    'current_default': 'natural-adaptive-lut-v2',
    'automatic_color_v2_1': 'automatic-color-v2.1',
    'color_lighting_v1': 'color-lighting-candidate-v1',
}


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def csv_rows(path: Path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def labels(value: str):
    return [v for v in (value or '').split('|') if v]


def bucket(route: str, mapping: dict, review: dict) -> str:
    inverse = {actual: blind for blind, actual in mapping.items()}
    blind = inverse.get(route)
    preferred = labels(review.get('preferred_labels', ''))
    less = labels(review.get('less_preferred_labels', ''))
    if not preferred and not less:
        return 'no_explicit_preference'
    if blind in preferred:
        return 'sole_preference' if len(preferred) == 1 else 'part_of_preference_tie'
    if blind in less:
        return 'explicitly_less_preferred'
    return 'no_explicit_preference'


def append_counts(counter: Counter, values):
    for value in values or []:
        counter[str(value)] += 1


def main():
    review_path = HERE / 'blind_review' / 'parent_style_baseline_review.csv'
    audit_path = HERE / 'blind_review' / 'style_review_audit.json'
    key_path = HERE / 'engineering' / 'private_label_map.json'
    original_path = HERE / 'source_review' / 'parent_review.csv'
    source_audit_path = HERE / 'source_review' / 'parent_original_assessment.json'
    records_path = HERE / 'engineering' / 'records.jsonl'
    if not all(p.is_file() for p in (review_path, audit_path, key_path, original_path, source_audit_path, records_path)):
        raise FileNotFoundError('Required frozen review or engineering receipt is missing')

    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    if audit.get('reviewed_count') != 24 or audit.get('private_mapping_opened') is not False:
        raise RuntimeError('Blind review audit does not permit unmasking')
    mapping_file_hash = sha_file(key_path)
    # Authorized unmasking occurs only after all 24 updated-style reviews are recorded.
    key = json.loads(key_path.read_text(encoding='utf-8'))['mapping_by_photo']
    reviews = {r['photo_id']: r for r in csv_rows(review_path)}
    source_reviews = {r['photo_id']: r for r in csv_rows(original_path)}
    records = {r['id']: r for r in (json.loads(line) for line in records_path.read_text().splitlines() if line.strip())}
    ids = set(reviews)
    if ids != set(source_reviews) or ids != set(records) or ids != set(key):
        raise RuntimeError('Source review, style review, engineering records, and key ids differ')
    if len(ids) != 24:
        raise RuntimeError('Expected exactly 24 reviewed development photos')

    route_summary = {}
    for route, version in ROUTES.items():
        identity = Counter()
        wb_applied = Counter()
        wb_status = Counter()
        wb_reason = Counter()
        auto_policy_status = Counter()
        auto_policy_reason = Counter()
        auto_policy_wb = Counter()
        auto_policy_limits = Counter()
        tone_suggestion = Counter()
        tone_reason = Counter()
        preference = Counter()
        per_photo = {}
        for photo_id in sorted(ids):
            image = records[photo_id]['source_metrics_and_outputs'][route]
            if image.get('processing_version') != version:
                raise RuntimeError(f'Unexpected frozen version at {photo_id}/{route}')
            identity['exact_source_identity' if image.get('exact_source_identity') else 'pixels_changed'] += 1
            gate = image.get('wb_gate_metadata') or {}
            wb = gate.get('white_balance') or {}
            wb_status[str(wb.get('status', 'not_reported'))] += 1
            wb_applied['applied' if wb.get('applied') is True else 'not_applied_or_not_reported'] += 1
            if wb.get('reason'):
                wb_reason[str(wb['reason'])] += 1
            automatic = gate.get('automatic_color') or {}
            policy = automatic.get('policy') or {}
            if policy:
                auto_policy_status[str(policy.get('status', 'not_reported'))] += 1
                append_counts(auto_policy_reason, policy.get('reasons'))
                if policy.get('white_balance'):
                    auto_policy_wb[str(policy['white_balance'])] += 1
                if policy.get('limits') is not None:
                    auto_policy_limits[json.dumps(policy['limits'], sort_keys=True, separators=(',', ':'))] += 1
            tone = image.get('tone_plan_summary') or {}
            tone_suggestion[str(tone.get('suggestion', 'not_reported'))] += 1
            append_counts(tone_reason, tone.get('reasons'))
            pref_bucket = bucket(route, key[photo_id], reviews[photo_id])
            preference[pref_bucket] += 1
            per_photo[photo_id] = {
                'exact_source_identity': bool(image.get('exact_source_identity')),
                'white_balance': {
                    'status': wb.get('status'), 'applied': wb.get('applied'), 'reason': wb.get('reason'),
                },
                'automatic_color_policy': {
                    'status': policy.get('status'), 'reasons': policy.get('reasons'),
                    'limits': policy.get('limits'),
                    'white_balance_policy': policy.get('white_balance'),
                    'source_display_luma_median': policy.get('source_display_luma_median'),
                } if policy else None,
                'tone': {
                    'suggestion': tone.get('suggestion'), 'reasons': tone.get('reasons'),
                    'controls': tone.get('controls'),
                },
                'style_review_relation': pref_bucket,
            }
        route_summary[route] = {
            'processing_version': version,
            'identity_and_pixel_application_counts': dict(identity),
            'white_balance_applied_counts': dict(wb_applied),
            'white_balance_gate_status_counts': dict(wb_status),
            'white_balance_reason_counts': dict(wb_reason),
            'automatic_color_policy_status_counts': dict(auto_policy_status),
            'automatic_color_policy_reason_counts': dict(auto_policy_reason),
            'automatic_color_policy_white_balance_counts': dict(auto_policy_wb),
            'automatic_color_policy_limit_set_counts': dict(auto_policy_limits),
            'tone_suggestion_counts': dict(tone_suggestion),
            'tone_gate_reason_counts': dict(tone_reason),
            'style_review_relation_counts': dict(preference),
            'per_photo': per_photo,
        }

    needs = []
    for photo_id in sorted(ids):
        original = source_reviews[photo_id]
        if original['original_assessment'] != 'needs improvement':
            continue
        style = reviews[photo_id]
        per_route = {}
        for route in ROUTES:
            e = route_summary[route]['per_photo'][photo_id]
            per_route[route] = {
                'exact_source_identity': e['exact_source_identity'],
                'white_balance': e['white_balance'],
                'automatic_color_policy': e['automatic_color_policy'],
                'tone': e['tone'],
                'style_review_relation': e['style_review_relation'],
            }
        needs.append({
            'photo_id': photo_id,
            'category': original.get('category'),
            'original_assessment_note': original.get('notes'),
            'updated_style_review': {
                'preferred_option_count': len(labels(style.get('preferred_labels', ''))),
                'less_preferred_option_count': len(labels(style.get('less_preferred_labels', ''))),
                'notes': style.get('notes'),
                'blind_status': style.get('blind_status'),
            },
            'routes': per_route,
        })

    source_audit = json.loads(source_audit_path.read_text(encoding='utf-8'))
    result = {
        'schema_version': 1,
        'scope': '24 frozen development photos; no held-out sources read or processed',
        'created_unix': time.time(),
        'reviewer_and_evidence_limits': {
            'original_review': source_audit.get('reviewer'),
            'style_review_reviewer': 'root assistant; not an independent human preference study or user acceptance result',
            'prior_naturalness_review_preserved': True,
            'updated_style_review_count': 24,
            'monochrome_negative_control': source_audit.get('monochrome_negative_control'),
            'partially_disclosed_smoke_photo': 'portrait_skin-02',
            'other_blindness_disclosures': audit.get('history'),
            'private_map_opened_after_review': True,
            'human_preference_claim': False,
        },
        'receipt_hashes': {
            'records_jsonl_sha256': sha_file(records_path),
            'private_mapping_sha256': mapping_file_hash,
            'style_review_csv_sha256': sha_file(review_path),
            'style_review_audit_sha256': sha_file(audit_path),
            'source_review_csv_sha256': sha_file(original_path),
            'baseline_source_freeze_sha256': sha_file(HERE / 'baseline_source_freeze.json'),
            'manifest_sha256': sha_file(HERE / 'acquisition' / 'frozen_manifest.json'),
        },
        'interpretation': {
            'style_review_categories': 'A route is a sole preference only when exactly one blind option was preferred and it maps to that route. Multi-option preferences are ties, never wins. Omitted options are not assumed disliked unless explicitly listed as less preferred.',
            'engineering_counts': 'Identity, pixel application, WB gates, and tone gates are execution descriptions, not quality or aesthetic scores.',
            'scope_caveat': 'The six needs are assistant source-only judgments for the historical natural-correction question. They do not establish that a stylized grade is complete or that any route is wrong.',
            'style_mechanism': 'The frozen routes are a natural/default correction and conservative bounded WB/tone correction path. They were not designed as a coordinated, selectable film-style look; changes or gate openings alone cannot satisfy that new objective.',
            'completed_style': 'No route is declared to have completed the newly clarified film-like/social-ready style objective. That requires a new explicitly stylized candidate and separate review.',
        },
        'source_assessment_counts': source_audit.get('counts'),
        'routes': route_summary,
        'historical_needs_review': needs,
    }
    out = HERE / 'baseline_diagnosis.json'
    temp = out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')

    need_lines = []
    for item in needs:
        compact = []
        for route in ROUTES:
            r = item['routes'][route]
            t = r.get('tone') or {}
            w = r.get('white_balance') or {}
            p = r.get('automatic_color_policy') or {}
            compact.append(f"{route}: identity={'是' if r['exact_source_identity'] else '否'}, WB={w.get('status') or '未报告'}/{w.get('reason') or '无原因'}, automatic_policy={p.get('status') or '无'}/{','.join(p.get('reasons') or []) or '无原因'}, limits={p.get('limits') or '未报告'}, tone={t.get('suggestion') or '无'}/{','.join(t.get('reasons') or []) or '无门控原因'}, 风格评审={r['style_review_relation']}")
        need_lines.append(f"- **{item['photo_id']}**：原片判断：{item['original_assessment_note']} 风格盲评：{item['updated_style_review']['notes']}\n  " + '；'.join(compact) + '。')
    routes_lines = []
    for route, summary in route_summary.items():
        routes_lines.append(
            f"- `{route}`（{summary['processing_version']}）：identity/changed={summary['identity_and_pixel_application_counts']}；"
            f"WB applied={summary['white_balance_applied_counts']}，WB status={summary['white_balance_gate_status_counts']}，"
            f"WB reasons={summary['white_balance_reason_counts']}；"
            f"automatic policy={summary['automatic_color_policy_status_counts']}，"
            f"policy reasons={summary['automatic_color_policy_reason_counts']}，"
            f"policy WB={summary['automatic_color_policy_white_balance_counts']}，"
            f"policy limits={summary['automatic_color_policy_limit_set_counts']}；"
            f"tone={summary['tone_suggestion_counts']}，tone reasons={summary['tone_gate_reason_counts']}；"
            f"盲评关系={summary['style_review_relation_counts']}。"
        )
    md = """# v4 baseline diagnosis (development only)

Scope: 24 frozen development photos. This is a traceable engineering diagnosis joined to root-assistant reviews, not an independent human preference study. The first natural-correction review remains preserved; the later review used the user's stated film-like, polished, social-ready style target. `portrait_skin-02` was partially disclosed during smoke validation, and the review audit records an aggregate route-count disclosure; do not call the full review fully blind. `portrait_skin-08` is a monochrome intent negative control.

## Execution and gate counts

Counts describe execution, not quality. Pixel changes and gate-open rates are not aesthetic scores. A tied preference is never counted as a win; options omitted from a preference list are not assumed disliked.

""" + '\n'.join(routes_lines) + """

## Historical six-photo natural-correction needs

The following six source-only judgments belong to the earlier conservative-correction question. They help locate behavior but do not establish failure under the new style goal.

""" + '\n'.join(need_lines) + """

## Interpretation

The frozen routes have different mechanisms. The current default is the natural-adaptive LUT workflow and does not expose a WB gate receipt in these records. Automatic-color-v2.1 applies its natural color path while recording source-dependent color/shadow/tone limits, policy status/reasons, and the note that illuminant/neutral evidence is unvalidated; this is not a selectable film palette. Color-lighting-v1 has separate bounded WB and global-tone decisions. Its 23 identity tone plans are accounted for by uncertain-lighting, night, sunset-silhouette, and no-clear-global-tone gates; that describes its conservative mechanism, not proof that those 23 originals were perfect.

None of these paths was designed as a coordinated film-look system with selectable palettes. A route can apply a correction and still not fulfill the newly requested style; conversely, a gate keeping a warm or night source unchanged does not prove that the source already has the desired style. The review notes do not establish actual user preference, and no frozen route is declared to have completed the film-like/social-ready goal. A new stylized candidate must be evaluated separately on development images before any frozen one-time held-out review.

Detailed per-photo route/gate/style-review links, receipt hashes, and limitations are in `baseline_diagnosis.json`.
"""
    md_path = HERE / 'baseline_diagnosis.zh-CN.md'
    md_temp = md_path.with_suffix('.md.tmp')
    md_temp.write_text(md, encoding='utf-8')
    temp.replace(out)
    md_temp.replace(md_path)
    print('Wrote baseline_diagnosis.json and baseline_diagnosis.zh-CN.md for 24 development photos; no held-out data used.')


if __name__ == '__main__':
    main()
