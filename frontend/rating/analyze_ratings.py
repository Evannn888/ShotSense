"""Join exported blind ratings with a bundle's answer key and apply the preference decision rule.

Usage: python -I analyze_ratings.py <bundle.key.json> <ratings.json> [--min-items 30] [--out summary.json]

Rule (master plan, section 5): promote the candidate only if every item is rated, there are at least
--min-items items, the candidate's one-sided exact binomial p <= 0.05 among non-tied items, and the
candidate is flagged "clearly worse" on at most 2 photos. Ties are reported, never counted as wins.
"""
import argparse
import json
import math
from pathlib import Path


def binomial_tail(wins, trials):
    """P(X >= wins) for X ~ Binomial(trials, 0.5)."""
    if trials == 0:
        return 1.0
    return sum(math.comb(trials, k) for k in range(wins, trials + 1)) / 2 ** trials


def analyze(key, ratings, min_items=30, max_severe=2, alpha=0.05):
    if ratings.get('bundle_id') != key['bundle_id'] or ratings.get('spec_sha256') != key['spec_sha256']:
        raise ValueError('These ratings belong to a different bundle')
    items = {item['item_id']: item for item in key['items']}
    candidate, baseline = key['candidate'], key['baseline']
    rows, seen = [], set()
    for rating in ratings['ratings']:
        item = items.get(rating['item_id'])
        if item is None or rating['item_id'] in seen:
            raise ValueError(f"Unexpected or duplicate item {rating['item_id']}")
        if rating['left'] != item['preview_files']['left'] or rating['right'] != item['preview_files']['right']:
            raise ValueError(f"{rating['item_id']}: sides differ from the key")
        if rating['choice'] not in ('left', 'right', 'same'):
            raise ValueError(f"{rating['item_id']}: invalid choice {rating['choice']!r}")
        seen.add(rating['item_id'])
        winner = {'left': item['left_version'], 'right': item['right_version']}.get(rating['choice'])
        severe = {item['left_version']: bool(rating['severe_left']), item['right_version']: bool(rating['severe_right'])}
        rows.append({
            'item_id': rating['item_id'], 'source': item.get('source'), 'label': item.get('label'),
            'left_version': item['left_version'], 'choice': rating['choice'],
            'winner': 'tie' if winner is None else 'candidate' if winner == candidate else 'baseline',
            'candidate_clearly_worse': severe[candidate], 'baseline_clearly_worse': severe[baseline],
            'reason': rating.get('reason', ''), 'seconds_on_item': rating.get('seconds_on_item'),
        })
    wins = sum(r['winner'] == 'candidate' for r in rows)
    losses = sum(r['winner'] == 'baseline' for r in rows)
    p_value = binomial_tail(wins, wins + losses)
    candidate_severe = sum(r['candidate_clearly_worse'] for r in rows)
    complete = len(rows) == len(items)
    formal = complete and len(items) >= min_items
    if not formal:
        decision = 'not_a_formal_test'
    elif p_value <= alpha and candidate_severe <= max_severe:
        decision = 'promote'
    else:
        decision = 'keep_baseline'
    return {
        'bundle_id': key['bundle_id'],
        'versions': {'baseline': key['versions'][baseline], 'candidate': key['versions'][candidate]},
        'items_total': len(items), 'items_rated': len(rows), 'complete': complete,
        'counts': {'candidate_wins': wins, 'baseline_wins': losses, 'ties': sum(r['winner'] == 'tie' for r in rows),
                   'candidate_clearly_worse': candidate_severe,
                   'baseline_clearly_worse': sum(r['baseline_clearly_worse'] for r in rows)},
        'candidate_left_count': sum(r['left_version'] == candidate for r in rows),
        'p_value_one_sided': p_value,
        'rule': {'min_items': min_items, 'alpha': alpha, 'max_candidate_clearly_worse': max_severe},
        'decision': decision, 'rows': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('key', type=Path)
    parser.add_argument('ratings', type=Path)
    parser.add_argument('--min-items', type=int, default=30)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    summary = analyze(json.loads(args.key.read_text(encoding='utf-8')),
                      json.loads(args.ratings.read_text(encoding='utf-8')), min_items=args.min_items)
    if args.out:
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    counts = summary['counts']
    print(f"{summary['versions']['candidate']} vs {summary['versions']['baseline']}: "
          f"wins {counts['candidate_wins']}, losses {counts['baseline_wins']}, ties {counts['ties']}, "
          f"clearly worse {counts['candidate_clearly_worse']} vs {counts['baseline_clearly_worse']}; "
          f"rated {summary['items_rated']}/{summary['items_total']}; "
          f"p={summary['p_value_one_sided']:.4f}; decision={summary['decision']}")


if __name__ == '__main__':
    main()
