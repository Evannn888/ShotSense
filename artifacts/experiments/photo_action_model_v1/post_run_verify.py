"""Independent post-training replay for the frozen photo action model.

Reads saved artifacts only (training freeze, prepared numeric dataset, baselines,
checkpoints, validation predictions and report). No photo, RAW, expert or test
pixels are opened. Forward passes are recomputed with NumPy from the saved
state dicts, and every gate and bootstrap interval is recomputed from scratch.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'post_run_verification.json'
MARGIN = .005
SEEDS = [42, 43, 44]
BOOT_SEED = 20261025
BOOT_SAMPLES = 2000
TOLERANCE = 1e-5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(pred, legal):
    predicted = np.concatenate([np.zeros((len(pred), 1)), np.clip(pred.astype(np.float64), -1, 1)], axis=1)
    selected = np.argmin(np.where(legal, predicted, np.inf), axis=1)
    gain = -predicted[np.arange(len(pred)), selected]
    selected[gain <= MARGIN] = 0
    return selected


def group_bootstrap(control, candidate, groups):
    """Paired grouped bootstrap of relative improvement, vectorised by group sums."""
    names, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(names)).astype(np.float64)
    sum_control = np.bincount(inverse, weights=control, minlength=len(names))
    sum_candidate = np.bincount(inverse, weights=candidate, minlength=len(names))
    rng = np.random.default_rng(BOOT_SEED)
    effects = np.empty(BOOT_SAMPLES)
    for i in range(BOOT_SAMPLES):
        draw = rng.integers(len(names), size=len(names))
        n = counts[draw].sum()
        mean_control = sum_control[draw].sum() / n
        mean_candidate = sum_candidate[draw].sum() / n
        effects[i] = (mean_control - mean_candidate) / max(mean_control, 1e-12)
    return np.quantile(effects, [.025, .975]).tolist()


def main():
    result = {'scope': 'Post-training replay and gate recomputation; no image or test-pixel access.'}
    frozen = json.loads((HERE / 'training_freeze.json').read_text())
    report = json.loads((HERE / 'report.json').read_text())
    result['freeze_files_match'] = all(sha(HERE / p) == h for p, h in frozen['files'].items())
    result['report_bound_to_freeze'] = report['training_freeze_sha256'] == sha(HERE / 'training_freeze.json')

    with np.load(HERE / 'prepared/dataset.npz', allow_pickle=False) as f:
        ids = f['ids'].astype(str)
        groups = f['groups'].astype(str)
        splits = f['splits'].astype(str)
        x = f['features'].astype(np.float32)
        costs = f['costs'].astype(np.float64)
        legal = f['legal'].astype(bool)
        rule_costs = f['rule_costs'].astype(np.float64)
    train = np.flatnonzero(splits == 'train')
    val = np.flatnonzero(splits == 'val')
    result['counts'] = {'train': int(len(train)), 'val': int(len(val)),
                        'train_groups': int(len(set(groups[train]))), 'val_groups': int(len(set(groups[val]))),
                        'train_val_group_overlap': int(len(set(groups[train]) & set(groups[val])))}

    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale < 1e-6] = 1.
    baselines = np.load(HERE / 'fit/baselines.npz', allow_pickle=False)
    result['normalisation_max_difference'] = float(max(np.abs(baselines['mean'] - mean).max(),
                                                       np.abs(baselines['scale'] - scale).max()))

    delta = (costs[:, 1:] - costs[:, :1]).astype(np.float32)
    val_ids = ids[val]
    val_legal = legal[val]
    val_original = costs[val, 0]
    val_rule = rule_costs[val]
    val_costs = costs[val]

    constant_delta = np.tile(delta[train].mean(axis=0), (len(val), 1))
    constant_choice = choose(constant_delta, val_legal)
    constant_cost = val_costs[np.arange(len(val)), constant_choice]
    result['constant_choice_matches_saved'] = bool(np.array_equal(constant_choice, baselines['constant_choice']))

    replay = {}
    chosen_costs = []
    for seed in SEEDS:
        state = torch.load(HERE / f'fit/seed{seed}/best.pt', map_location='cpu', weights_only=True)['state_dict']
        weights = {k: v.detach().numpy().astype(np.float32) for k, v in state.items()}
        z = np.clip((x[val] - mean.astype(np.float32)) / scale.astype(np.float32), -5, 5)
        hidden = np.maximum(z @ weights['head.0.weight'].T + weights['head.0.bias'], 0)
        pred = hidden @ weights['head.2.weight'].T + weights['head.2.bias']
        saved = np.load(HERE / f'fit/seed{seed}/validation_predictions.npz', allow_pickle=False)
        choice = choose(pred, val_legal)
        cost = val_costs[np.arange(len(val)), choice]
        replay[str(seed)] = {
            'predicted_max_abs_difference': float(np.abs(pred - saved['predicted_delta']).max()),
            'selected_mismatches': int((choice != saved['selected']).sum()),
            'cost_max_difference': float(np.abs(cost - saved['actual_cost']).max()),
            'ids_match': bool(np.array_equal(saved['ids'].astype(str), val_ids)),
            'groups_match': bool(np.array_equal(saved['groups'].astype(str), groups[val])),
            'all_selected_legal': bool(val_legal[np.arange(len(val)), choice].all()),
            'mean_cost': float(cost.mean()),
        }
        chosen_costs.append(cost)
    result['replay'] = replay
    result['replay_within_tolerance'] = all(
        v['predicted_max_abs_difference'] <= TOLERANCE and v['selected_mismatches'] == 0
        and v['cost_max_difference'] <= 1e-9 and v['ids_match'] and v['groups_match']
        and v['all_selected_legal'] for v in replay.values())

    average = np.mean(chosen_costs, axis=0)
    rule_cost = val_rule
    constant_effect = (constant_cost.mean() - average.mean()) / constant_cost.mean()
    rule_effect = (rule_cost.mean() - average.mean()) / rule_cost.mean()
    constant_interval = group_bootstrap(constant_cost, average, groups[val])
    rule_interval = group_bootstrap(rule_cost, average, groups[val])
    pair_better_constant = [bool(c.mean() < constant_cost.mean()) for c in chosen_costs]
    pair_better_rule = [bool(c.mean() < rule_cost.mean()) for c in chosen_costs]
    worse = (average - val_original) / np.maximum(val_original, .005) > .25
    seed_tails = [float(((c - val_original) / np.maximum(val_original, .005) > .25).mean()) for c in chosen_costs]
    gates = {
        'three_seeds': len(SEEDS) == 3,
        'five_pct_vs_constant': bool(constant_effect >= .05),
        'five_pct_vs_rule': bool(rule_effect >= .05),
        'two_of_three_vs_each': sum(a and b for a, b in zip(pair_better_constant, pair_better_rule)) >= 2,
        'group_interval_positive_constant': bool(constant_interval[0] > 0),
        'group_interval_positive_rule': bool(rule_interval[0] > 0),
        'worse_than_original_25pct_at_most_10pct': bool(worse.mean() <= .10),
        'every_seed_tail_at_most_10pct': all(t <= .10 for t in seed_tails),
        'all_selected_legal': all(v['all_selected_legal'] for v in replay.values()),
    }
    result['recomputed'] = {
        'constant_relative_improvement': float(constant_effect),
        'constant_interval95': constant_interval,
        'rule_relative_improvement': float(rule_effect),
        'rule_interval95': rule_interval,
        'three_seed_mean_cost': float(average.mean()),
        'per_seed_worse_than_original_fraction': seed_tails,
        'gates': gates,
        'all_gates_pass': all(gates.values()),
    }
    saved_gates = report['gates']
    result['gates_match_saved_report'] = saved_gates == gates
    result['interval_max_difference_vs_report'] = float(max(
        abs(constant_interval[0] - report['constant_effect']['interval95'][0]),
        abs(constant_interval[1] - report['constant_effect']['interval95'][1]),
        abs(rule_interval[0] - report['rule_effect']['interval95'][0]),
        abs(rule_interval[1] - report['rule_effect']['interval95'][1])))
    result['baseline_mean_max_difference_vs_report'] = float(max(
        abs(val_original.mean() - report['baselines']['original']['mean']),
        abs(rule_cost.mean() - report['baselines']['fixed_rule']['mean']),
        abs(constant_cost.mean() - report['baselines']['learned_constant']['mean'])))
    result['verified'] = bool(
        result['freeze_files_match'] and result['report_bound_to_freeze']
        and result['normalisation_max_difference'] <= 1e-6 and result['counts']['train_val_group_overlap'] == 0
        and result['constant_choice_matches_saved'] and result['replay_within_tolerance']
        and result['gates_match_saved_report'] and result['interval_max_difference_vs_report'] <= 1e-6
        and result['baseline_mean_max_difference_vs_report'] <= 1e-6)
    # Trainer stores costs as float32 and averages in float32; this replay averages in float64.
    # Attempt 1 with a 1e-9 bound differed by 9.3e-8 on intervals, so the bound is 1e-6 here.
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: result[k] for k in ('verified', 'freeze_files_match', 'report_bound_to_freeze',
                                             'replay_within_tolerance', 'gates_match_saved_report')}, indent=2))
    print('constant effect', round(constant_effect, 6), 'interval', [round(v, 6) for v in constant_interval])
    print('rule effect', round(rule_effect, 6), 'interval', [round(v, 6) for v in rule_interval])
    print('replay', json.dumps(replay, indent=1))
    print('interval diff', result['interval_max_difference_vs_report'], 'baseline diff',
          result['baseline_mean_max_difference_vs_report'])


if __name__ == '__main__':
    main()
