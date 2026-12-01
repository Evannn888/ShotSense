"""Frozen finite action-model experiment. Reads prepared numeric arrays only."""
from pathlib import Path
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import random
import resource
import sys
import time

import numpy as np
import torch
from model import ActionModel, choose_actions, training_stats, ridge_predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = {'features': 51, 'actions': 9, 'hidden': 32, 'learning_rate': .001,
          'weight_decay': .01, 'batch_size': 16, 'epochs': 400, 'patience': 50,
          'checkpoint': 'validation_delta_mse', 'min_improvement': 1e-8,
          'decision_margin': .005, 'threads': 2, 'seeds': [42, 43, 44],
          'bootstrap_seed': 20261025, 'bootstrap_samples': 2000}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def freeze():
    if (HERE / 'training_freeze.json').exists() or (HERE / 'fit').exists():
        raise FileExistsError('Never overwrite an existing training freeze/run')
    required = ['PROTOCOL.md', 'source_manifest.json', 'data_pipeline.py', 'test_data_pipeline.py',
                'model.py', 'test_model.py', 'train_model.py', 'test_training.py', 'model_tests.json', 'data_freeze.json',
                'prepared/dataset.npz', 'prepared/receipt.json']
    missing = [p for p in required if not (HERE / p).is_file()]
    if missing: raise FileNotFoundError(missing)
    write(HERE / 'training_freeze.json', {'before_training': True, 'config': CONFIG,
          'files': {p: sha(HERE / p) for p in required},
          'python': sys.version, 'numpy': np.__version__, 'torch': str(torch.__version__),
          'time_utc': datetime.now(timezone.utc).isoformat()})


def validate_freeze():
    frozen = json.loads((HERE / 'training_freeze.json').read_text())
    if frozen['config'] != CONFIG: raise ValueError('Frozen configuration changed')
    for path, digest in frozen['files'].items():
        if sha(HERE / path) != digest: raise ValueError('Frozen file changed: ' + path)
    return frozen


def load_data():
    with np.load(HERE / 'prepared/dataset.npz', allow_pickle=False) as f:
        data = {name: f[name].copy() for name in ('features', 'costs', 'legal', 'ids', 'groups', 'splits', 'rule_costs')}
    n = len(data['ids'])
    if (data['features'].shape != (n, 51) or data['costs'].shape != (n, 9)
            or data['legal'].shape != (n, 9) or data['legal'].dtype != bool
            or not data['legal'][:, 0].all() or len(set(data['ids'].tolist())) != n
            or not set(data['splits'].tolist()).issubset({'train', 'val'})
            or not all(np.isfinite(data[k]).all() for k in ('features', 'costs', 'rule_costs'))):
        raise ValueError('Invalid prepared numeric dataset')
    tr, va = np.flatnonzero(data['splits'] == 'train'), np.flatnonzero(data['splits'] == 'val')
    if len(tr) < 20 or len(va) < 8 or set(data['groups'][tr]) & set(data['groups'][va]):
        raise ValueError('Insufficient or overlapping train/validation groups')
    manifest = json.loads((HERE / 'source_manifest.json').read_text())
    validate_membership(data, manifest['photos'])
    receipt = json.loads((HERE / 'prepared/receipt.json').read_text())
    if receipt['dataset_sha256'] != sha(HERE / 'prepared/dataset.npz') or len(receipt['records']) != n:
        raise ValueError('Prepared receipt/dataset binding mismatch')
    for i, item in enumerate(receipt['records']):
        record_path = (HERE / 'prepared' / item['path']).resolve()
        if not record_path.is_relative_to(HERE / 'prepared/records') or sha(record_path) != item['sha256']:
            raise ValueError('Prepared record identity mismatch')
        record = json.loads(record_path.read_text())
        if (item['source_id'] != str(data['ids'][i]) or record['source_id'] != str(data['ids'][i])
                or not np.array_equal(np.asarray(record['features'], np.float32), data['features'][i])
                or not np.array_equal(np.asarray([c['cost'] for c in record['costs']], np.float32), data['costs'][i])
                or not np.array_equal(np.asarray([g['legal'] for g in record['guards']], bool), data['legal'][i])
                or np.float32(record['rule_baseline']['cost']['cost']) != data['rule_costs'][i]):
            raise ValueError('Prepared row differs from bound record')
    return data, tr, va


def validate_membership(data, rows):
    for key, field in (('ids', 'source_id'), ('groups', 'group'), ('splits', 'split')):
        if data[key].tolist() != [str(row[field]) for row in rows]:
            raise ValueError('Numeric dataset differs from approved ' + field + ' membership/order')


def should_confirm(result):
    return bool(result['better_than_constant'] and result['better_than_rule'])


def selected_cost(costs, selection): return costs[np.arange(len(costs)), selection]


def descriptive(values):
    return {'mean': float(np.mean(values)), 'median': float(np.median(values)),
            'p90': float(np.quantile(values, .9)), 'max': float(np.max(values))}


def train_one(seed, x, delta, tr, va, mean, scale):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = ActionModel(mean, scale, delta[tr].mean(axis=0))
    x_tensor, y = torch.from_numpy(x), torch.from_numpy(delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, stale = copy.deepcopy(model.state_dict()), 0, 0
    with torch.no_grad(): best_loss = float((model(x_tensor[va]) - y[va]).square().mean())
    history = [{'epoch': 0, 'validation_delta_mse': best_loss, 'training_loss': None}]
    started = time.perf_counter()
    for epoch in range(1, CONFIG['epochs'] + 1):
        order = torch.as_tensor(tr)[torch.randperm(len(tr), generator=generator)]
        losses = []
        model.train()
        for indices in order.split(CONFIG['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x_tensor[indices]) - y[indices]).square().mean()
            if not bool(torch.isfinite(loss)): raise ValueError('Nonfinite training loss')
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad(): val_loss = float((model(x_tensor[va]) - y[va]).square().mean())
        history.append({'epoch': epoch, 'validation_delta_mse': val_loss, 'training_loss': float(np.mean(losses))})
        if val_loss < best_loss - CONFIG['min_improvement']:
            best_loss, best, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else: stale += 1
        if stale >= CONFIG['patience']: break
    model.load_state_dict(best); model.eval()
    with torch.no_grad(): prediction = model(x_tensor[va]).numpy()
    out = HERE / 'fit' / ('seed' + str(seed)); out.mkdir(exist_ok=False)
    torch.save({'state_dict': model.state_dict(), 'seed': seed, 'config': CONFIG,
                'best_epoch': best_epoch, 'feature_contract': 'source51-v1'}, out / 'best.pt')
    write(out / 'history.json', history)
    return prediction, {'seed': seed, 'epochs_run': len(history)-1, 'best_epoch': best_epoch,
                        'best_validation_delta_mse': best_loss,
                        'seconds': time.perf_counter()-started,
                        'checkpoint_sha256': sha(out / 'best.pt')}


def bootstrap(control, candidate, groups):
    unique = sorted(set(groups.tolist()))
    lookup = [np.flatnonzero(groups == name) for name in unique]
    rng = np.random.default_rng(CONFIG['bootstrap_seed']); effects = []
    for _ in range(CONFIG['bootstrap_samples']):
        indices = np.concatenate([lookup[i] for i in rng.integers(len(lookup), size=len(lookup))])
        effects.append(float((control[indices].mean()-candidate[indices].mean()) / max(control[indices].mean(), 1e-12)))
    interval = np.quantile(effects, [.025, .975]).tolist()
    return {'relative_improvement': float((control.mean()-candidate.mean())/max(control.mean(), 1e-12)),
            'interval95': interval, 'groups': len(unique), 'resamples': len(effects)}


def run():
    frozen = validate_freeze()
    if (HERE / 'fit').exists(): raise FileExistsError('Preserve completed/interrupted run')
    (HERE / 'fit').mkdir()
    status = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'freeze_sha256': sha(HERE / 'training_freeze.json')}
    write(HERE / 'run_status.json', status)
    try:
        torch.set_num_threads(CONFIG['threads'])
        data, tr, va = load_data()
        x, costs, legal = data['features'], data['costs'], data['legal']
        delta = (costs[:, 1:] - costs[:, :1]).astype(np.float32)
        mean, scale = training_stats(x[tr])
        train_oracle = np.min(np.where(legal[tr], costs[tr], np.inf), axis=1)
        headroom = {'original': descriptive(costs[tr, 0]), 'legal_oracle': descriptive(train_oracle),
                    'improved_photos': int((train_oracle < costs[tr, 0]-1e-8).sum())}
        write(HERE / 'train_headroom.json', headroom)
        if not train_oracle.mean() < costs[tr, 0].mean()-1e-8:
            status.update(status='stopped_train_action_ceiling', headroom=headroom)
            return
        c = costs[va]; l = legal[va]
        constant_delta = np.tile(delta[tr].mean(axis=0), (len(va), 1))
        constant_choice = choose_actions(constant_delta, l)
        constant_cost = selected_cost(c, constant_choice)
        ridge_delta, ridge_weights = ridge_predict(x[tr], delta[tr], x[va], mean, scale)
        ridge_choice = choose_actions(ridge_delta, l)
        rule_cost = data['rule_costs'][va]
        base = {'original': descriptive(c[:, 0]), 'fixed_rule': descriptive(rule_cost),
                'learned_constant': descriptive(constant_cost),
                'ridge_diagnostic': descriptive(selected_cost(c, ridge_choice)),
                'validation_legal_oracle_diagnostic': descriptive(np.min(np.where(l, c, np.inf), axis=1))}
        np.savez_compressed(HERE / 'fit/baselines.npz', ids=data['ids'][va], groups=data['groups'][va],
              mean=mean, scale=scale, constant_delta=constant_delta, constant_choice=constant_choice,
              ridge_delta=ridge_delta, ridge_choice=ridge_choice, ridge_weights=ridge_weights)
        results, chosen_costs, predictions, choices = [], [], [], []
        for seed in CONFIG['seeds']:
            prediction, result = train_one(seed, x, delta, tr, va, mean, scale)
            choice = choose_actions(prediction, l); actual = selected_cost(c, choice)
            result.update(cost=descriptive(actual), identity_count=int((choice == 0).sum()),
                          action_counts={str(i): int((choice == i).sum()) for i in range(9)},
                          better_than_constant=bool(actual.mean() < constant_cost.mean()),
                          better_than_rule=bool(actual.mean() < rule_cost.mean()))
            results.append(result); chosen_costs.append(actual); predictions.append(prediction); choices.append(choice)
            np.savez_compressed(HERE / 'fit' / ('seed'+str(seed)) / 'validation_predictions.npz',
                  ids=data['ids'][va], groups=data['groups'][va], predicted_delta=prediction,
                  selected=choice, actual_cost=actual)
            print('seed', seed, 'best_epoch', result['best_epoch'], 'cost', result['cost']['mean'], flush=True)
            if seed == 42 and not should_confirm(result): break
        avg_cost = np.mean(chosen_costs, axis=0)
        constant_effect = bootstrap(constant_cost, avg_cost, data['groups'][va])
        rule_effect = bootstrap(rule_cost, avg_cost, data['groups'][va])
        worsen = (avg_cost-c[:, 0]) / np.maximum(c[:, 0], .005) > .25
        per_seed_tail = []
        for result, actual in zip(results, chosen_costs):
            bad = (actual-c[:, 0]) / np.maximum(c[:, 0], .005) > .25
            tail = {'seed': result['seed'], 'count': int(bad.sum()), 'fraction': float(bad.mean()),
                    'ids': data['ids'][va][bad].tolist()}
            per_seed_tail.append(tail)
            result['worse_than_original_gt25pct'] = tail
        gates = {'three_seeds': len(results) == 3,
                 'five_pct_vs_constant': constant_effect['relative_improvement'] >= .05,
                 'five_pct_vs_rule': rule_effect['relative_improvement'] >= .05,
                 'two_of_three_vs_each': sum(r['better_than_constant'] and r['better_than_rule'] for r in results) >= 2,
                 'group_interval_positive_constant': constant_effect['interval95'][0] > 0,
                 'group_interval_positive_rule': rule_effect['interval95'][0] > 0,
                 'worse_than_original_25pct_at_most_10pct': float(worsen.mean()) <= .10,
                 'every_seed_tail_at_most_10pct': all(v['fraction'] <= .10 for v in per_seed_tail),
                 'all_selected_legal': all(bool(l[np.arange(len(l)), v].all()) for v in choices)}
        rows = []
        for j, index in enumerate(va):
            rows.append({'id': str(data['ids'][index]), 'group': str(data['groups'][index]),
                         'original_cost': float(c[j, 0]), 'fixed_rule_cost': float(rule_cost[j]),
                         'constant_action': int(constant_choice[j]), 'constant_cost': float(constant_cost[j]),
                         'legal': l[j].tolist(), 'action_costs': c[j].tolist(),
                         'seed_actions': [int(v[j]) for v in choices],
                         'seed_costs': [float(v[j]) for v in chosen_costs],
                         'mean_model_cost': float(avg_cost[j]), 'worsens_original_gt25pct': bool(worsen[j])})
        report = {'scope': 'Previously developed Expert-C imitation proxy; not aesthetic truth or final test',
                  'train_photos': len(tr), 'validation_photos': len(va),
                  'train_groups': len(set(data['groups'][tr])), 'validation_groups': len(set(data['groups'][va])),
                  'baselines': base, 'seeds': results, 'constant_effect': constant_effect, 'rule_effect': rule_effect,
                  'per_seed_tail': per_seed_tail,
                  'gates': gates, 'all_proxy_gates_pass': all(gates.values()), 'validation': rows,
                  'preselected_display_seed': 42, 'production_replaced': False,
                  'peak_process_rss_bytes_linux': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
                  'training_freeze_sha256': sha(HERE / 'training_freeze.json')}
        write(HERE / 'report.json', report)
        validate_freeze()
        status.update(status='proxy_gate_pass_visual_pending' if all(gates.values()) else 'rejected_development_proxy',
                      seeds_run=[r['seed'] for r in results], report_sha256=sha(HERE / 'report.json'))
    except BaseException as error:
        status.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        raise
    finally:
        status['finished_utc'] = datetime.now(timezone.utc).isoformat()
        write(HERE / 'run_status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['freeze', 'run'])
    args = parser.parse_args()
    freeze() if args.stage == 'freeze' else run()
