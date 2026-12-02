"""FU table (docs/fu_table_plan.md): the sharded exact unlearning mechanism against retraining from scratch and against the
original model, on the current pipeline (log1p data, config 'standard', threshold re-chosen on validation after every
operation, as in the C1/C2 runner).

    python scripts/fu_table/run_fu_table.py results/fu_table_smoke --config configs/fu_table_smoke.json
    python scripts/fu_table/run_fu_table.py results/fu_table --config configs/fu_table.json [--resume]

Per unit (seed x family):
1. fit the S-shard ensemble (`original`); draw the K-request stream of the family (scripts/dt/run_stress_trajectories);
2. serve the requests one at a time, one operation per request, with three models (order rotated per request):
   `shard_full` and `shard_fixed` (exact unlearning of the touched shard) and `retrain` (the whole ensemble trained
   from a fresh initialisation on the rows still alive: the reference that exact unlearning must equal);
3. after the last request: verify_bit_exact of both unlearned models, then a one-shard model (`original_single`)
   and its single retrain from scratch on D \\ F (`retrain_single`), the non-sharded reference.

Timed section of an operation = the operation plus the threshold re-selection on validation (the model-ready boundary).
Quality is computed outside the timed sections, on every evaluation split named in the config (`eval_splits`). FIFO
latencies are derived from these times by scripts/fu_table/make_fu_table.py, not run in a wall-clock loop.

Refuses to start while the sensitivity sweep (results/dt_sensitivity) is running: both measure wall-clock time here.
--resume accepts only the same config/source and skips completed units; a partial unit is never overwritten.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from scripts.dt.machine import prefer_performance
from scripts.dt.run_batch_dt import weights_sha
from scripts.dt.run_online_confirmation import stream_config, write_json
from scripts.dt.run_predictive_confirmation import keep_awake
from scripts.dt.run_stress_trajectories import stream_requests
from scripts.shard.fpr_threshold_check import choose as choose_threshold, sweep
from scripts.shard.shard_v2 import data_content_sha256
from scripts.shard.shard_v3 import EXPECTED_CLIENT_ROWS, load_protocol_data
from scripts.shard.train_config import CONFIGS
from src.data.federated import partition
from src.data.prepare_log1p import check_numeric_transform
from src.eval.utility_breakdown import detector_metrics
from src.fu.shard_exact import ForgetRequest, ShardConfig, ShardedUnlearner, assign_shards

# Seeds of every earlier protocol or design (v2, v3, DT confirmations, C1/C2, level-2 design, sensitivity S4).
USED_SEEDS = (set(range(50042, 50052)) | set(range(60042, 60052)) | {71042, 71043, 71044, 72042, 72043, 72044}
              | {73042, 73043, 73044} | set(range(74042, 74048)) | {75042, 75043})
SWEEP = ROOT/'results/dt_sensitivity'
SWEEP_CONFIGS = 35
SERVED = ('shard_full', 'shard_fixed', 'retrain')
ENSEMBLE = ('original', 'retrain', 'shard_full', 'shard_fixed')
SINGLE = ('original_single', 'retrain_single')
METRICS = ('macro_f1', 'fpr', 'recall_attack')


def lf_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def source_hashes(config_path, plan_path):
    paths = list((ROOT/'src').rglob('*.py')) + list((ROOT/'scripts/dt').glob('*.py'))
    paths += list((ROOT/'scripts/fu_table').glob('*.py'))
    paths += [ROOT/'scripts/shard'/p for p in ('shard_v2.py', 'shard_v3.py', 'stream_v3.py', 'train_config.py',
                                                'fpr_threshold_check.py')]
    paths += [Path(config_path).resolve(), Path(plan_path).resolve()]
    return {p.resolve().relative_to(ROOT).as_posix(): lf_sha256(p) for p in sorted(set(paths))}


def sweep_active():
    """True while the sensitivity sweep's driver process is alive and has not finished its configs."""
    pid_file, runs = SWEEP/'driver.pid', SWEEP/'runs.jsonl'
    if sys.platform != 'win32' or not pid_file.exists():
        return False
    done = {json.loads(line)['name'] for line in runs.read_text(encoding='utf-8').splitlines() if line.strip()} \
        if runs.exists() else set()
    if len(done) >= SWEEP_CONFIGS:
        return False
    pid = pid_file.read_text(encoding='utf-8', errors='ignore').strip().lstrip('﻿')
    listing = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'], capture_output=True, text=True)
    return 'python' in listing.stdout.lower()


def eval_splits(cfg):
    splits = list(cfg['eval_splits'])
    if not splits or len(set(splits)) != len(splits) or set(splits) - {'calibration', 'test'}:
        raise ValueError(f"eval_splits must be distinct names among 'calibration', 'test', got {splits!r}")
    return splits


def load_data(cfg):
    """train / validation / calibration as in every earlier protocol; the test split only if 'test' is in eval_splits,
    with its manifest hash and its disjointness from the other splits checked."""
    data_dir = ROOT/cfg['data_dir']
    check_numeric_transform(data_dir, cfg['numeric_transform'])
    data, manifest = load_protocol_data(data_dir)
    if 'test' in eval_splits(cfg):
        path = data_dir/'test.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['artifacts_sha256']['test.npz']:
            raise ValueError('Data artifact hash mismatch: test.npz')
        with np.load(path, allow_pickle=False) as arrays:
            data['test'] = dict(arrays)
        for other in ('train', 'validation', 'calibration'):
            if any(set(data['test'][key]) & set(data[other][key]) for key in ('row_id', 'group_id')):
                raise ValueError(f'test overlaps {other}')
    return data, manifest


def threshold(fed, rule):
    margin = fed.margin(fed.validation['X'])
    return float(choose_threshold(rule, sweep(margin, fed.validation['y'])))


def quality(y, margin, t):
    """Detector metrics at the model's own threshold t (predict attack when margin >= t) and at 0, and ROC-AUC."""
    tuned, default = detector_metrics(y, margin, t), detector_metrics(y, margin, 0.)
    return {**{k: tuned[k] for k in METRICS}, **{f'{k}_default_threshold': default[k] for k in METRICS},
            'roc_auc': float(roc_auc_score(y, margin))}


def same_weights(a, b):
    """Every included shard of a equals the one of b, bit for bit (and the same shards are included)."""
    if a.included() != b.included():
        return False
    return all(all(torch.equal(x, y) for x, y in zip(a.shards[j].model.state_dict().values(),
                                                      b.shards[j].model.state_dict().values()))
               for j in a.included())


def fresh_ensemble(base, alive):
    """Untrained copy of base on the rows still alive; fit() then trains every shard from its seed for R_base rounds."""
    ref = base.fork('shard_full')
    ref.alive = alive.copy()
    ref.shards, ref.pending, ref.reference = [], [], None
    return ref


def timed(fn):
    tick = time.perf_counter()
    out = fn()
    return out, time.perf_counter()-tick


def run_unit(data, parts, config, cfg, seed, repeat, family, index, directory):
    directory.mkdir(parents=True, exist_ok=False)
    splits, rule = eval_splits(cfg), cfg['threshold_rule']
    build = lambda assignment: ShardedUnlearner(data['train'], data['validation'], parts, assignment, seed,
                                                'shard_full', config, measure_payload=cfg['measure_payload'])
    clients = len(parts)
    base = build(assign_shards(cfg['shards'], clients))
    fit, fit_seconds = timed(base.fit)
    pd.DataFrame(fit['round_costs']).to_csv(directory/'fit_round_costs.csv', index=False)
    if max(r['wall_seconds'] for r in fit['round_costs']) > cfg['calibration_max_round_seconds']:
        write_json(directory/'invalid_calibration.json', dict(reason='individual fit round > predeclared limit'))
        raise RuntimeError('calibration interruption/slowdown: inspect the saved fit before any measured operation')
    reference = max(sum(r['wall_seconds'] for r in fit['round_costs'] if r['shard'] == j) for j in range(cfg['shards']))
    requests = stream_requests(base, family, stream_config(cfg, repeat))
    shard_of = {c: j for j, a in enumerate(base.assignment_initial) for c in a}
    t_original = threshold(base, rule)
    served = {name: base.fork(name) for name in ('shard_full', 'shard_fixed')}
    thresholds = {name: t_original for name in served}
    alive = base.alive.copy()
    timing, curve = [], []
    retrain = t_retrain = None
    for i, r in enumerate(requests):
        alive[r['f']] = False
        offset = (i+index) % len(SERVED)
        for position, name in enumerate(SERVED[offset:]+SERVED[:offset]):
            if name == 'retrain':
                fed = fresh_ensemble(base, alive)
                out, op = timed(fed.fit)
                cost = out['cost']
            else:
                fed = served[name]
                res, op = timed(lambda: fed.unlearn_batch([ForgetRequest(r['client'], r['f'])], name))
                if not (res.exact and res.structure_ok) or fed.assignment != base.assignment_initial:
                    raise RuntimeError(f'{name}: exactness or structure check failed at request {i+1}')
                cost = res.cost
            t, thr = timed(lambda: threshold(fed, rule))
            if name == 'retrain':
                retrain, t_retrain = fed, t
            else:
                thresholds[name] = t
            timing.append(dict(request=i+1, model=name, position=position, arrival=float(r['time']), client=int(r['client']),
                               shard=shard_of[int(r['client'])], rows=int(r['rows']), seconds_operation=op,
                               seconds_threshold=thr, seconds=op+thr, rounds=int(cost['rounds']),
                               rows_x_rounds=int(cost['rows_x_rounds'])))
        for name, fed, t in (('shard_full', served['shard_full'], thresholds['shard_full']),
                             ('shard_fixed', served['shard_fixed'], thresholds['shard_fixed']),
                             ('retrain', retrain, t_retrain)):
            for s in splits:
                curve.append(dict(request=i+1, model=name, split=s, threshold=t,
                                  **quality(data[s]['y'], fed.margin(data[s]['X']), t)))
        print(json.dumps(dict(unit=directory.name, request=i+1, seconds={row['model']: round(row['seconds'], 2)
                                                                          for row in timing[-len(SERVED):]})), flush=True)
    # Audits and the non-sharded reference run after every measured request.
    checks = {name: served[name].verify_bit_exact() for name in served}
    single = build([list(range(clients))])
    _, single_fit_seconds = timed(single.fit)
    t_single = threshold(single, rule)
    single_final = single.fork('shard_full')
    res, op = timed(lambda: single_final.unlearn_batch([ForgetRequest(r['client'], r['f']) for r in requests], 'shard_full'))
    t_single_final, thr = timed(lambda: threshold(single_final, rule))
    if not (res.exact and res.structure_ok):
        raise RuntimeError('retrain_single: exactness check failed')
    timing.append(dict(request=len(requests), model='retrain_single', position=0, arrival=float(requests[-1]['time']),
                       client=-1, shard=0, rows=int(sum(r['rows'] for r in requests)), seconds_operation=op,
                       seconds_threshold=thr, seconds=op+thr, rounds=int(res.cost['rounds']),
                       rows_x_rounds=int(res.cost['rows_x_rounds'])))
    forget = np.concatenate([np.asarray(r['f'], np.int64) for r in requests])
    X_f, y_f = data['train']['X'][forget], data['train']['y'][forget]
    finals = {'original': (base, t_original), 'retrain': (retrain, t_retrain),
              'shard_full': (served['shard_full'], thresholds['shard_full']),
              'shard_fixed': (served['shard_fixed'], thresholds['shard_fixed']),
              'original_single': (single, t_single), 'retrain_single': (single_final, t_single_final)}
    reference_of = {**{n: 'retrain' for n in ENSEMBLE}, **{n: 'retrain_single' for n in SINGLE}}
    margins = {n: ({s: fed.margin(data[s]['X']) for s in splits}, fed.margin(X_f)) for n, (fed, _) in finals.items()}
    models = []
    for name, (fed, t) in finals.items():
        ref = reference_of[name]
        (me, mf), (re_, rf), tr = margins[name], margins[ref], finals[ref][1]
        common = dict(model=name, reference=ref, threshold=t,
                      bit_exact_vs_reference=same_weights(fed, finals[ref][0]),
                      bit_exact_own_schedule=(bool(checks[name]['bit_exact'] and checks[name]['structure_ok']
                                                   and checks[name]['included_equals_active']) if name in checks else None),
                      agree_forget=float(np.mean((mf >= t) == (rf >= tr))),
                      mae_prob_forget=float(np.abs(expit(mf)-expit(rf)).mean()),
                      acc_forget=float(np.mean((mf >= t) == (y_f == 1))),
                      weights_sha256=json.dumps(weights_sha(fed), sort_keys=True))
        for s in splits:    # one row per evaluation split; the columns above do not depend on it
            models.append(dict(common, split=s, **quality(data[s]['y'], me[s], t),
                               agree_eval=float(np.mean((me[s] >= t) == (re_[s] >= tr))),
                               mae_prob_eval=float(np.abs(expit(me[s])-expit(re_[s])).mean())))
    if not all(m['bit_exact_own_schedule'] for m in models if m['model'] in checks):
        raise RuntimeError(f'verify_bit_exact failed: {directory}')
    meta = dict(seed=seed, repeat=repeat, family=family)
    pd.DataFrame([{**meta, **row} for row in timing]).to_csv(directory/'timing.csv', index=False)
    pd.DataFrame([{**meta, **row} for row in curve]).to_csv(directory/'curve.csv', index=False)
    pd.DataFrame([{**meta, **row} for row in models]).to_csv(directory/'models.csv', index=False)
    write_json(directory/'complete.json', dict(**meta, reference_full_seconds=reference, fit_seconds=fit_seconds,
               single_fit_seconds=single_fit_seconds, forget_rows=int(len(forget)),
               requests=[{**{k: v for k, v in r.items() if k != 'f'}, 'f_sha256': hashlib.sha256(
                   np.asarray(r['f'], np.int64).tobytes()).hexdigest()} for r in requests],
               stream_config=stream_config(cfg, repeat), order_offset=index % len(SERVED)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/fu_table.json')
    parser.add_argument('--plan', type=Path, default=ROOT/'docs/fu_table_plan.md')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--allow-concurrent', action='store_true',
                        help='run even while the sensitivity sweep is running (its timings and these would both be perturbed)')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if set(cfg['seeds']) & USED_SEEDS:
        raise ValueError('seeds of earlier protocols are reserved')
    if sweep_active() and not args.allow_concurrent:
        raise RuntimeError('the sensitivity sweep is running (results/dt_sensitivity); start after it finishes')
    hashes = source_hashes(args.config, args.plan)
    out = args.output
    if out.exists():
        if not args.resume:
            raise FileExistsError(out)
        lock = json.loads((out/'protocol_lock.json').read_text(encoding='utf-8'))
        if lock['config'] != cfg or lock['source_sha256_lf'] != hashes:
            changed = sorted(k for k in set(hashes) | set(lock['source_sha256_lf'])
                             if hashes.get(k) != lock['source_sha256_lf'].get(k))
            raise ValueError(f'config/source differs from the frozen run: {changed}')
    data, manifest = load_data(cfg)
    splits = ('train', 'validation', 'calibration') + (('test',) if 'test' in eval_splits(cfg) else ())
    content = data_content_sha256(data, splits)
    if not out.exists():
        out.mkdir(parents=True)
        write_json(out/'protocol_lock.json', dict(config=cfg, source_sha256_lf=hashes, data_content_sha256=content,
            data_splits=list(splits), data_artifacts_sha256=manifest['artifacts_sha256'],
            frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            machine=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                         numpy=np.__version__), concurrent_with_sweep=bool(sweep_active())))
    lock = json.loads((out/'protocol_lock.json').read_text(encoding='utf-8'))
    if lock['data_content_sha256'] != content:
        raise ValueError('data content differs from the frozen run')
    process = prefer_performance()
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    parts = partition(data['train']['y'], 42, .5, 20)
    if [len(p) for p in parts] != EXPECTED_CLIENT_ROWS:
        raise ValueError('client row counts differ from the frozen partition')
    config = ShardConfig.from_train_config(CONFIGS[cfg['train_config']], min_clients_design=4, merge_below=3)
    write_json(out/'process.json', dict(process=process, started_local=time.strftime('%Y-%m-%dT%H:%M:%S')))
    index = 0
    for repeat, seed in enumerate(cfg['seeds']):
        for family in cfg['families']:
            unit = out/'units'/f'r{repeat}_{family}'
            index += 1
            if (unit/'complete.json').exists():
                continue
            if unit.exists():
                raise RuntimeError(f'partial unit preserved; archive it before resuming: {unit}')
            print(json.dumps(dict(unit=unit.name, seed=seed, status='start')), flush=True)
            run_unit(data, parts, config, cfg, seed, repeat, family, index-1, unit)
    from scripts.fu_table.make_fu_table import main as make_table
    make_table([str(out)])
    write_json(out/'complete.json', dict(units=index, source_hashes_unchanged=source_hashes(args.config, args.plan) == hashes,
                                         ended_local=time.strftime('%Y-%m-%dT%H:%M:%S')))


if __name__ == '__main__':
    with keep_awake():
        main()
