"""Section 4.1 on the log1p pipeline (docs/fu_v3_log1p_plan.md): the shard v3 design (seeds 60042-60051, the same
20-request streams, S = 4) on the log1p data, every evaluated state at its own Youden threshold chosen on validation.

    python scripts/fu_v3_log1p/run_fu_v3_log1p.py results/fu_v3_log1p_smoke --config configs/fu_v3_log1p_smoke.json
    python scripts/fu_v3_log1p/run_fu_v3_log1p.py results/fu_v3_log1p --config configs/fu_v3_log1p.json [--resume]

The driver writes protocol_lock.json, runs one process per family in parallel (stream_<family>/, log in
stream_<family>.log), then scripts/fu_v3_log1p/make_tables.py. Each family process checks the lock, rebuilds the v3
stream and stops unless it equals results/shard_v3/stream_<family>/stream.json (S = 4) request for request.

Policies and the loop are those of scripts/shard/run_shard_stream_v3.py, without drop_backfill; utility_stop and its
ok() (validation macro-F1 / FPR at margin 0) are unchanged. Only the evaluation differs: report() of v3 measured at
margin 0; evaluate() here chooses the threshold of the serving model on validation (Youden) and measures calibration at
it, at 0, and threshold-free (ROC-AUC, AP, FPR at a fixed recall). Only train, validation and calibration are loaded.

A seed is written to stream_<family>/seeds/<seed>/ only once complete; --resume (same config and source) skips those.
"""
import argparse
import copy
import hashlib
import json
import os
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
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.dt.machine import prefer_performance
from scripts.dt.run_predictive_confirmation import keep_awake
from scripts.shard.fpr_threshold_check import choose, fpr_at_recall, sweep
from scripts.shard.run_shard_stream_v3 import _charge, _reference, _zero_cost, materialize_stream, weights_equal
from scripts.shard.shard_v2 import SMOKE_CONFIG, assign, data_content_sha256
from scripts.shard.shard_v3 import EXPECTED_CLIENT_ROWS, load_protocol_data
from scripts.shard.stream_v3 import FAMILIES, STREAM, batch_windows
from scripts.shard.train_config import CONFIGS
from src.data.federated import partition
from src.data.prepare_log1p import check_numeric_transform
from src.eval.utility_breakdown import detector_metrics
from src.fu.shard_exact import ForgetRequest, ShardConfig, ShardedUnlearner, warm_up

POLICIES = ('none', 'shard_full', 'shard_fixed', 'utility_stop', 'batch_full_2', 'batch_full_5')
METRICS = ('threshold', 'cal_macro_f1', 'cal_fpr', 'cal_recall_attack', 'cal_macro_f1_t0', 'cal_fpr_t0',
           'cal_recall_attack_t0', 'cal_roc_auc', 'cal_ap_attack', 'cal_ap_normal', 'cal_fpr_at_recall_95',
           'cal_fpr_at_recall_99')
STREAM_KEYS = ('step', 'time', 'client', 'shard', 'requested', 'rows', 'forget_request_hash')
PARTITION = dict(seed=42, alpha=.5, clients=20)


def lf_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def source_hashes(config_path, plan_path):
    paths = list((ROOT/'src').rglob('*.py')) + list((ROOT/'scripts/fu_v3_log1p').glob('*.py'))
    paths += [ROOT/'scripts/shard'/p for p in ('run_shard_stream_v3.py', 'shard_v2.py', 'shard_v3.py', 'stream_v3.py',
                                                'train_config.py', 'fpr_threshold_check.py')]
    paths += [Path(config_path).resolve(), Path(plan_path).resolve()]
    return {p.resolve().relative_to(ROOT).as_posix(): lf_sha256(p) for p in sorted(set(paths))}


def write_json(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return obj.as_posix()
        raise TypeError(type(obj).__name__)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=convert), encoding='utf-8')
    os.replace(tmp, path)


def train_config(cfg):
    if cfg['train_config'] == 'smoke':
        if not cfg.get('smoke'):
            raise ValueError("train_config 'smoke' is for smoke configs only")
        return copy.deepcopy(SMOKE_CONFIG)
    return copy.deepcopy(CONFIGS[cfg['train_config']])


def load_data(cfg):
    data_dir = ROOT/cfg['data_dir']
    check_numeric_transform(data_dir, cfg['numeric_transform'])
    data, manifest = load_protocol_data(data_dir)      # train, validation, calibration only
    return data, manifest


def evaluate(fed, data, rule):
    """Calibration metrics of the serving ensemble at its own threshold (chosen on validation by rule), at margin 0, and
    threshold-free. Predict attack when margin >= threshold."""
    if not fed.included():
        return {'unavailable': True, **{k: float('nan') for k in METRICS}}
    va, ca = data['validation'], data['calibration']
    t = float(choose(rule, sweep(fed.margin(va['X']), va['y'])))
    y, m = ca['y'], fed.margin(ca['X'])
    tuned, zero, s = detector_metrics(y, m, t), detector_metrics(y, m, 0.), sweep(m, y)
    return {'unavailable': False, 'threshold': t,
            'cal_macro_f1': tuned['macro_f1'], 'cal_fpr': tuned['fpr'], 'cal_recall_attack': tuned['recall_attack'],
            'cal_macro_f1_t0': zero['macro_f1'], 'cal_fpr_t0': zero['fpr'], 'cal_recall_attack_t0': zero['recall_attack'],
            'cal_roc_auc': float(roc_auc_score(y, m)),
            'cal_ap_attack': float(average_precision_score(y == 1, m)),
            'cal_ap_normal': float(average_precision_score(y == 0, -m)),
            'cal_fpr_at_recall_95': fpr_at_recall(s, .95), 'cal_fpr_at_recall_99': fpr_at_recall(s, .99)}


def make_row(fed, data, rule, context, request, kind, cumulative, delta=None, result=None, **extra):
    exact = fed.verify_exact() if context['policy'] not in ('none', 'full_retrain_single') \
        else {'exact': np.nan, 'structure_ok': np.nan}
    row = {**context, 'step': request['step'], 'kind': kind, 'time': request['time'],
           'client': request.get('client', -1), 'shard': request.get('shard', -1),
           'requested': request.get('requested', 0), 'rows': request.get('rows', 0),
           'forget_request_hash': request.get('forget_request_hash', ''),
           'processed_at': request['time'], 'latency': 0., 'exposure': 0., 'pending_rows': 0, **exact,
           'exactness_scope': 'conditional_on_round_count' if context['policy'] == 'utility_stop' else 'unconditional',
           'shards_included': len(fed.included()), 'included_shards': json.dumps(fed.included()),
           'phase1_rounds': np.nan, 'fallback_rounds': 0, 'condition_met': np.nan,
           **cumulative, **{f'delta_{k}': 0 for k in cumulative}, **(delta or {}), **evaluate(fed, data, rule)}
    if result is not None:
        row.update(phase1_rounds=result.details.get('phase1_rounds', np.nan),
                   fallback_rounds=result.details.get('fallback_rounds', 0),
                   condition_met=result.details.get('condition_met', np.nan))
    row.update(extra)
    return row


def run_seed(data, parts, assignment, requests, config, seed, family, rule, policies=POLICIES,
             reference_steps=(5, 10, 15, 20), measure_payload=True):
    """One (family, seed) chain of every policy and the single-model reference. Returns (steps, exactness, info)."""
    S, K = len(assignment), len(requests)
    if requests[-1]['step'] not in reference_steps:
        raise ValueError('reference_steps must include the final request')
    base = ShardedUnlearner(data['train'], data['validation'], parts, assignment, seed, 'shard_full', config,
                            measure_payload=measure_payload)
    fitted = base.fit()
    reproduced = base.verify_bit_exact()
    if not reproduced['bit_exact']:
        raise RuntimeError(f'{family} seed {seed}: the initial ensemble is not reproducible')
    rows, checks, final_full = [], [], None
    for policy in policies:
        fed = base.fork(policy if policy in ('shard_full', 'shard_fixed', 'utility_stop') else 'shard_full')
        alive = np.ones(len(data['train']['y']), bool)
        cumulative = _zero_cost()
        context = {'family': family, 'S': S, 'model_shards': S, 'seed': seed, 'policy': policy}
        if policy.startswith('batch_full_'):
            W = int(policy.rsplit('_', 1)[1])
            groups = {}
            for req, processed in zip(requests, batch_windows([r['time'] for r in requests], W)):
                groups.setdefault(processed, []).append(req)
            for processed, group in groups.items():
                pending_rows, exposure = 0, 0.
                for req in group:     # the served model is still the one before this window's batch
                    alive[req['f']] = False
                    pending_rows += req['rows']
                    latency = processed - req['time']
                    exposure += req['rows']*latency
                    rows.append(make_row(fed, data, rule, context, req, 'request', cumulative,
                                         processed_at=processed, latency=latency, exposure=req['rows']*latency,
                                         pending_rows=pending_rows, exact=np.nan, structure_ok=np.nan))
                result = fed.unlearn_batch([ForgetRequest(r['client'], r['f']) for r in group])
                delta = _charge(cumulative, result)
                end = {'step': group[-1]['step'], 'time': processed, 'rows': pending_rows}
                rows.append(make_row(fed, data, rule, context, end, 'batch_end', cumulative, delta, result,
                                     exposure=exposure, batch_size=len(group)))
        else:
            for req in requests:
                alive[req['f']] = False
                result = None if policy == 'none' else fed.unlearn(ForgetRequest(req['client'], req['f']))
                delta = {} if result is None else _charge(cumulative, result)
                rows.append(make_row(fed, data, rule, context, req, 'request', cumulative, delta, result,
                                     pending_rows=int((~alive).sum()) if policy == 'none' else 0))
        if policy != 'none':
            verified = fed.verify_bit_exact()
            checks.append({**context, 'bit_exact': verified['bit_exact'], 'shards_checked': verified['shards_checked'],
                           'included_equals_active': verified['included_equals_active'],
                           'structure_ok_end': verified['structure_ok'], 'exact': verified['exact'],
                           'exactness_scope': 'conditional_on_round_count' if policy == 'utility_stop' else 'unconditional',
                           'batch_matches_shard_full': weights_equal(fed, final_full)
                           if policy.startswith('batch_full_') and final_full is not None else np.nan})
        if policy == 'shard_full':
            final_full = fed
    alive = np.ones(len(data['train']['y']), bool)
    cumulative = _zero_cost()
    for req in requests:
        alive[req['f']] = False
        if req['step'] not in reference_steps:
            continue
        single, out = _reference(data, parts, alive, seed, config, measure_payload)
        delta = _charge(cumulative, out)
        context = {'family': family, 'S': S, 'model_shards': 1, 'seed': seed, 'policy': 'full_retrain_single'}
        rows.append(make_row(single, data, rule, context, req, 'reference', cumulative, delta))
    info = {'seed': seed, 'reproducible': reproduced['bit_exact'], 'per_shard': reproduced['per_shard'],
            'base_fit_cost': fitted['cost'], 'requests': K}
    return rows, checks, info


def check_lock(out, cfg, hashes, content=None):
    lock = json.loads((out/'protocol_lock.json').read_text(encoding='utf-8'))
    if lock['config'] != cfg or lock['source_sha256_lf'] != hashes:
        changed = sorted(k for k in set(hashes) | set(lock['source_sha256_lf'])
                         if hashes.get(k) != lock['source_sha256_lf'].get(k))
        raise ValueError(f'config/source differs from the frozen run: {changed or "config"}')
    if content is not None and lock['data_content_sha256'] != content:
        raise ValueError('data content differs from the frozen run')
    return lock


def paired_stream(cfg, family, requests, assignment):
    """Stop unless the rebuilt stream equals the v3 stream of S = cfg['shards'], request for request."""
    path = ROOT/cfg['paired_run']/f'stream_{family}'/'stream.json'
    old = json.loads(path.read_text(encoding='utf-8'))
    key = str(cfg['shards'])
    if old['assignments'][key] != assignment or old['stream_config'] != STREAM:
        raise ValueError(f'{family}: assignment or stream config differs from {path}')
    ref = old['streams'][key]
    bad = [i for i, (a, b) in enumerate(zip(requests, ref)) if any(a[k] != b[k] for k in STREAM_KEYS)]
    if len(ref) != len(requests) or bad:
        raise ValueError(f'{family}: rebuilt stream differs from {path} at requests {bad}')


def run_family(out, cfg, family, hashes):
    data, _ = load_data(cfg)
    check_lock(out, cfg, hashes, data_content_sha256(data))
    process = prefer_performance()
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    parts = partition(data['train']['y'], PARTITION['seed'], PARTITION['alpha'], PARTITION['clients'])
    if [len(p) for p in parts] != EXPECTED_CLIENT_ROWS:
        raise ValueError('client row counts differ from the frozen partition')
    assignment = assign(cfg['shards'], len(parts))
    requests = materialize_stream(family, parts, assignment, data['train'], STREAM)
    paired_stream(cfg, family, requests, assignment)
    tcfg = train_config(cfg)
    config = ShardConfig.from_train_config(tcfg, min_clients_design=4, merge_below=3)
    directory = out/f'stream_{family}'
    (directory/'seeds').mkdir(parents=True, exist_ok=True)
    write_json(directory/'stream.json', {'family': family, 'stream_config': STREAM, 'assignment': assignment,
                                         'client_rows': [len(p) for p in parts],
                                         'requests': [{k: v for k, v in r.items() if k != 'f'} for r in requests]})
    record = {'family': family, 'train_config': tcfg, 'component_config': config.to_json(), 'process': process,
              'backend_warmup_seconds': warm_up(data['train']['X'].shape[1], config),
              'started_local': time.strftime('%Y-%m-%dT%H:%M:%S'), 'pid': os.getpid()}
    write_json(directory/'run.json', record)
    for seed in cfg['seeds']:
        done = directory/'seeds'/str(seed)
        if (done/'complete.json').exists():
            continue
        tick = time.perf_counter()
        rows, checks, info = run_seed(data, parts, assignment, requests, config, seed, family, cfg['threshold_rule'],
                                      tuple(cfg['policies']), tuple(cfg['reference_steps']), cfg['measure_payload'])
        tmp = directory/'seeds'/f'{seed}.partial'
        tmp.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(tmp/'steps.csv', index=False)
        pd.DataFrame(checks).to_csv(tmp/'exactness.csv', index=False)
        write_json(tmp/'complete.json', {**info, 'seconds': time.perf_counter()-tick})
        os.replace(tmp, done)
        print(json.dumps(dict(family=family, seed=seed, minutes=round((time.perf_counter()-tick)/60, 1))), flush=True)
    steps = pd.concat([pd.read_csv(directory/'seeds'/str(s)/'steps.csv') for s in cfg['seeds']], ignore_index=True)
    exact = pd.concat([pd.read_csv(directory/'seeds'/str(s)/'exactness.csv') for s in cfg['seeds']], ignore_index=True)
    steps.to_csv(directory/'steps.csv', index=False)
    exact.to_csv(directory/'exactness.csv', index=False)
    write_json(directory/'run.json', {**record, 'completed': True, 'ended_local': time.strftime('%Y-%m-%dT%H:%M:%S')})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/fu_v3_log1p.json')
    parser.add_argument('--plan', type=Path, default=ROOT/'docs/fu_v3_log1p_plan.md')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--family', choices=FAMILIES, help=argparse.SUPPRESS)    # child process of the driver
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if set(cfg['policies']) - set(POLICIES) or set(cfg['families']) - set(FAMILIES):
        raise ValueError('unknown policy or family in config')
    if cfg['seeds'] != sorted(set(cfg['seeds'])):
        raise ValueError('seeds must be distinct and sorted')
    hashes = source_hashes(args.config, args.plan)
    out = args.output.resolve()
    if args.family:
        run_family(out, cfg, args.family, hashes)
        return 0
    if out.exists():
        if not args.resume:
            raise FileExistsError(out)
        check_lock(out, cfg, hashes)
    data, manifest = load_data(cfg)
    content = data_content_sha256(data)
    if not out.exists():
        out.mkdir(parents=True)
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        write_json(out/'protocol_lock.json', dict(
            config=cfg, source_sha256_lf=hashes, data_content_sha256=content,
            data_splits=['train', 'validation', 'calibration'], data_artifacts_sha256=manifest['artifacts_sha256'],
            git_head=commit, frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            machine=dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
                         numpy=np.__version__, cpu_count=os.cpu_count())))
    check_lock(out, cfg, hashes, content)
    del data
    started = time.strftime('%Y-%m-%dT%H:%M:%S')
    children = {}
    for family in cfg['families']:
        log = open(out/f'stream_{family}.log', 'a', encoding='utf-8')
        cmd = [sys.executable, str(Path(__file__).resolve()), str(out), '--config', str(args.config.resolve()),
               '--plan', str(args.plan.resolve()), '--family', family]
        children[family] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT), log)
    write_json(out/'driver.json', dict(pid=os.getpid(), children={f: p.pid for f, (p, _) in children.items()},
                                       started_local=started))
    codes = {}
    for family, (proc, log) in children.items():
        codes[family] = proc.wait()
        log.close()
    if any(codes.values()):
        raise RuntimeError(f'family processes failed: {codes}; see stream_<family>.log')
    from scripts.fu_v3_log1p.make_tables import main as make_tables
    make_tables([str(out)])
    write_json(out/'complete.json', dict(families=cfg['families'], seeds=cfg['seeds'],
                                         source_hashes_unchanged=source_hashes(args.config, args.plan) == hashes,
                                         started_local=started, ended_local=time.strftime('%Y-%m-%dT%H:%M:%S')))
    return 0


if __name__ == '__main__':
    with keep_awake():
        raise SystemExit(main())
