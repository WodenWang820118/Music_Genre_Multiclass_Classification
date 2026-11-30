"""Round 33: Final lightweight closing — blend calibration, TabPFN v2 (n_estimators=4), and final audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
import tabm
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
import torch
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import file_sha256
import round24 as R24
import round27 as R27
import round30 as R30
import round31 as R31
import round32 as R32

warnings.filterwarnings('ignore')

PREREG = ROOT / 'docs/preregistration_round33.md'
RESULT = OUT / 'round33_results.json'
HIST_R32 = OUT / 'round32_results.json'
R32_CACHE = OUT / 'cache' / 'round32_gpu'
R33_CACHE = OUT / 'cache' / 'round33_gpu'

BASE_ORDER = ('pure_lr_yj_bal', 'pure_xgb_bal', 'pure_tabpfn_bal', 'pure_tabm_bal')
N_CLASSES = len(R24.CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(R24.CLASSES)}


def log_softmax_np(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(np.clip(e.sum(axis=1, keepdims=True), 1e-12, None))


def combine_equal_lp(lps_list: list[np.ndarray]) -> np.ndarray:
    return np.mean(lps_list, axis=0)


def combine_prob_avg(lps_list: list[np.ndarray]) -> np.ndarray:
    probs = [np.exp(log_softmax_np(lp)) for lp in lps_list]
    avg = np.mean(probs, axis=0)
    return np.log(np.clip(avg, 1e-12, 1.0))


def combine_zscore_lp(lps_list: list[np.ndarray]) -> np.ndarray:
    normed = []
    for lp in lps_list:
        mu = lp.mean(axis=1, keepdims=True)
        sd = np.maximum(lp.std(axis=1, keepdims=True), 1e-6)
        normed.append((lp - mu) / sd)
    return log_softmax_np(np.mean(normed, axis=0))


def apply_temp_simplex(lps_list: list[np.ndarray], temps: np.ndarray, weights: np.ndarray) -> np.ndarray:
    comb = np.zeros_like(lps_list[0], dtype=np.float64)
    for lp, t, w in zip(lps_list, temps, weights):
        comb += float(w) * (lp.astype(np.float64) / float(t))
    return log_softmax_np(comb)


def fit_temp_simplex_params(
    lps_va: list[np.ndarray], y_va: np.ndarray, lam_t: float = 0.05, lam_w: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 4 temperatures + 4 simplex weights via L2-regularized class-balanced NLL."""
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_va], dtype=np.int64)
    sw = R31.pure_class_balanced_weights(y_va)
    sw = sw / sw.sum()
    n_m = len(lps_va)
    lps64 = [lp.astype(np.float64) for lp in lps_va]
    rows = np.arange(len(y_idx))

    def loss(params: np.ndarray) -> float:
        log_t = np.clip(params[:n_m], -1.5, 1.5)
        u = params[n_m:]
        u = u - u.max()
        w = np.exp(u)
        w = w / w.sum()
        temps = np.exp(log_t)
        comb = np.zeros_like(lps64[0])
        for m in range(n_m):
            comb += w[m] * (lps64[m] / temps[m])
        lsm = log_softmax_np(comb)
        nll = -float(np.sum(sw * lsm[rows, y_idx]))
        reg = lam_t * float(np.sum(log_t ** 2)) + lam_w * float(np.sum((w - 1.0 / n_m) ** 2))
        return nll + reg

    x0 = np.zeros(2 * n_m, dtype=np.float64)
    bounds = [(-1.5, 1.5)] * n_m + [(-4.0, 4.0)] * n_m
    res = minimize(loss, x0, method='L-BFGS-B', bounds=bounds)
    log_t = np.clip(res.x[:n_m], -1.5, 1.5)
    u = res.x[n_m:]
    u = u - u.max()
    w = np.exp(u)
    w = w / w.sum()
    return np.exp(log_t), w


def fit_inner_temp_simplex(tr_pure: pd.DataFrame, seed: int, device: str, max_epochs: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """100% leak-free inner 15% StratifiedShuffleSplit inside outer tr_pure (zero group column)."""
    if 'group' in tr_pure.columns:
        raise ValueError('group column must not exist in tr_pure')
    y_tr = tr_pure['genre'].to_numpy()
    test_size = max(0.15, (N_CLASSES * 2) / len(y_tr)) if len(y_tr) < 200 else 0.15
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + 777)
    itr, iva = next(sss.split(np.zeros(len(y_tr)), y_tr))
    base_va = R32.fit_predict_all_base(
        tr_pure.iloc[itr], tr_pure.iloc[iva], seed=seed + 1000, device=device, max_epochs=max_epochs
    )
    lps_va = [base_va[b] for b in BASE_ORDER]
    return fit_temp_simplex_params(lps_va, y_tr[iva])


def fit_predict_tabpfn_e4(tr_pure: pd.DataFrame, te_pure: pd.DataFrame, seed: int, device: str) -> np.ndarray:
    """TabPFN v2 with n_estimators=4 on the exact 157-dim pure dense features."""
    y_tr, _, _, _, _, X_tr, X_te = R32.build_pure_dense_features(tr_pure, te_pure, seed=seed)
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=4,
        random_state=seed,
        balance_probabilities=True,
    )
    clf.fit(X_tr, y_idx)
    if list(clf.classes_) != list(range(N_CLASSES)):
        raise ValueError(f'TabPFN e4 classes mismatch: {clf.classes_}')
    chunks = [clf.predict_proba(X_te[i:i + 512]) for i in range(0, len(X_te), 512)]
    probs = np.clip(np.vstack(chunks), 1e-12, 1.0)
    del clf
    if device == 'cuda':
        torch.cuda.empty_cache()
    return np.log(probs)


def paired_cv_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray, cand_names: list[str]) -> dict:
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_cands = len(cand_names)

    pop = np.zeros((n_artists, N_CLASSES), dtype=np.int64)
    np.add.at(pop, (artist, genre), 1)
    diffs = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, N_CLASSES, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), diffs)

    bacc_pt = (grouped.sum(axis=0) / pop.sum(axis=0)[:, None]).mean(axis=0)
    acc_pt = diffs.mean(axis=0)

    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(100):
        draws = rng.integers(n_artists, size=(256, n_artists))
        w = np.bincount(
            (draws + n_artists * np.arange(len(draws))[:, None]).ravel(),
            minlength=len(draws) * n_artists,
        ).reshape(len(draws), n_artists)
        by_c = w @ pop
        valid = (by_c > 0).all(axis=1)
        by_c = by_c[valid]
        gains = (w[valid] @ grouped.reshape(n_artists, -1)).reshape(-1, N_CLASSES, n_cands)
        samples.append(np.stack(((gains / by_c[:, :, None]).mean(axis=1),
                                 gains.sum(axis=1) / by_c.sum(axis=1)[:, None]), axis=-1))
        kept += len(by_c)
        if kept >= 10000:
            break
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail = 0.05 / (2 * n_cands * 2)  # K candidates x 2 metrics -> 1 - 0.05/(2K)
    qbonf = np.quantile(boot, [tail, 1.0 - tail], axis=0)
    out = {}
    for idx, name in enumerate(cand_names):
        out[name] = {
            'song_bacc': {'delta': float(bacc_pt[idx]),
                          'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                          'ci_bonf': [float(qbonf[0, idx, 0]), float(qbonf[1, idx, 0])]},
            'song_acc': {'delta': float(acc_pt[idx]),
                         'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                         'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])]},
        }
    return out


def eval_decisions(per_repeat: dict, summary: dict, comp: dict, anchor: str, cands: list[str]) -> dict:
    decisions = {}
    for name in cands:
        bacc_wins = sum(per_repeat[name][r]['song_bacc'] > per_repeat[anchor][r]['song_bacc'] for r in range(len(REPEATS)))
        acc_wins = sum(per_repeat[name][r]['song_acc'] > per_repeat[anchor][r]['song_acc'] for r in range(len(REPEATS)))
        f1_delta = summary[name]['song_macro_f1'] - summary[anchor]['song_macro_f1']
        b_ci = comp[name]['song_bacc']['ci_bonf']
        a_ci = comp[name]['song_acc']['ci_bonf']
        b_d = comp[name]['song_bacc']['delta']
        a_d = comp[name]['song_acc']['delta']
        gate1 = (bacc_wins == 5) and (b_ci[0] > 0.0)
        gate2 = (b_d >= 0.0) and (a_d >= 0.0) and (bacc_wins >= 4 or acc_wins >= 4) and ((b_ci[0] > 0.0) or (a_ci[0] > 0.0))
        passed = bool((gate1 or gate2) and (f1_delta >= 0.0))
        decisions[name] = {
            'bacc_repeat_wins': int(bacc_wins),
            'acc_repeat_wins': int(acc_wins),
            'macro_f1_delta': float(f1_delta),
            'passed_gate': passed,
        }
    return decisions


def selftest():
    device = R32.get_device()
    rng = np.random.default_rng(11)
    rows = []
    for c in R24.CLASSES:
        for i in range(12):
            row = {'genre': c, 'tags': f'{c.replace(" ", "_")}, shared, w_{i % 4}', 'duration': 185.0 + i * 6.0}
            for k in range(1, 149):
                row[f'vect_{k}'] = float(rng.normal())
            rows.append(row)
    df = pd.DataFrame(rows)
    assert 'group' not in df.columns
    temps, weights = fit_inner_temp_simplex(df, seed=0, device=device, max_epochs=6)
    assert temps.shape == (4,) and (temps > 0).all()
    assert weights.shape == (4,) and np.isclose(weights.sum(), 1.0) and (weights > 0).all()
    lp_e4 = fit_predict_tabpfn_e4(df, df.iloc[:16], seed=0, device=device)
    assert lp_e4.shape == (16, N_CLASSES) and np.isfinite(lp_e4).all()
    lps = [lp_e4] * 4
    for fn_out in (combine_prob_avg(lps), combine_zscore_lp(lps), apply_temp_simplex(lps, temps, weights)):
        assert fn_out.shape == (16, N_CLASSES) and np.isfinite(fn_out).all()
    print(f'Round 33 selftest passed on {device} (temps={np.round(temps, 2)}, w={np.round(weights, 2)})', flush=True)


def run_all(stage: str):
    started = time.monotonic()
    device = R32.get_device()
    if device != 'cuda':
        raise RuntimeError('CUDA GPU is required for Round 33')
    R33_CACHE.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f'Round 33 [{stage}] starting on {gpu_name}...', flush=True)

    train_df, valid_df, test_df = R30.load_splits()
    tv_df = pd.concat([train_df, valid_df], ignore_index=True)
    no_group_cols = ['trackID', 'tags', 'duration', 'genre', *VECT]
    train_pure = train_df[no_group_cols].copy()
    tv_pure = tv_df[no_group_cols].copy()
    test_pure = test_df[no_group_cols].copy()
    y_tv = tv_df['genre'].to_numpy()
    g_tv = tv_df['group'].to_numpy()

    # Load Round 32 base OOF caches
    r32_cv = []
    for r in REPEATS:
        z = np.load(R32_CACHE / f'cv_repeat_{r}.npz')
        r32_cv.append({b: z[b].astype(np.float64) for b in BASE_ORDER})
    r32_test_tr = {b: np.load(R32_CACHE / 'test_train_only.npz')[b].astype(np.float64) for b in BASE_ORDER}
    r32_test_tv = {b: np.load(R32_CACHE / 'test_train_valid.npz')[b].astype(np.float64) for b in BASE_ORDER}
    r32_ext = {b: np.load(R32_CACHE / 'ext_tagtraum.npz')[b].astype(np.float64) for b in BASE_ORDER}

    # --- Stage A: Fit/load leak-free inner temp+simplex calibration params for all 25 CV folds + train + tv ---
    cal_cv_temps = []
    cal_cv_weights = []
    for r in REPEATS:
        cpath = R33_CACHE / f'stage_a_cal_repeat_{r}.npz'
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=r, n_splits=5)
        if cpath.exists():
            z = np.load(cpath)
            cal_cv_temps.append(z['temps'])
            cal_cv_weights.append(z['weights'])
            print(f'[{(time.monotonic() - started)/60:5.1f}m] Loaded cached Stage A cal repeat {r + 1}/5', flush=True)
        else:
            t_arr = np.zeros((5, 4), dtype=np.float64)
            w_arr = np.zeros((5, 4), dtype=np.float64)
            for fold_idx, (tr, te) in enumerate(folds):
                ft0 = time.monotonic()
                ts, ws = fit_inner_temp_simplex(tv_pure.iloc[tr], seed=r * 10 + fold_idx, device=device)
                t_arr[fold_idx] = ts
                w_arr[fold_idx] = ws
                print(
                    f'  [{(time.monotonic() - started)/60:5.1f}m] StageA R{r+1}F{fold_idx+1}/5 '
                    f'({time.monotonic()-ft0:.1f}s) T={np.round(ts,2)} w={np.round(ws,2)}',
                    flush=True,
                )
            np.savez(cpath, temps=t_arr, weights=w_arr)
            cal_cv_temps.append(t_arr)
            cal_cv_weights.append(w_arr)

    cal_tr_path = R33_CACHE / 'stage_a_cal_train_only.npz'
    if cal_tr_path.exists():
        z = np.load(cal_tr_path)
        cal_tr_t, cal_tr_w = z['temps'], z['weights']
    else:
        cal_tr_t, cal_tr_w = fit_inner_temp_simplex(train_pure, seed=0, device=device)
        np.savez(cal_tr_path, temps=cal_tr_t, weights=cal_tr_w)

    cal_tv_path = R33_CACHE / 'stage_a_cal_train_valid.npz'
    if cal_tv_path.exists():
        z = np.load(cal_tv_path)
        cal_tv_t, cal_tv_w = z['temps'], z['weights']
    else:
        cal_tv_t, cal_tv_w = fit_inner_temp_simplex(tv_pure, seed=0, device=device)
        np.savez(cal_tv_path, temps=cal_tv_t, weights=cal_tv_w)

    print(
        f'[{(time.monotonic() - started)/60:5.1f}m] Stage A calibration complete. '
        f'Mean CV T={np.round(np.mean(cal_cv_temps, axis=(0,1)), 3)}, '
        f'Mean CV w={np.round(np.mean(cal_cv_weights, axis=(0,1)), 3)}',
        flush=True,
    )

    # Evaluate Stage A alone first to check if any Stage A candidate passes gate (for conditional e4_bestA)
    stage_a_names = ['blend_all4_gpu', 'blend_all4_prob_avg', 'blend_all4_zscore_lp', 'blend_all4_temp_simplex']
    sa_per_repeat = {n: [] for n in stage_a_names}
    sa_correct = []
    for r in REPEATS:
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=r, n_splits=5)
        lps_r = [r32_cv[r][b] for b in BASE_ORDER]
        lp_cal = np.zeros_like(lps_r[0])
        for fold_idx, (_, te) in enumerate(folds):
            lp_cal[te] = apply_temp_simplex([m[te] for m in lps_r], cal_cv_temps[r][fold_idx], cal_cv_weights[r][fold_idx])
        comb_a = {
            'blend_all4_gpu': combine_equal_lp(lps_r),
            'blend_all4_prob_avg': combine_prob_avg(lps_r),
            'blend_all4_zscore_lp': combine_zscore_lp(lps_r),
            'blend_all4_temp_simplex': lp_cal,
        }
        preds = np.stack([comb_a[n].argmax(1) for n in stage_a_names], axis=1)
        pooled = np.full_like(preds, -1)
        for _, te in folds:
            for idx, n in enumerate(stage_a_names):
                pooled[te, idx] = R11.merged_pred(comb_a[n][te], g_tv[te])
        for idx, n in enumerate(stage_a_names):
            pl = R24.CLASSES[preds[:, idx]]
            ml = R24.CLASSES[pooled[:, idx]]
            sa_per_repeat[n].append({
                'repeat': r,
                'song_bacc': float(balanced_accuracy_score(y_tv, pl)),
                'song_acc': float(accuracy_score(y_tv, pl)),
                'song_macro_f1': float(f1_score(y_tv, pl, average='macro')),
                'merged_acc': float(accuracy_score(y_tv, ml)),
                'merged_bacc': float(balanced_accuracy_score(y_tv, ml)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y_tv, pl, g_tv),
            })
        sa_correct.append((R24.CLASSES[preds] == y_tv[:, None]).astype(float))

    sa_summary = {n: {m: float(np.mean([x[m] for x in sa_per_repeat[n]])) for m in R24.METRICS} for n in stage_a_names}
    sa_comp = paired_cv_bootstrap(y_tv, g_tv, np.mean(sa_correct, axis=0), stage_a_names[1:])
    sa_dec = eval_decisions(sa_per_repeat, sa_summary, sa_comp, 'blend_all4_gpu', stage_a_names[1:])
    print('=== Stage A Quick Summary (vs blend_all4_gpu) ===', flush=True)
    for n in stage_a_names:
        s = sa_summary[n]
        extra = ''
        if n != 'blend_all4_gpu':
            b, a, d = sa_comp[n]['song_bacc'], sa_comp[n]['song_acc'], sa_dec[n]
            extra = (f' | dbacc={b["delta"]:+.2%} bonf=[{b["ci_bonf"][0]:+.2%},{b["ci_bonf"][1]:+.2%}] '
                     f'dacc={a["delta"]:+.2%} PASS={d["passed_gate"]}')
        print(f'  {n:25s}: bacc={s["song_bacc"]:.2%} acc={s["song_acc"]:.2%} f1={s["song_macro_f1"]:.2%}{extra}', flush=True)

    passed_a = [n for n in stage_a_names[1:] if sa_dec[n]['passed_gate']]
    best_a = max(passed_a, key=lambda n: (sa_summary[n]['song_bacc'], sa_summary[n]['song_acc'])) if passed_a else None
    print(f'Stage A passed={passed_a}, best_a={best_a}', flush=True)
    if stage == 'stage_a':
        return

    if RESULT.exists():
        raise SystemExit('Round 33 already has results')

    # --- Stage B: TabPFN v2 n_estimators=4 on GPU (reusing LR / XGB / TabM from Round 32 cache) ---
    pfn_e4_cv = []
    for r in REPEATS:
        epath = R33_CACHE / f'pfn_e4_repeat_{r}.npz'
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=r, n_splits=5)
        if epath.exists():
            pfn_e4_cv.append(np.load(epath)['pure_tabpfn_e4_bal'].astype(np.float64))
            print(f'[{(time.monotonic() - started)/60:5.1f}m] Loaded cached TabPFN e4 repeat {r + 1}/5', flush=True)
        else:
            oof_e4 = np.full((len(tv_df), N_CLASSES), np.nan, dtype=np.float32)
            for fold_idx, (tr, te) in enumerate(folds):
                ft0 = time.monotonic()
                lp = fit_predict_tabpfn_e4(tv_pure.iloc[tr], tv_pure.iloc[te], seed=r * 10 + fold_idx, device=device)
                oof_e4[te] = lp.astype(np.float32)
                print(
                    f'  [{(time.monotonic() - started)/60:5.1f}m] StageB TabPFN-e4 R{r+1}F{fold_idx+1}/5 done in {time.monotonic()-ft0:.1f}s',
                    flush=True,
                )
            if not np.isfinite(oof_e4).all():
                raise ValueError(f'non-finite TabPFN e4 OOF repeat {r}')
            np.savez(epath, pure_tabpfn_e4_bal=oof_e4)
            pfn_e4_cv.append(oof_e4.astype(np.float64))

    # Part B & C TabPFN e4 fits
    def cached_e4(tag: str, fit_df: pd.DataFrame, pred_df: pd.DataFrame) -> np.ndarray:
        p = R33_CACHE / f'pfn_e4_{tag}.npz'
        if p.exists():
            return np.load(p)['pure_tabpfn_e4_bal'].astype(np.float64)
        t0 = time.monotonic()
        lp = fit_predict_tabpfn_e4(fit_df, pred_df, seed=0, device=device)
        np.savez(p, pure_tabpfn_e4_bal=lp.astype(np.float32))
        print(f'[{(time.monotonic() - started)/60:5.1f}m] TabPFN-e4 {tag} done in {time.monotonic()-t0:.1f}s', flush=True)
        return lp.astype(np.float64)

    pfn_e4_test_tr = cached_e4('test_train_only', train_pure, test_pure)
    pfn_e4_test_tv = cached_e4('test_train_valid', tv_pure, test_pure)

    r22_f = pd.read_csv(R27.R22_FEATS)
    r22_l = pd.read_csv(R27.R22_LABELS)
    r22_f['tags'] = r22_f['tags'].fillna('')
    r22_pure = r22_f[['trackID', 'tags', 'duration', *VECT]].copy()
    y22 = r22_l['genre'].to_numpy()
    g22 = r22_f['group'].to_numpy()
    pfn_e4_ext = cached_e4('ext_tagtraum', train_pure, r22_pure)

    # Assemble full candidate list (Stage A + Stage B + conditional bestA on e4)
    all_models = [
        'blend_all4_gpu',
        'blend_all4_prob_avg',
        'blend_all4_zscore_lp',
        'blend_all4_temp_simplex',
        'pure_tabpfn_e4_bal',
        'blend_lr_xgb_tabpfn_e4',
        'blend_all4_gpu_e4',
    ]
    if best_a is not None:
        all_models.append('blend_all4_gpu_e4_bestA')

    def build_dict(base_e1: dict, pfn_e4: np.ndarray, lp_cal_e1: np.ndarray, lp_cal_e4: np.ndarray | None) -> dict:
        lr, xg, pf1, tm = [base_e1[b] for b in BASE_ORDER]
        lps_e1 = [lr, xg, pf1, tm]
        lps_e4 = [lr, xg, pfn_e4, tm]
        d = {
            'blend_all4_gpu': combine_equal_lp(lps_e1),
            'blend_all4_prob_avg': combine_prob_avg(lps_e1),
            'blend_all4_zscore_lp': combine_zscore_lp(lps_e1),
            'blend_all4_temp_simplex': lp_cal_e1,
            'pure_tabpfn_e4_bal': pfn_e4,
            'blend_lr_xgb_tabpfn_e4': (lr + xg + pfn_e4) / 3.0,
            'blend_all4_gpu_e4': combine_equal_lp(lps_e4),
        }
        if best_a is not None:
            if best_a == 'blend_all4_prob_avg':
                d['blend_all4_gpu_e4_bestA'] = combine_prob_avg(lps_e4)
            elif best_a == 'blend_all4_zscore_lp':
                d['blend_all4_gpu_e4_bestA'] = combine_zscore_lp(lps_e4)
            elif best_a == 'blend_all4_temp_simplex':
                assert lp_cal_e4 is not None
                d['blend_all4_gpu_e4_bestA'] = lp_cal_e4
        return d

    # Full Part A evaluation across all_models (unified family-wise Bonferroni!)
    per_repeat = {n: [] for n in all_models}
    per_genre_rec = {n: [] for n in all_models}
    all_correct = []
    for r in REPEATS:
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=r, n_splits=5)
        lps_e1 = [r32_cv[r][b] for b in BASE_ORDER]
        lps_e4 = [r32_cv[r]['pure_lr_yj_bal'], r32_cv[r]['pure_xgb_bal'], pfn_e4_cv[r], r32_cv[r]['pure_tabm_bal']]
        lp_cal_e1 = np.zeros_like(lps_e1[0])
        lp_cal_e4 = np.zeros_like(lps_e1[0])
        for fold_idx, (_, te) in enumerate(folds):
            lp_cal_e1[te] = apply_temp_simplex([m[te] for m in lps_e1], cal_cv_temps[r][fold_idx], cal_cv_weights[r][fold_idx])
            lp_cal_e4[te] = apply_temp_simplex([m[te] for m in lps_e4], cal_cv_temps[r][fold_idx], cal_cv_weights[r][fold_idx])
        comb = build_dict(r32_cv[r], pfn_e4_cv[r], lp_cal_e1, lp_cal_e4)
        preds = np.stack([comb[n].argmax(1) for n in all_models], axis=1)
        pooled = np.full_like(preds, -1)
        for _, te in folds:
            for idx, n in enumerate(all_models):
                pooled[te, idx] = R11.merged_pred(comb[n][te], g_tv[te])
        for idx, n in enumerate(all_models):
            pl = R24.CLASSES[preds[:, idx]]
            ml = R24.CLASSES[pooled[:, idx]]
            per_repeat[n].append({
                'repeat': r,
                'song_bacc': float(balanced_accuracy_score(y_tv, pl)),
                'song_acc': float(accuracy_score(y_tv, pl)),
                'song_macro_f1': float(f1_score(y_tv, pl, average='macro')),
                'merged_acc': float(accuracy_score(y_tv, ml)),
                'merged_bacc': float(balanced_accuracy_score(y_tv, ml)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y_tv, pl, g_tv),
            })
            rec = recall_score(y_tv, pl, labels=R24.CLASSES, average=None)
            per_genre_rec[n].append({c: float(v) for c, v in zip(R24.CLASSES, rec)})
        all_correct.append((R24.CLASSES[preds] == y_tv[:, None]).astype(float))

    cv_summary = {}
    for n in all_models:
        cv_summary[n] = {m: float(np.mean([x[m] for x in per_repeat[n]])) for m in R24.METRICS}
        cv_summary[n]['recall'] = {c: float(np.mean([x[c] for x in per_genre_rec[n]])) for c in R24.CLASSES}

    cv_comp = paired_cv_bootstrap(y_tv, g_tv, np.mean(all_correct, axis=0), all_models[1:])
    cv_dec = eval_decisions(per_repeat, cv_summary, cv_comp, 'blend_all4_gpu', all_models[1:])

    hist32 = json.loads(HIST_R32.read_text(encoding='utf-8'))
    r32_anchor = hist32['part_a_train_valid_522_cv_pure_gpu']['summary']['blend_all4_gpu']
    anchor_diff = abs(cv_summary['blend_all4_gpu']['song_bacc'] - r32_anchor['song_bacc'])
    print(f'Anchor check vs Round 32 blend_all4_gpu: |delta_bacc| = {anchor_diff:.6f}', flush=True)

    # Also store per-genre recall of Round 31 pure_blend_bal from cache for Figure 4!
    pb_recs = []
    for r in REPEATS:
        lp_pb = 0.5 * (r32_cv[r]['pure_lr_yj_bal'] + r32_cv[r]['pure_xgb_bal'])
        pl = R24.CLASSES[lp_pb.argmax(1)]
        rec = recall_score(y_tv, pl, labels=R24.CLASSES, average=None)
        pb_recs.append({c: float(v) for c, v in zip(R24.CLASSES, rec)})
    r31_pb_recall = {c: float(np.mean([x[c] for x in pb_recs])) for c in R24.CLASSES}

    # Part B: Original data/test
    r6 = json.loads(R30.R6B_RESULTS.read_text(encoding='utf-8'))
    c6_pred = R24.CLASSES[np.asarray(r6['per_song']['N1']['test'], dtype=np.int64)]
    y_te = test_df['genre'].to_numpy()
    g_te = test_df['group'].to_numpy()
    c6_corr = (c6_pred == y_te).astype(float)
    seen_tr = test_df['group'].isin(set(train_df['group'])).to_numpy()
    seen_tv = test_df['group'].isin(set(tv_df['group'])).to_numpy()

    def eval_test(base_e1: dict, pfn_e4: np.ndarray, t_cal: np.ndarray, w_cal: np.ndarray, seen_mask: np.ndarray) -> dict:
        lps_e1 = [base_e1[b] for b in BASE_ORDER]
        lps_e4 = [base_e1['pure_lr_yj_bal'], base_e1['pure_xgb_bal'], pfn_e4, base_e1['pure_tabm_bal']]
        lp_cal_e1 = apply_temp_simplex(lps_e1, t_cal, w_cal)
        lp_cal_e4 = apply_temp_simplex(lps_e4, t_cal, w_cal)
        comb = build_dict(base_e1, pfn_e4, lp_cal_e1, lp_cal_e4)
        anc_corr = (R24.CLASSES[comb['blend_all4_gpu'].argmax(1)] == y_te).astype(float)
        res = {}
        for n in all_models:
            lp = comb[n]
            pred = R24.CLASSES[lp.argmax(1)]
            merged = R24.CLASSES[R11.merged_pred(lp, g_te)]
            corr = (pred == y_te).astype(float)
            res[n] = {
                'song_acc': float(accuracy_score(y_te, pred)),
                'song_bacc': float(balanced_accuracy_score(y_te, pred)),
                'song_macro_f1': float(f1_score(y_te, pred, average='macro')),
                'merged_acc': float(accuracy_score(y_te, merged)),
                'merged_bacc': float(balanced_accuracy_score(y_te, merged)),
                'seen_artists_song_acc': float(accuracy_score(y_te[seen_mask], pred[seen_mask])),
                'unseen_artists_song_acc': float(accuracy_score(y_te[~seen_mask], pred[~seen_mask])),
                'vs_c6_train_only': R30.paired_artist_bootstrap_single(y_te, g_te, c6_corr, corr),
                'vs_blend_all4_gpu': R30.paired_artist_bootstrap_single(y_te, g_te, anc_corr, corr),
            }
        return res

    test_tr = eval_test(r32_test_tr, pfn_e4_test_tr, cal_tr_t, cal_tr_w, seen_tr)
    test_tv = eval_test(r32_test_tv, pfn_e4_test_tv, cal_tv_t, cal_tv_w, seen_tv)

    # Part C: External Tagtraum (fitted strictly on pure train)
    ext_lps_e1 = [r32_ext[b] for b in BASE_ORDER]
    ext_lps_e4 = [r32_ext['pure_lr_yj_bal'], r32_ext['pure_xgb_bal'], pfn_e4_ext, r32_ext['pure_tabm_bal']]
    ext_comb = build_dict(
        r32_ext, pfn_e4_ext,
        apply_temp_simplex(ext_lps_e1, cal_tr_t, cal_tr_w),
        apply_temp_simplex(ext_lps_e4, cal_tr_t, cal_tr_w),
    )
    ext_scores = {n: R27.eval_predictions(y22, ext_comb[n].argmax(1)) for n in all_models}
    ext_corr = {n: (R24.CLASSES[ext_comb[n].argmax(1)] == y22).astype(float) for n in all_models}
    ext_comp = R27.paired_external_bootstrap(
        y22, g22, ext_corr['blend_all4_gpu'], {n: ext_corr[n] for n in all_models[1:]}
    )

    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round6b_results.json', 'outputs/round32_results.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round27.py', 'scripts/round30.py',
        'scripts/round31.py', 'scripts/round32.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'gpu': gpu_name,
        'torch_version': torch.__version__,
        'tabpfn_version': getattr(__import__('tabpfn'), '__version__', 'unknown'),
        'tabm_version': getattr(tabm, '__version__', 'unknown'),
        'sklearn_version': sklearn.__version__,
        'xgboost_version': xgb.__version__,
        'sha256': hashes,
        'stage_a_calibration_diagnostics': {
            'base_order': list(BASE_ORDER),
            'cv_mean_temps': [float(v) for v in np.mean(cal_cv_temps, axis=(0, 1))],
            'cv_std_temps': [float(v) for v in np.std(cal_cv_temps, axis=(0, 1))],
            'cv_mean_weights': [float(v) for v in np.mean(cal_cv_weights, axis=(0, 1))],
            'cv_std_weights': [float(v) for v in np.std(cal_cv_weights, axis=(0, 1))],
            'train_only_temps': [float(v) for v in cal_tr_t],
            'train_only_weights': [float(v) for v in cal_tr_w],
            'train_valid_temps': [float(v) for v in cal_tv_t],
            'train_valid_weights': [float(v) for v in cal_tv_w],
            'stage_a_passed': passed_a,
            'stage_a_best': best_a,
        },
        'part_a_train_valid_522_cv_r33': {
            'songs': int(len(tv_df)),
            'artist_groups': int(tv_df['group'].nunique()),
            'models': all_models,
            'per_repeat': per_repeat,
            'summary': cv_summary,
            'vs_blend_all4_gpu': cv_comp,
            'decisions': cv_dec,
            'anchor_bacc_diff_vs_r32': float(anchor_diff),
            'r31_pure_blend_bal_recall': r31_pb_recall,
        },
        'part_b_original_test_fit_train_r33': test_tr,
        'part_b_original_test_fit_train_valid_r33': test_tv,
        'part_c_external_tagtraum_r33': {
            'songs': int(len(y22)),
            'artists': int(r22_f['group'].nunique()),
            'scores': ext_scores,
            'vs_blend_all4_gpu': ext_comp,
        },
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Round 33 complete in {result["seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'stage_a', 'final'))
    arg = parser.parse_args().stage
    if arg == 'selftest':
        selftest()
    else:
        run_all(arg)
