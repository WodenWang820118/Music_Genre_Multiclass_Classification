"""Round 32: 100% pure original-column GPU tabular models (TabPFN v2 + TabM) vs Round 31 champion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import rtdl_num_embeddings as rne
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
import tabm
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
import torch
import torch.nn.functional as F
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import file_sha256
import round24 as R24
import round25 as R25
import round27 as R27
import round30 as R30
import round31 as R31

warnings.filterwarnings('ignore')

PREREG = ROOT / 'docs/preregistration_round32.md'
RESULT = OUT / 'round32_results.json'
HIST_R31 = OUT / 'round31_results.json'
CACHE_DIR = OUT / 'cache' / 'round32_gpu'

MODELS = (
    'pure_blend_bal',
    'pure_tabpfn_bal',
    'pure_tabm_bal',
    'blend_lr_tabpfn',
    'blend_lr_xgb_tabpfn',
    'blend_all4_gpu',
)
BASE_MODELS = ('pure_lr_yj_bal', 'pure_xgb_bal', 'pure_tabpfn_bal', 'pure_tabm_bal')
CLASS_TO_IDX = {c: i for i, c in enumerate(R24.CLASSES)}
N_CLASSES = len(R24.CLASSES)


def get_device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def build_pure_dense_features(tr_df: pd.DataFrame, te_df: pd.DataFrame, seed: int):
    """Build 100% pure original-column features (NEVER accesses any 'group' column)."""
    if 'group' in tr_df.columns or 'group' in te_df.columns:
        raise ValueError('group column must not be present in pure training/inference frames')
    y_tr = tr_df['genre'].to_numpy()
    x_tr = tr_df[VECT].to_numpy(dtype=float)
    x_te = te_df[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(tr_df['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(te_df['duration'].to_numpy(dtype=float))

    lyr_tr, lyr_te = R25.lyrics_blocks(tr_df['tags'], te_df['tags'])
    num_y_tr, num_y_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)

    # Inner 3-fold StratifiedKFold lyrics OOF log-probs (strictly inside tr_df, zero group info)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_lyr = np.zeros((len(y_tr), N_CLASSES), dtype=np.float32)
    for itr, ite in skf.split(np.zeros(len(y_tr)), y_tr):
        clf_in = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)
        clf_in.fit(lyr_tr[itr], y_tr[itr])
        oof_lyr[ite] = clf_in.predict_log_proba(lyr_tr[ite])

    clf_full = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)
    clf_full.fit(lyr_tr, y_tr)
    te_lyr = clf_full.predict_log_proba(lyr_te).astype(np.float32)

    X_tr = np.hstack((num_y_tr.astype(np.float32), np.clip(oof_lyr, -20.0, 0.0)))
    X_te = np.hstack((num_y_te.astype(np.float32), np.clip(te_lyr, -20.0, 0.0)))
    return y_tr, lyr_tr, lyr_te, num_y_tr, num_y_te, X_tr, X_te


def fit_predict_xgb_from_dense(X_tr: np.ndarray, X_te: np.ndarray, y_tr: np.ndarray, seed: int) -> np.ndarray:
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    w_cls = R31.pure_class_balanced_weights(y_tr)
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=5,
        reg_lambda=5.0,
        tree_method='hist',
        n_jobs=8,
        random_state=seed,
        eval_metric='mlogloss',
    )
    model.fit(X_tr, y_idx, sample_weight=w_cls)
    probs = np.clip(model.predict_proba(X_te), 1e-12, 1.0)
    return np.log(probs)


def fit_predict_tabpfn(
    X_tr: np.ndarray, X_te: np.ndarray, y_tr: np.ndarray, seed: int, device: str
) -> np.ndarray:
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        device=device,
        n_estimators=1,
        random_state=seed,
        balance_probabilities=True,
    )
    clf.fit(X_tr, y_idx)
    if list(clf.classes_) != list(range(N_CLASSES)):
        raise ValueError(f'TabPFN classes mismatch: {clf.classes_}')
    chunks = [clf.predict_proba(X_te[i:i + 512]) for i in range(0, len(X_te), 512)]
    probs = np.clip(np.vstack(chunks), 1e-12, 1.0)
    del clf
    if device == 'cuda':
        torch.cuda.empty_cache()
    return np.log(probs)


@torch.no_grad()
def _tabm_proba(model, xn: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    model.eval()
    out = [torch.softmax(model(xn[i:i + chunk], None), -1).mean(1) for i in range(0, len(xn), chunk)]
    model.train()
    return torch.cat(out, dim=0)


def fit_predict_tabm(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    device: str,
    max_epochs: int = 100,
    patience: int = 15,
    n_bins: int = 48,
) -> np.ndarray:
    """Leak-free TabM: early stops ONLY on an inner 10% StratifiedShuffleSplit of X_tr."""
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    test_size = max(0.1, (N_CLASSES * 2) / len(y_idx)) if len(y_idx) < 200 else 0.1
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    itr, iva = next(sss.split(X_tr, y_idx))

    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # Guard against constant columns in tiny synthetic datasets
    x_tr_in = X_tr[itr].copy()
    x_va_in = X_tr[iva].copy()
    x_te_in = X_te.copy()
    std = x_tr_in.std(axis=0)
    if (std < 1e-8).any():
        rng_g = np.random.default_rng(seed)
        const_cols = np.where(std < 1e-8)[0]
        x_tr_in[:, const_cols] += rng_g.normal(0.0, 1e-5, size=(len(x_tr_in), len(const_cols))).astype(np.float32)

    xn_tr = torch.tensor(x_tr_in, dtype=torch.float32, device=device)
    xn_va = torch.tensor(x_va_in, dtype=torch.float32, device=device)
    xn_te = torch.tensor(x_te_in, dtype=torch.float32, device=device)
    yt_tr = torch.tensor(y_idx[itr], dtype=torch.long, device=device)
    yt_va = torch.tensor(y_idx[iva], dtype=torch.long, device=device)

    eff_bins = min(n_bins, max(4, len(itr) // 4))
    bins = rne.compute_bins(xn_tr, n_bins=eff_bins)
    emb = rne.PiecewiseLinearEmbeddings(bins, d_embedding=16, activation=False, version='B')
    model = tabm.TabM.make(
        n_num_features=X_tr.shape[1],
        cat_cardinalities=[],
        d_out=N_CLASSES,
        num_embeddings=emb,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)
    w_arr = compute_class_weight('balanced', classes=np.arange(N_CLASSES), y=y_idx[itr])
    w = torch.tensor(w_arr, dtype=torch.float32, device=device)
    k = model.k
    gen = torch.Generator(device=device).manual_seed(seed)

    best, best_state, bad = float('inf'), None, 0
    bs = 256
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(xn_tr), device=device, generator=gen)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            out = model(xn_tr[idx], None)
            F.cross_entropy(out.flatten(0, 1), yt_tr[idx].repeat_interleave(k), weight=w).backward()
            opt.step()
        pv = _tabm_proba(model, xn_va)
        vl = F.nll_loss(torch.log(pv.clamp_min(1e-9)), yt_va, weight=w).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    probs = np.clip(_tabm_proba(model, xn_te).cpu().numpy(), 1e-12, 1.0)
    del model, xn_tr, xn_va, xn_te, yt_tr, yt_va
    if device == 'cuda':
        torch.cuda.empty_cache()
    return np.log(probs)


def combine_models(base_lps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    lr = base_lps['pure_lr_yj_bal']
    xg = base_lps['pure_xgb_bal']
    pf = base_lps['pure_tabpfn_bal']
    tm = base_lps['pure_tabm_bal']
    return {
        'pure_blend_bal': 0.5 * (lr + xg),
        'pure_tabpfn_bal': pf,
        'pure_tabm_bal': tm,
        'blend_lr_tabpfn': 0.5 * (lr + pf),
        'blend_lr_xgb_tabpfn': (lr + xg + pf) / 3.0,
        'blend_all4_gpu': 0.25 * (lr + xg + pf + tm),
    }


def fit_predict_all_base(
    tr_df: pd.DataFrame, te_df: pd.DataFrame, seed: int, device: str, max_epochs: int = 100
) -> dict[str, np.ndarray]:
    y_tr, lyr_tr, lyr_te, num_y_tr, num_y_te, X_tr, X_te = build_pure_dense_features(tr_df, te_df, seed=seed)
    lp_lr = R31.fit_predict_pure_lr(
        {'lyrics': lyr_tr, 'audio': num_y_tr},
        {'lyrics': lyr_te, 'audio': num_y_te},
        y_tr,
        C=1.0,
        class_balanced=True,
    )
    lp_xgb = fit_predict_xgb_from_dense(X_tr, X_te, y_tr, seed=seed)
    lp_pfn = fit_predict_tabpfn(X_tr, X_te, y_tr, seed=seed, device=device)
    lp_tabm = fit_predict_tabm(X_tr, X_te, y_tr, seed=seed, device=device, max_epochs=max_epochs)
    return {
        'pure_lr_yj_bal': lp_lr,
        'pure_xgb_bal': lp_xgb,
        'pure_tabpfn_bal': lp_pfn,
        'pure_tabm_bal': lp_tabm,
    }


def paired_cv_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_cands = correct.shape[1] - 1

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
    tail = 0.05 / (2 * n_cands * 2)  # 5 candidates x 2 metrics = 10 tests -> 99.5% individual CI
    qbonf = np.quantile(boot, [tail, 1.0 - tail], axis=0)
    out = {}
    for idx, name in enumerate(MODELS[1:]):
        out[name] = {
            'song_bacc': {'delta': float(bacc_pt[idx]),
                          'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                          'ci_bonf': [float(qbonf[0, idx, 0]), float(qbonf[1, idx, 0])]},
            'song_acc': {'delta': float(acc_pt[idx]),
                         'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                         'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])]},
        }
    return out


def selftest():
    device = get_device()
    rng = np.random.default_rng(7)
    rows = []
    for c in R24.CLASSES:
        for i in range(10):
            row = {'genre': c, 'tags': f'{c.replace(" ", "_")}, shared, w_{i % 4}', 'duration': 180.0 + i * 7.0}
            for k in range(1, 149):
                row[f'vect_{k}'] = float(rng.normal())
            rows.append(row)
    df = pd.DataFrame(rows)
    assert 'group' not in df.columns
    base_lps = fit_predict_all_base(df, df.iloc[:16], seed=0, device=device, max_epochs=8)
    comb = combine_models(base_lps)
    for k, lp in comb.items():
        assert lp.shape == (16, N_CLASSES) and np.isfinite(lp).all(), f'bad output for {k}'
    print(f'Round 32 selftest passed on {device} (zero group column verified)', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 32 already has results')
    started = time.monotonic()
    device = get_device()
    if device != 'cuda':
        raise RuntimeError('CUDA GPU is required for Round 32')
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f'Round 32 starting on {gpu_name}...', flush=True)

    hist31 = json.loads(HIST_R31.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round6b_results.json', 'outputs/round31_results.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round27.py', 'scripts/round30.py', 'scripts/round31.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}

    train_df, valid_df, test_df = R30.load_splits()
    tv_df = pd.concat([train_df, valid_df], ignore_index=True)

    no_group_cols = ['trackID', 'tags', 'duration', 'genre', *VECT]
    train_pure = train_df[no_group_cols].copy()
    tv_pure = tv_df[no_group_cols].copy()
    test_pure = test_df[no_group_cols].copy()

    # Part A: train+valid 522-group 5x5 artist-stratified CV (groups ONLY for eval folds & CI)
    y_tv = tv_df['genre'].to_numpy()
    g_tv = tv_df['group'].to_numpy()
    per_repeat = {name: [] for name in MODELS}
    all_correct = []

    for repeat in REPEATS:
        rep_t0 = time.monotonic()
        cache_path = CACHE_DIR / f'cv_repeat_{repeat}.npz'
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=repeat, n_splits=5)

        if cache_path.exists():
            z = np.load(cache_path)
            oof_base = {b: z[b] for b in BASE_MODELS}
            print(f'[{(time.monotonic() - started)/60:5.1f}m] Loaded cached CV repeat {repeat + 1}/5', flush=True)
        else:
            oof_base = {b: np.full((len(tv_df), N_CLASSES), np.nan, dtype=np.float32) for b in BASE_MODELS}
            for fold_idx, (tr, te) in enumerate(folds):
                if np.intersect1d(g_tv[tr], g_tv[te]).size:
                    raise ValueError('fold overlap')
                f_t0 = time.monotonic()
                base_lps = fit_predict_all_base(
                    tv_pure.iloc[tr], tv_pure.iloc[te], seed=repeat * 10 + fold_idx, device=device
                )
                for b in BASE_MODELS:
                    oof_base[b][te] = base_lps[b].astype(np.float32)
                print(
                    f'  [{(time.monotonic() - started)/60:5.1f}m] R{repeat+1}F{fold_idx+1}/5 done in {time.monotonic()-f_t0:.1f}s',
                    flush=True,
                )
            for b in BASE_MODELS:
                if not np.isfinite(oof_base[b]).all():
                    raise ValueError(f'non-finite OOF for {b}')
            np.savez(cache_path, **oof_base)

        comb_oof = combine_models(oof_base)
        preds = np.stack([comb_oof[name].argmax(1) for name in MODELS], axis=1)
        pooled = np.full_like(preds, -1)
        for fold_idx, (_, te) in enumerate(folds):
            for idx, name in enumerate(MODELS):
                pooled[te, idx] = R11.merged_pred(comb_oof[name][te], g_tv[te])

        for idx, name in enumerate(MODELS):
            pl = R24.CLASSES[preds[:, idx]]
            ml = R24.CLASSES[pooled[:, idx]]
            per_repeat[name].append({
                'repeat': repeat,
                'song_bacc': float(balanced_accuracy_score(y_tv, pl)),
                'song_acc': float(accuracy_score(y_tv, pl)),
                'song_macro_f1': float(f1_score(y_tv, pl, average='macro')),
                'merged_acc': float(accuracy_score(y_tv, ml)),
                'merged_bacc': float(balanced_accuracy_score(y_tv, ml)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y_tv, pl, g_tv),
            })
        all_correct.append((R24.CLASSES[preds] == y_tv[:, None]).astype(float))
        print(
            f'[{(time.monotonic() - started)/60:5.1f}m] Repeat {repeat + 1}/5 ({time.monotonic()-rep_t0:.1f}s): '
            + ', '.join(f'{n}: {per_repeat[n][-1]["song_bacc"]:.2%}/{per_repeat[n][-1]["song_acc"]:.2%}' for n in MODELS),
            flush=True,
        )

    cv_summary = {
        name: {m: float(np.mean([r[m] for r in per_repeat[name]])) for m in R24.METRICS}
        for name in MODELS
    }
    cv_comp = paired_cv_bootstrap(y_tv, g_tv, np.mean(all_correct, axis=0))

    # Check repeat win counts and pre-registered gates vs pure_blend_bal
    decisions = {}
    for name in MODELS[1:]:
        bacc_wins = sum(
            per_repeat[name][r]['song_bacc'] > per_repeat['pure_blend_bal'][r]['song_bacc'] for r in range(len(REPEATS))
        )
        acc_wins = sum(
            per_repeat[name][r]['song_acc'] > per_repeat['pure_blend_bal'][r]['song_acc'] for r in range(len(REPEATS))
        )
        f1_delta = cv_summary[name]['song_macro_f1'] - cv_summary['pure_blend_bal']['song_macro_f1']
        b_ci = cv_comp[name]['song_bacc']['ci_bonf']
        a_ci = cv_comp[name]['song_acc']['ci_bonf']
        b_d = cv_comp[name]['song_bacc']['delta']
        a_d = cv_comp[name]['song_acc']['delta']
        gate1 = (bacc_wins == 5) and (b_ci[0] > 0.0)
        gate2 = (b_d >= 0.0) and (a_d >= 0.0) and (bacc_wins >= 4 or acc_wins >= 4) and ((b_ci[0] > 0.0) or (a_ci[0] > 0.0))
        passed = bool((gate1 or gate2) and (f1_delta >= 0.0))
        decisions[name] = {
            'bacc_repeat_wins': int(bacc_wins),
            'acc_repeat_wins': int(acc_wins),
            'macro_f1_delta': float(f1_delta),
            'passed_gate': passed,
        }

    # Verify anchor matches Round 31
    r31_anchor = hist31['part_a_train_valid_522_cv_pure']['summary']['pure_blend_bal']
    anchor_bacc_diff = abs(cv_summary['pure_blend_bal']['song_bacc'] - r31_anchor['song_bacc'])
    print(f'Anchor check vs Round 31 pure_blend_bal: |delta_bacc| = {anchor_bacc_diff:.6f}', flush=True)

    # Part B: original data/test (428 songs / 30 artists)
    r6 = json.loads(R30.R6B_RESULTS.read_text(encoding='utf-8'))
    c6_pred = R24.CLASSES[np.asarray(r6['per_song']['N1']['test'], dtype=np.int64)]
    y_te = test_df['genre'].to_numpy()
    g_te = test_df['group'].to_numpy()
    c6_corr = (c6_pred == y_te).astype(float)
    seen_tr = test_df['group'].isin(set(train_df['group'])).to_numpy()
    seen_tv = test_df['group'].isin(set(tv_df['group'])).to_numpy()

    def eval_test_suite(fit_pure_df: pd.DataFrame, seen_mask: np.ndarray, tag: str) -> dict:
        cpath = CACHE_DIR / f'test_{tag}.npz'
        if cpath.exists():
            z = np.load(cpath)
            base_lps = {b: z[b] for b in BASE_MODELS}
        else:
            base_lps = fit_predict_all_base(fit_pure_df, test_pure, seed=0, device=device)
            np.savez(cpath, **{b: base_lps[b].astype(np.float32) for b in BASE_MODELS})
        lps = combine_models(base_lps)
        anchor_corr = (R24.CLASSES[lps['pure_blend_bal'].argmax(1)] == y_te).astype(float)
        res = {}
        for name in MODELS:
            lp = lps[name]
            pred = R24.CLASSES[lp.argmax(1)]
            merged = R24.CLASSES[R11.merged_pred(lp, g_te)]
            corr = (pred == y_te).astype(float)
            res[name] = {
                'song_acc': float(accuracy_score(y_te, pred)),
                'song_bacc': float(balanced_accuracy_score(y_te, pred)),
                'song_macro_f1': float(f1_score(y_te, pred, average='macro')),
                'merged_acc': float(accuracy_score(y_te, merged)),
                'merged_bacc': float(balanced_accuracy_score(y_te, merged)),
                'seen_artists_song_acc': float(accuracy_score(y_te[seen_mask], pred[seen_mask])),
                'unseen_artists_song_acc': float(accuracy_score(y_te[~seen_mask], pred[~seen_mask])),
                'vs_c6_train_only': R30.paired_artist_bootstrap_single(y_te, g_te, c6_corr, corr),
                'vs_pure_blend_bal': R30.paired_artist_bootstrap_single(y_te, g_te, anchor_corr, corr),
            }
        return res

    test_tr = eval_test_suite(train_pure, seen_tr, 'train_only')
    test_tv = eval_test_suite(tv_pure, seen_tv, 'train_valid')
    print(f'[{(time.monotonic() - started)/60:5.1f}m] Part B original test complete.', flush=True)

    # Part C: External Tagtraum 2,296 songs / 1,201 unseen artists (fitted strictly on pure train)
    r22_f = pd.read_csv(R27.R22_FEATS)
    r22_l = pd.read_csv(R27.R22_LABELS)
    r22_f['tags'] = r22_f['tags'].fillna('')
    r22_pure = r22_f[['trackID', 'tags', 'duration', *VECT]].copy()
    y22 = r22_l['genre'].to_numpy()
    g22 = r22_f['group'].to_numpy()
    ext_cpath = CACHE_DIR / 'ext_tagtraum.npz'
    if ext_cpath.exists():
        z = np.load(ext_cpath)
        ext_base = {b: z[b] for b in BASE_MODELS}
    else:
        ext_base = fit_predict_all_base(train_pure, r22_pure, seed=0, device=device)
        np.savez(ext_cpath, **{b: ext_base[b].astype(np.float32) for b in BASE_MODELS})
    ext_lps = combine_models(ext_base)
    ext_scores = {n: R27.eval_predictions(y22, ext_lps[n].argmax(1)) for n in MODELS}
    ext_corr = {n: (R24.CLASSES[ext_lps[n].argmax(1)] == y22).astype(float) for n in MODELS}
    ext_comp = R27.paired_external_bootstrap(
        y22, g22, ext_corr['pure_blend_bal'], {n: ext_corr[n] for n in MODELS[1:]}
    )
    print(
        f'[{(time.monotonic() - started)/60:5.1f}m] External Tagtraum: '
        + ', '.join(f'{n}: {ext_scores[n]["song_bacc"]:.2%}/{ext_scores[n]["song_acc"]:.2%}' for n in MODELS),
        flush=True,
    )

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during Round 32')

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
        'part_a_train_valid_522_cv_pure_gpu': {
            'songs': int(len(tv_df)),
            'artist_groups': int(tv_df['group'].nunique()),
            'per_repeat': per_repeat,
            'summary': cv_summary,
            'vs_pure_blend_bal': cv_comp,
            'decisions': decisions,
            'anchor_bacc_diff_vs_r31': float(anchor_bacc_diff),
        },
        'part_b_original_test_fit_train_pure_gpu': test_tr,
        'part_b_original_test_fit_train_valid_pure_gpu': test_tv,
        'part_c_external_tagtraum_pure_gpu': {
            'songs': int(len(y22)),
            'artists': int(r22_f['group'].nunique()),
            'scores': ext_scores,
            'vs_pure_blend_bal': ext_comp,
        },
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Round 32 complete in {result["seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
