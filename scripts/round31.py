"""Round 31: 100% pure original-column ablation (zero artist grouping in training or inference)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import file_sha256
import round24 as R24
import round25 as R25
import round27 as R27
import round30 as R30

PREREG = ROOT / 'docs/preregistration_round31.md'
RESULT = OUT / 'round31_results.json'
HIST_R30 = OUT / 'round30_results.json'

PURE_MODELS = ('pure_lr_base', 'pure_lr_yj_bal', 'pure_xgb_bal', 'pure_blend_bal')
CLASS_TO_IDX = {c: i for i, c in enumerate(R24.CLASSES)}


def pure_class_balanced_weights(y: np.ndarray) -> np.ndarray:
    """Song-level inverse class frequency weights (zero artist information), sum == len(y)."""
    codes, _ = pd.factorize(y)
    counts = np.bincount(codes).astype(float)
    w = 1.0 / counts[codes]
    return w * (len(w) / w.sum())


def fit_predict_pure_lr(tr_blocks, te_blocks, y_tr: np.ndarray, C: float, class_balanced: bool) -> np.ndarray:
    clf = LogisticRegression(
        C=C,
        class_weight='balanced' if class_balanced else None,
        max_iter=5000,
    )
    clf.fit(R11.song_matrix(tr_blocks), y_tr)
    if list(clf.classes_) != list(R24.CLASSES):
        raise ValueError('pure LR classes mismatch')
    return clf.predict_log_proba(R11.song_matrix(te_blocks))


def fit_predict_pure_xgb_bal(num_tr, num_te, lyr_tr, lyr_te, y_tr: np.ndarray, seed: int) -> np.ndarray:
    """Pure original-column XGBoost: inner 3-fold StratifiedKFold lyrics OOF + pure class-balanced weights."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_lyr = np.zeros((len(y_tr), len(R24.CLASSES)), dtype=np.float32)
    for itr, ite in skf.split(np.zeros(len(y_tr)), y_tr):
        clf_in = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)
        clf_in.fit(lyr_tr[itr], y_tr[itr])
        oof_lyr[ite] = clf_in.predict_log_proba(lyr_tr[ite])

    clf_full = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000)
    clf_full.fit(lyr_tr, y_tr)
    te_lyr = clf_full.predict_log_proba(lyr_te).astype(np.float32)

    X_tr = np.hstack((num_tr.astype(np.float32), oof_lyr))
    X_te = np.hstack((num_te.astype(np.float32), te_lyr))
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    w_cls = pure_class_balanced_weights(y_tr)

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


def fit_predict_all_pure(tr_df: pd.DataFrame, te_df: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Note: NEVER accesses any 'group' column."""
    y_tr = tr_df['genre'].to_numpy()
    x_tr = tr_df[VECT].to_numpy(dtype=float)
    x_te = te_df[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(tr_df['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(te_df['duration'].to_numpy(dtype=float))

    lyr_tr, lyr_te = R25.lyrics_blocks(tr_df['tags'], te_df['tags'])
    num_b_tr, num_b_te = R25.transform_continuous('baseline', x_tr, x_te, d_tr, d_te)
    num_y_tr, num_y_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)

    lp_base = fit_predict_pure_lr({'lyrics': lyr_tr, 'audio': num_b_tr}, {'lyrics': lyr_te, 'audio': num_b_te}, y_tr, C=4.0, class_balanced=False)
    lp_yj_bal = fit_predict_pure_lr({'lyrics': lyr_tr, 'audio': num_y_tr}, {'lyrics': lyr_te, 'audio': num_y_te}, y_tr, C=1.0, class_balanced=True)
    lp_xgb_bal = fit_predict_pure_xgb_bal(num_y_tr, num_y_te, lyr_tr, lyr_te, y_tr, seed=seed)
    lp_blend = 0.5 * (lp_yj_bal + lp_xgb_bal)
    return {
        'pure_lr_base': lp_base,
        'pure_lr_yj_bal': lp_yj_bal,
        'pure_xgb_bal': lp_xgb_bal,
        'pure_blend_bal': lp_blend,
    }


def paired_cv_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)
    n_cands = correct.shape[1] - 1

    pop = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(pop, (artist, genre), 1)
    diffs = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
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
        gains = (w[valid] @ grouped.reshape(n_artists, -1)).reshape(-1, n_classes, n_cands)
        samples.append(np.stack(((gains / by_c[:, :, None]).mean(axis=1),
                                 gains.sum(axis=1) / by_c.sum(axis=1)[:, None]), axis=-1))
        kept += len(by_c)
        if kept >= 10000:
            break
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail = 0.05 / (2 * n_cands * 2)
    qbonf = np.quantile(boot, [tail, 1.0 - tail], axis=0)
    out = {}
    for idx, name in enumerate(PURE_MODELS[1:]):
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
    y = np.array(['A', 'A', 'A', 'A', 'B', 'B'])
    w = pure_class_balanced_weights(y)
    np.testing.assert_allclose(w.sum(), len(y))
    np.testing.assert_allclose(w[y == 'A'].sum(), w[y == 'B'].sum())
    rng = np.random.default_rng(0)
    rows = []
    for c in R24.CLASSES:
        for i in range(6):
            row = {'genre': c, 'tags': f'{c.replace(" ", "_")}, common, tok_{i % 3}', 'duration': 200.0 + i * 5}
            for k in range(1, 149):
                row[f'vect_{k}'] = float(rng.normal())
            rows.append(row)
    df = pd.DataFrame(rows)
    assert 'group' not in df.columns
    out = fit_predict_all_pure(df, df.iloc[:8], seed=0)
    for k, lp in out.items():
        assert lp.shape == (8, len(R24.CLASSES)) and np.isfinite(lp).all()
    print('Round 31 selftest passed (zero group column verified)', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 31 already has results')
    started = time.monotonic()

    hist30 = json.loads(HIST_R30.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round6b_results.json', 'outputs/round30_results.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round27.py', 'scripts/round30.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}

    train_df, valid_df, test_df = R30.load_splits()
    tv_df = pd.concat([train_df, valid_df], ignore_index=True)

    # Drop 'group' & 'matched' from training copies to make artist-group access structurally impossible
    no_group_cols = ['trackID', 'tags', 'duration', 'genre', *VECT]
    train_pure = train_df[no_group_cols].copy()
    tv_pure = tv_df[no_group_cols].copy()
    test_pure = test_df[no_group_cols].copy()

    # Part A: train+valid 522-group 5x5 artist-stratified CV (groups used ONLY for evaluation folds & CI)
    y_tv = tv_df['genre'].to_numpy()
    g_tv = tv_df['group'].to_numpy()
    per_repeat = {name: [] for name in PURE_MODELS}
    all_correct = []

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y_tv, g_tv, repeat=repeat, n_splits=5)
        preds = np.full((len(tv_df), len(PURE_MODELS)), -1, dtype=np.int64)
        pooled = np.full((len(tv_df), len(PURE_MODELS)), -1, dtype=np.int64)
        for fold_idx, (tr, te) in enumerate(folds):
            if np.intersect1d(g_tv[tr], g_tv[te]).size or (preds[te] >= 0).any():
                raise ValueError('fold overlap')
            lps = fit_predict_all_pure(tv_pure.iloc[tr], tv_pure.iloc[te], seed=repeat * 10 + fold_idx)
            for idx, name in enumerate(PURE_MODELS):
                preds[te, idx] = lps[name].argmax(1)
                pooled[te, idx] = R11.merged_pred(lps[name], g_tv[te])

        for idx, name in enumerate(PURE_MODELS):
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
        print(f'Pure CV repeat {repeat + 1}/5: ' +
              ', '.join(f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}' for n in PURE_MODELS),
              flush=True)

    cv_summary = {
        name: {m: float(np.mean([r[m] for r in per_repeat[name]])) for m in R24.METRICS}
        for name in PURE_MODELS
    }
    cv_comp = paired_cv_bootstrap(y_tv, g_tv, np.mean(all_correct, axis=0))

    # Part B: original data/test (428 songs / 30 artists)
    r6 = json.loads(R30.R6B_RESULTS.read_text(encoding='utf-8'))
    c6_pred = R24.CLASSES[np.asarray(r6['per_song']['N1']['test'], dtype=np.int64)]
    y_te = test_df['genre'].to_numpy()
    g_te = test_df['group'].to_numpy()
    c6_corr = (c6_pred == y_te).astype(float)
    seen_tr = test_df['group'].isin(set(train_df['group'])).to_numpy()
    seen_tv = test_df['group'].isin(set(tv_df['group'])).to_numpy()

    def eval_test_suite(fit_pure_df: pd.DataFrame, seen_mask: np.ndarray) -> dict:
        lps = fit_predict_all_pure(fit_pure_df, test_pure, seed=0)
        base_corr = (R24.CLASSES[lps['pure_lr_base'].argmax(1)] == y_te).astype(float)
        res = {}
        for name in PURE_MODELS:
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
                'vs_pure_lr_base': R30.paired_artist_bootstrap_single(y_te, g_te, base_corr, corr),
            }
        return res

    test_tr = eval_test_suite(train_pure, seen_tr)
    test_tv = eval_test_suite(tv_pure, seen_tv)
    for tag, suite in (('train_only', test_tr), ('train+valid', test_tv)):
        b = suite['pure_blend_bal']
        ci = b['vs_c6_train_only']['song_acc']['artist_ci95']
        print(f'Pure Test [{tag}] pure_blend_bal: acc={b["song_acc"]:.2%} bacc={b["song_bacc"]:.2%} '
              f'(vs C6: {b["vs_c6_train_only"]["song_acc"]["delta"]:+.2%}, artist CI [{ci[0]:+.2%}, {ci[1]:+.2%}])', flush=True)

    # Part C: External Tagtraum 2,296 songs / 1,201 unseen artists (fitted strictly on pure train)
    r22_f = pd.read_csv(R27.R22_FEATS)
    r22_l = pd.read_csv(R27.R22_LABELS)
    r22_f['tags'] = r22_f['tags'].fillna('')
    r22_pure = r22_f[['trackID', 'tags', 'duration', *VECT]].copy()
    y22 = r22_l['genre'].to_numpy()
    g22 = r22_f['group'].to_numpy()
    ext_lps = fit_predict_all_pure(train_pure, r22_pure, seed=0)
    ext_scores = {n: R27.eval_predictions(y22, ext_lps[n].argmax(1)) for n in PURE_MODELS}
    ext_corr = {n: (R24.CLASSES[ext_lps[n].argmax(1)] == y22).astype(float) for n in PURE_MODELS}
    ext_comp = R27.paired_external_bootstrap(
        y22, g22, ext_corr['pure_lr_base'], {n: ext_corr[n] for n in PURE_MODELS[1:]}
    )
    print('Pure External Tagtraum:',
          ', '.join(f'{n}: bacc={ext_scores[n]["song_bacc"]:.2%} acc={ext_scores[n]["song_acc"]:.2%}' for n in PURE_MODELS),
          flush=True)

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during Round 31')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'xgboost_version': xgb.__version__,
        'sha256': hashes,
        'part_a_train_valid_522_cv_pure': {
            'songs': int(len(tv_df)),
            'artist_groups': int(tv_df['group'].nunique()),
            'per_repeat': per_repeat,
            'summary': cv_summary,
            'vs_pure_lr_base': cv_comp,
            'reference_r30_artist_grouped_blend': hist30['part_a_train_valid_522_cv']['summary']['blend_lin_xgb_bal'],
        },
        'part_b_original_test_fit_train_pure': test_tr,
        'part_b_original_test_fit_train_valid_pure': test_tv,
        'part_c_external_tagtraum_pure': {
            'songs': int(len(y22)),
            'artists': int(r22_f['group'].nunique()),
            'scores': ext_scores,
            'vs_pure_lr_base': ext_comp,
        },
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Round 31 complete in {result["seconds"]:.1f}s.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
