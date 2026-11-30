"""Round 29: final nested C tuning on repr_plus_genre_bal, genre-balanced XGBoost, and linear+XGB blend."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import file_sha256
import round24 as R24
import round25 as R25
import round26 as R26
import round27 as R27

PREREG = ROOT / 'docs/preregistration_round29.md'
RESULT = OUT / 'round29_results.json'
HIST_R26 = OUT / 'round26_results.json'

C_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)
MODELS = ('baseline_r26_bal', 'linear_bal_tuned', 'xgb_genre_bal', 'blend_lin_xgb_bal')
CLASS_TO_IDX = {c: i for i, c in enumerate(R24.CLASSES)}


def fit_predict_linear_logp(tr_blocks, te_blocks, y_tr, g_tr, C: float, genre_balanced: bool):
    clf = LogisticRegression(C=C, max_iter=5000)
    w = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=genre_balanced)
    clf.fit(R11.song_matrix(tr_blocks), y_tr, sample_weight=w)
    if list(clf.classes_) != list(R24.CLASSES):
        raise ValueError('linear classes mismatch')
    return clf.predict_log_proba(R11.song_matrix(te_blocks))


def select_C_nested(tr_df, x_audio_tr, dur_tr, y_tr, g_tr, seed: int) -> float:
    inner_folds = R24.artist_stratified_splits(y_tr, g_tr, repeat=seed, n_splits=3)
    oof_preds = {C: np.full(len(y_tr), -1, dtype=np.int64) for C in C_GRID}
    for itr, ite in inner_folds:
        if np.intersect1d(g_tr[itr], g_tr[ite]).size:
            raise ValueError('nested inner fold artist overlap')
        lyr_s_tr, lyr_s_te = R25.lyrics_blocks(tr_df['tags'].iloc[itr], tr_df['tags'].iloc[ite])
        lyr_tr, lyr_te = R26.apply_artist_idf(lyr_s_tr, lyr_s_te, g_tr[itr])
        num_tr, num_te = R25.transform_continuous(
            'yeo_johnson', x_audio_tr[itr], x_audio_tr[ite], dur_tr[itr], dur_tr[ite]
        )
        tr_b = {'lyrics': lyr_tr, 'audio': num_tr}
        te_b = {'lyrics': lyr_te, 'audio': num_te}
        for C in C_GRID:
            lp = fit_predict_linear_logp(tr_b, te_b, y_tr[itr], g_tr[itr], C=C, genre_balanced=True)
            oof_preds[C][ite] = lp.argmax(1)
    scores = {C: float(balanced_accuracy_score(y_tr, R24.CLASSES[oof_preds[C]])) for C in C_GRID}
    return max(C_GRID, key=lambda c: (scores[c], -abs(c - 4.0)))


def fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y_tr, g_tr, seed: int, genre_balanced: bool):
    inner_folds = R24.artist_stratified_splits(y_tr, g_tr, repeat=seed, n_splits=3)
    oof_lyr = np.zeros((len(y_tr), len(R24.CLASSES)), dtype=np.float32)
    for itr, ite in inner_folds:
        if np.intersect1d(g_tr[itr], g_tr[ite]).size:
            raise ValueError('inner lyrics fold artist overlap')
        clf_in = LogisticRegression(C=4.0, max_iter=5000)
        w_in = R24.compute_sample_weights(y_tr[itr], g_tr[itr], alpha=1.0, genre_balanced=genre_balanced)
        clf_in.fit(lyr_tr[itr], y_tr[itr], sample_weight=w_in)
        oof_lyr[ite] = clf_in.predict_log_proba(lyr_tr[ite])

    clf_full = LogisticRegression(C=4.0, max_iter=5000)
    w_full = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=genre_balanced)
    clf_full.fit(lyr_tr, y_tr, sample_weight=w_full)
    te_lyr_logp = clf_full.predict_log_proba(lyr_te).astype(np.float32)

    X_tr = np.hstack((num_tr.astype(np.float32), oof_lyr))
    X_te = np.hstack((num_te.astype(np.float32), te_lyr_logp))
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)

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
    model.fit(X_tr, y_idx, sample_weight=w_full)
    probs = np.clip(model.predict_proba(X_te), 1e-12, 1.0)
    return np.log(probs)


def paired_bootstrap(y: np.ndarray, groups: np.ndarray, correct: np.ndarray) -> dict:
    _, artist = np.unique(groups, return_inverse=True)
    _, genre = np.unique(y, return_inverse=True)
    n_artists = int(artist.max()) + 1
    n_classes = len(R24.CLASSES)
    n_cands = correct.shape[1] - 1

    population = np.zeros((n_artists, n_classes), dtype=np.int64)
    np.add.at(population, (artist, genre), 1)
    differences = correct[:, 1:] - correct[:, :1]
    grouped = np.zeros((n_artists, n_classes, n_cands), dtype=float)
    np.add.at(grouped, (artist, genre), differences)

    bacc_point = (grouped.sum(axis=0) / population.sum(axis=0)[:, None]).mean(axis=0)
    acc_point = differences.mean(axis=0)

    samples, kept = [], 0
    rng = np.random.default_rng(15)
    for _ in range(100):
        draws = rng.integers(n_artists, size=(256, n_artists))
        weights = np.bincount(
            (draws + n_artists * np.arange(len(draws))[:, None]).ravel(),
            minlength=len(draws) * n_artists,
        ).reshape(len(draws), n_artists)
        by_class = weights @ population
        valid = (by_class > 0).all(axis=1)
        by_class = by_class[valid]
        gains = (weights[valid] @ grouped.reshape(n_artists, -1)).reshape(-1, n_classes, n_cands)
        bacc_draws = (gains / by_class[:, :, None]).mean(axis=1)
        acc_draws = gains.sum(axis=1) / by_class.sum(axis=1)[:, None]
        samples.append(np.stack((bacc_draws, acc_draws), axis=-1))
        kept += len(by_class)
        if kept >= 10000:
            break
    if kept < 10000:
        raise ValueError('not enough valid 8-class bootstrap replicates')
    boot = np.concatenate(samples)[:10000]
    q95 = np.quantile(boot, [0.025, 0.975], axis=0)
    tail_bonf = 0.05 / (2 * n_cands * 2)
    qbonf = np.quantile(boot, [tail_bonf, 1.0 - tail_bonf], axis=0)

    out = {}
    for idx, name in enumerate(MODELS[1:]):
        out[name] = {
            'song_bacc': {
                'delta': float(bacc_point[idx]),
                'ci95': [float(q95[0, idx, 0]), float(q95[1, idx, 0])],
                'ci_bonf': [float(qbonf[0, idx, 0]), float(qbonf[1, idx, 0])],
            },
            'song_acc': {
                'delta': float(acc_point[idx]),
                'ci95': [float(q95[0, idx, 1]), float(q95[1, idx, 1])],
                'ci_bonf': [float(qbonf[0, idx, 1]), float(qbonf[1, idx, 1])],
            },
        }
    return out


def selftest():
    rng = np.random.default_rng(1)
    g, y, tags = [], [], []
    gid = 0
    for c in R24.CLASSES:
        for _ in range(6):
            for _ in range(3):
                g.append(gid)
                y.append(c)
                tags.append(f'{c.replace(" ", "_")}, word_{gid % 5}, common')
            gid += 1
    df = pd.DataFrame({'tags': tags})
    g = np.asarray(g)
    y = np.asarray(y)
    x = rng.normal(size=(len(y), 8))
    dur = np.exp(rng.normal(5.3, 0.3, size=len(y)))
    tr_i, te_i = R24.artist_stratified_splits(y, g, repeat=0, n_splits=3)[0]
    best_c = select_C_nested(df.iloc[tr_i].reset_index(drop=True), x[tr_i], dur[tr_i], y[tr_i], g[tr_i], seed=0)
    assert best_c in C_GRID
    lyr_tr, lyr_te = R25.lyrics_blocks(df['tags'].iloc[tr_i], df['tags'].iloc[te_i])
    lyr_tr, lyr_te = R26.apply_artist_idf(lyr_tr, lyr_te, g[tr_i])
    num_tr, num_te = R25.transform_continuous('yeo_johnson', x[tr_i], x[te_i], dur[tr_i], dur[te_i])
    lp_xgb = fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y[tr_i], g[tr_i], seed=0, genre_balanced=True)
    assert lp_xgb.shape == (len(te_i), len(R24.CLASSES)) and np.isfinite(lp_xgb).all()
    print(f'Round 29 selftest passed (selected C={best_c})', flush=True)


def run_external_tagtraum_descriptive(train_492: pd.DataFrame) -> dict:
    r22_f = pd.read_csv(R27.R22_FEATS)
    r22_l = pd.read_csv(R27.R22_LABELS)
    r22_f['tags'] = r22_f['tags'].fillna('')
    y_tr, g_tr = train_492['genre'].to_numpy(), train_492['group'].to_numpy()
    y_te, g_te = r22_l['genre'].to_numpy(), r22_f['group'].to_numpy()

    x_tr = train_492[VECT].to_numpy(dtype=float)
    x_te = r22_f[VECT].to_numpy(dtype=float)
    d_tr = R24.clean_duration(train_492['duration'].to_numpy(dtype=float))
    d_te = R24.clean_duration(r22_f['duration'].to_numpy(dtype=float))

    lyr_s_tr, lyr_s_te = R25.lyrics_blocks(train_492['tags'], r22_f['tags'])
    lyr_tr, lyr_te = R26.apply_artist_idf(lyr_s_tr, lyr_s_te, g_tr)
    num_tr, num_te = R25.transform_continuous('yeo_johnson', x_tr, x_te, d_tr, d_te)
    tr_b = {'lyrics': lyr_tr, 'audio': num_tr}
    te_b = {'lyrics': lyr_te, 'audio': num_te}

    lp_lin_repr = fit_predict_linear_logp(tr_b, te_b, y_tr, g_tr, C=4.0, genre_balanced=False)
    lp_lin_bal = fit_predict_linear_logp(tr_b, te_b, y_tr, g_tr, C=4.0, genre_balanced=True)
    lp_xgb_repr = fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y_tr, g_tr, seed=0, genre_balanced=False)
    lp_xgb_bal = fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y_tr, g_tr, seed=0, genre_balanced=True)
    lp_blend_repr = 0.5 * (lp_lin_repr + lp_xgb_repr)
    lp_blend_bal = 0.5 * (lp_lin_bal + lp_xgb_bal)

    scores = {}
    for name, lp in (
        ('linear_repr', lp_lin_repr),
        ('linear_bal', lp_lin_bal),
        ('xgb_repr', lp_xgb_repr),
        ('xgb_bal', lp_xgb_bal),
        ('blend_lin_xgb_repr', lp_blend_repr),
        ('blend_lin_xgb_bal', lp_blend_bal),
    ):
        scores[name] = R27.eval_predictions(y_te, lp.argmax(1))
    return {'fit': 'train_492', 'songs': int(len(y_te)), 'artists': int(r22_f['group'].nunique()), 'scores': scores}


def final():
    if RESULT.exists():
        raise SystemExit('Round 29 already has results')
    started = time.monotonic()

    hist26 = json.loads(HIST_R26.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round26_results.json',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round26.py', 'scripts/round27.py',
        PREREG.relative_to(ROOT).as_posix(),
        Path(__file__).relative_to(ROOT).as_posix(),
    ]
    hashes = {p: file_sha256(ROOT / p) for p in source_paths}
    for shared in ('data/train_features.csv', 'data/train_labels.csv',
                   'data/valid_features.csv', 'data/valid_labels.csv',
                   'data/test_features.csv', 'data/test_labels.csv',
                   'outputs/round9_groups.csv', 'scripts/round26.py'):
        if hashes[shared] != hist26['sha256'][shared]:
            raise ValueError(f'shared source hash differs from Round 26: {shared}')

    df = R24.load_pooled()
    y = df['genre'].to_numpy()
    groups = df['group'].to_numpy()
    x_audio = df[VECT].to_numpy(dtype=float)
    dur = R24.clean_duration(df['duration'].to_numpy(dtype=float))

    per_repeat = {name: [] for name in MODELS}
    all_correct = []
    chosen_C_by_fold = []

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(df), len(MODELS)), -1, dtype=np.int64)
        pooled = np.full((len(df), len(MODELS)), -1, dtype=np.int64)

        for fold_idx, (tr, te) in enumerate(folds):
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap across folds')
            seed = repeat * 10 + fold_idx

            lyr_s_tr, lyr_s_te = R25.lyrics_blocks(df['tags'].iloc[tr], df['tags'].iloc[te])
            lyr_tr, lyr_te = R26.apply_artist_idf(lyr_s_tr, lyr_s_te, groups[tr])
            num_tr, num_te = R25.transform_continuous(
                'yeo_johnson', x_audio[tr], x_audio[te], dur[tr], dur[te]
            )
            tr_b = {'lyrics': lyr_tr, 'audio': num_tr}
            te_b = {'lyrics': lyr_te, 'audio': num_te}

            lp_base = fit_predict_linear_logp(tr_b, te_b, y[tr], groups[tr], C=4.0, genre_balanced=True)
            best_c = select_C_nested(
                df.iloc[tr].reset_index(drop=True), x_audio[tr], dur[tr], y[tr], groups[tr], seed=seed
            )
            chosen_C_by_fold.append(float(best_c))
            lp_tuned = lp_base if best_c == 4.0 else fit_predict_linear_logp(
                tr_b, te_b, y[tr], groups[tr], C=best_c, genre_balanced=True
            )
            lp_xgb = fit_predict_xgb_logp(
                num_tr, num_te, lyr_tr, lyr_te, y[tr], groups[tr], seed=seed, genre_balanced=True
            )
            lp_blend = 0.5 * (lp_base + lp_xgb)

            for idx, lp in enumerate((lp_base, lp_tuned, lp_xgb, lp_blend)):
                preds[te, idx] = lp.argmax(1)
                pooled[te, idx] = R11.merged_pred(lp, groups[te])

        if (preds < 0).any() or (pooled < 0).any():
            raise ValueError('incomplete predictions in repeat')

        for idx, name in enumerate(MODELS):
            pred_labels = R24.CLASSES[preds[:, idx]]
            merged_labels = R24.CLASSES[pooled[:, idx]]
            per_repeat[name].append({
                'repeat': repeat,
                'song_bacc': float(balanced_accuracy_score(y, pred_labels)),
                'song_acc': float(accuracy_score(y, pred_labels)),
                'song_macro_f1': float(f1_score(y, pred_labels, average='macro')),
                'merged_acc': float(accuracy_score(y, merged_labels)),
                'merged_bacc': float(balanced_accuracy_score(y, merged_labels)),
                'artist_weighted_song_acc': R24.artist_equal_song_accuracy(y, pred_labels, groups),
                'recall': dict(zip(
                    R24.CLASSES.tolist(),
                    recall_score(y, pred_labels, labels=R24.CLASSES, average=None).tolist(),
                )),
            })

        # Exact gate against Round 26 repr_plus_genre_bal on every repeat
        exp = hist26['per_repeat']['repr_plus_genre_bal'][repeat]
        act = per_repeat['baseline_r26_bal'][-1]
        for m in R24.METRICS:
            if abs(act[m] - exp[m]) >= 1e-12:
                raise ValueError(f'Round 26 repr_plus_genre_bal gate mismatch on repeat {repeat} {m}: {act[m]} vs {exp[m]}')
        for c in R24.CLASSES:
            if abs(act['recall'][c] - exp['recall'][c]) >= 1e-12:
                raise ValueError(f'Round 26 repr_plus_genre_bal gate mismatch on repeat {repeat} recall[{c}]')

        all_correct.append((R24.CLASSES[preds] == y[:, None]).astype(float))
        row_str = ', '.join(
            f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}'
            for n in MODELS
        )
        print(f'Repeat {repeat + 1}/5 (R26 bal gate OK): {row_str}', flush=True)

    mean_correct = np.mean(all_correct, axis=0)
    comparisons = paired_bootstrap(y, groups, mean_correct)

    summary = {}
    for name in MODELS:
        rows = per_repeat[name]
        summary[name] = {m: float(np.mean([r[m] for r in rows])) for m in R24.METRICS}
        summary[name]['recall'] = {
            c: float(np.mean([r['recall'][c] for r in rows])) for c in R24.CLASSES
        }

    base_bacc = [r['song_bacc'] for r in per_repeat['baseline_r26_bal']]
    base_acc = [r['song_acc'] for r in per_repeat['baseline_r26_bal']]
    decisions = {}
    passing = []
    for name in MODELS[1:]:
        bacc_by_rep = [r['song_bacc'] - b for r, b in zip(per_repeat[name], base_bacc)]
        acc_by_rep = [r['song_acc'] - b for r, b in zip(per_repeat[name], base_acc)]
        bacc_delta = float(np.mean(bacc_by_rep))
        acc_delta = float(np.mean(acc_by_rep))
        pos_bacc = int(sum(d > 0 for d in bacc_by_rep))
        ci_bacc_bonf_lo = comparisons[name]['song_bacc']['ci_bonf'][0]
        gates = {
            'bacc_gain_ge_0_5pt': bacc_delta >= 0.005,
            'bacc_positive_repeats_ge_4': pos_bacc >= 4,
            'bacc_bonf_ci_lower_gt_0': ci_bacc_bonf_lo > 0.0,
            'song_acc_drop_le_0_5pt': acc_delta >= -0.005,
        }
        passed = all(gates.values())
        decisions[name] = {
            'song_bacc_delta': bacc_delta,
            'song_bacc_delta_by_repeat': bacc_by_rep,
            'song_bacc_positive_repeats': pos_bacc,
            'song_acc_delta': acc_delta,
            'song_acc_delta_by_repeat': acc_by_rep,
            'paired_bootstrap': comparisons[name],
            'gates': gates,
            'passed': passed,
        }
        if passed:
            passing.append(name)

    if passing:
        best_bacc = max(summary[c]['song_bacc'] for c in passing)
        tied = [c for c in passing if best_bacc - summary[c]['song_bacc'] < 0.0005]
        selected = max(tied, key=lambda c: (summary[c]['song_acc'], summary[c]['song_bacc']))
    else:
        selected = 'baseline_r26_bal'

    ext_tagtraum = run_external_tagtraum_descriptive(R27.load_train_only())
    print('External Tagtraum descriptive check:',
          ', '.join(f'{k}: bacc={v["song_bacc"]:.2%} acc={v["song_acc"]:.2%}' for k, v in ext_tagtraum['scores'].items()),
          flush=True)

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during the experiment')

    c_counts = {str(k): int(v) for k, v in sorted(Counter(chosen_C_by_fold).items())}
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'xgboost_version': xgb.__version__,
        'cohort': hist26['cohort'],
        'round26_bal_gate_passed': True,
        'c_grid': list(C_GRID),
        'chosen_C_by_fold': chosen_C_by_fold,
        'chosen_C_counts': c_counts,
        'family_coverage': 0.95,
        'bonferroni_interval_coverage': 1.0 - 0.05 / 6.0,
        'sha256': hashes,
        'per_repeat': per_repeat,
        'summary': summary,
        'comparisons_vs_baseline_r26_bal': decisions,
        'passing_candidates': passing,
        'selected': selected,
        'external_tagtraum_descriptive': ext_tagtraum,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Done in {result["seconds"]:.1f}s. Selected: {selected}. Passing: {passing}. Chosen C: {c_counts}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
