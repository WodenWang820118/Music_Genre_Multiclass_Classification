"""Round 28: non-linear models (XGBoost, PyTorch MLP) and equal blend vs linear_repr on 543-group split."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

import round11 as R11
from round15 import OUT, REPEATS, ROOT, VECT
from round18_prepare import file_sha256
import round24 as R24
import round25 as R25
import round26 as R26

PREREG = ROOT / 'docs/preregistration_round28.md'
RESULT = OUT / 'round28_results.json'
HIST_R26 = OUT / 'round26_results.json'

MODELS = ('linear_repr', 'xgb_fusion', 'mlp_fusion', 'blend_linear_nonlin')
CLASS_TO_IDX = {c: i for i, c in enumerate(R24.CLASSES)}


def fit_predict_linear_logp(tr_blocks, te_blocks, y_tr, g_tr):
    clf = LogisticRegression(C=4.0, max_iter=5000)
    w = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=False)
    clf.fit(R11.song_matrix(tr_blocks), y_tr, sample_weight=w)
    if list(clf.classes_) != list(R24.CLASSES):
        raise ValueError('linear classes mismatch')
    return clf.predict_log_proba(R11.song_matrix(te_blocks))


def fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y_tr, g_tr, seed: int):
    # Inner 3-fold artist-stratified lyrics OOF log-probabilities (zero artist leakage)
    inner_folds = R24.artist_stratified_splits(y_tr, g_tr, repeat=seed, n_splits=3)
    oof_lyr = np.zeros((len(y_tr), len(R24.CLASSES)), dtype=np.float32)
    for itr, ite in inner_folds:
        if np.intersect1d(g_tr[itr], g_tr[ite]).size:
            raise ValueError('inner lyrics fold artist overlap')
        clf_in = LogisticRegression(C=4.0, max_iter=5000)
        w_in = R24.compute_sample_weights(y_tr[itr], g_tr[itr], alpha=1.0, genre_balanced=False)
        clf_in.fit(lyr_tr[itr], y_tr[itr], sample_weight=w_in)
        oof_lyr[ite] = clf_in.predict_log_proba(lyr_tr[ite])

    clf_full = LogisticRegression(C=4.0, max_iter=5000)
    w_full = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=False)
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


class FusionMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def fit_predict_mlp_logp(tr_blocks, te_blocks, y_tr, g_tr, seed: int, device: torch.device, epochs: int = 25):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    X_tr = R11.song_matrix(tr_blocks).toarray().astype(np.float32)
    X_te = R11.song_matrix(te_blocks).toarray().astype(np.float32)
    y_idx = np.array([CLASS_TO_IDX[c] for c in y_tr], dtype=np.int64)
    w = R24.compute_sample_weights(y_tr, g_tr, alpha=1.0, genre_balanced=False).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_idx), torch.from_numpy(w))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=128, shuffle=True, generator=gen)

    model = FusionMLP(X_tr.shape[1], len(R24.CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(reduction='none')

    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = (loss_fn(logits, yb) * wb).mean()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        logits_te = []
        for start in range(0, len(X_te), 512):
            xb = torch.from_numpy(X_te[start:start + 512]).to(device)
            logits_te.append(torch.log_softmax(model(xb), dim=1).cpu().numpy())
    return np.vstack(logits_te)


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
    rng = np.random.default_rng(0)
    n_groups = 24  # 3 per class
    g, y, tags = [], [], []
    gid = 0
    for c in R24.CLASSES:
        for _ in range(6):
            for _ in range(3):
                g.append(gid)
                y.append(c)
                tags.append(f'{c.replace(" ", "_")}, word_{gid % 5}, common')
            gid += 1
    g = np.asarray(g)
    y = np.asarray(y)
    tags = np.asarray(tags)
    x = rng.normal(size=(len(y), 12))
    tr_i, te_i = R24.artist_stratified_splits(y, g, repeat=0, n_splits=3)[0]
    lyr_tr, lyr_te = R25.lyrics_blocks(tags[tr_i], tags[te_i])
    lyr_tr, lyr_te = R26.apply_artist_idf(lyr_tr, lyr_te, g[tr_i])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    lp_lin = fit_predict_linear_logp({'lyrics': lyr_tr, 'audio': x[tr_i]}, {'lyrics': lyr_te, 'audio': x[te_i]}, y[tr_i], g[tr_i])
    lp_xgb = fit_predict_xgb_logp(x[tr_i], x[te_i], lyr_tr, lyr_te, y[tr_i], g[tr_i], seed=0)
    lp_mlp = fit_predict_mlp_logp({'lyrics': lyr_tr, 'audio': x[tr_i]}, {'lyrics': lyr_te, 'audio': x[te_i]}, y[tr_i], g[tr_i], seed=0, device=device, epochs=3)
    for lp in (lp_lin, lp_xgb, lp_mlp):
        assert lp.shape == (len(te_i), len(R24.CLASSES))
        assert np.isfinite(lp).all()
        np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-4)
    print(f'Round 28 selftest passed (device={device})', flush=True)


def final():
    if RESULT.exists():
        raise SystemExit('Round 28 already has results')
    started = time.monotonic()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'

    hist26 = json.loads(HIST_R26.read_text(encoding='utf-8'))
    source_paths = [
        'data/train_features.csv', 'data/train_labels.csv',
        'data/valid_features.csv', 'data/valid_labels.csv',
        'data/test_features.csv', 'data/test_labels.csv',
        'outputs/round9_groups.csv', 'outputs/round26_results.json',
        'scripts/round11.py', 'scripts/round15.py',
        'scripts/round24.py', 'scripts/round25.py', 'scripts/round26.py',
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

    for repeat in REPEATS:
        folds = R24.artist_stratified_splits(y, groups, repeat=repeat, n_splits=5)
        preds = np.full((len(df), len(MODELS)), -1, dtype=np.int64)
        pooled = np.full((len(df), len(MODELS)), -1, dtype=np.int64)

        for fold_idx, (tr, te) in enumerate(folds):
            if np.intersect1d(groups[tr], groups[te]).size or (preds[te] >= 0).any():
                raise ValueError('artist or song overlap across folds')
            seed = repeat * 10 + fold_idx

            lyr_song_tr, lyr_song_te = R25.lyrics_blocks(df['tags'].iloc[tr], df['tags'].iloc[te])
            lyr_tr, lyr_te = R26.apply_artist_idf(lyr_song_tr, lyr_song_te, groups[tr])
            num_tr, num_te = R25.transform_continuous(
                'yeo_johnson', x_audio[tr], x_audio[te], dur[tr], dur[te]
            )
            tr_blocks = {'lyrics': lyr_tr, 'audio': num_tr}
            te_blocks = {'lyrics': lyr_te, 'audio': num_te}

            lp_lin = fit_predict_linear_logp(tr_blocks, te_blocks, y[tr], groups[tr])
            lp_xgb = fit_predict_xgb_logp(num_tr, num_te, lyr_tr, lyr_te, y[tr], groups[tr], seed=seed)
            lp_mlp = fit_predict_mlp_logp(tr_blocks, te_blocks, y[tr], groups[tr], seed=seed, device=device, epochs=25)
            lp_blend = (lp_lin + lp_xgb + lp_mlp) / 3.0

            for idx, lp in enumerate((lp_lin, lp_xgb, lp_mlp, lp_blend)):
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

        # Gate against Round 26 repr_bundle on every repeat
        exp = hist26['per_repeat']['repr_bundle'][repeat]
        act = per_repeat['linear_repr'][-1]
        for m in R24.METRICS:
            if abs(act[m] - exp[m]) >= 1e-12:
                raise ValueError(f'Round 26 repr_bundle gate mismatch on repeat {repeat} {m}: {act[m]} vs {exp[m]}')
        for c in R24.CLASSES:
            if abs(act['recall'][c] - exp['recall'][c]) >= 1e-12:
                raise ValueError(f'Round 26 repr_bundle gate mismatch on repeat {repeat} recall[{c}]')

        all_correct.append((R24.CLASSES[preds] == y[:, None]).astype(float))
        row_str = ', '.join(
            f'{n}: bacc={per_repeat[n][-1]["song_bacc"]:.2%} acc={per_repeat[n][-1]["song_acc"]:.2%}'
            for n in MODELS
        )
        print(f'Repeat {repeat + 1}/5 (R26 gate OK): {row_str}', flush=True)

    mean_correct = np.mean(all_correct, axis=0)
    comparisons = paired_bootstrap(y, groups, mean_correct)

    summary = {}
    for name in MODELS:
        rows = per_repeat[name]
        summary[name] = {m: float(np.mean([r[m] for r in rows])) for m in R24.METRICS}
        summary[name]['recall'] = {
            c: float(np.mean([r['recall'][c] for r in rows])) for c in R24.CLASSES
        }

    base_bacc = [r['song_bacc'] for r in per_repeat['linear_repr']]
    base_acc = [r['song_acc'] for r in per_repeat['linear_repr']]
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
            'bacc_gain_ge_1pt': bacc_delta >= 0.01,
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
        selected = 'linear_repr'

    if any(file_sha256(ROOT / p) != d for p, d in hashes.items()):
        raise ValueError('a source changed during the experiment')

    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - started,
        'sklearn_version': sklearn.__version__,
        'xgboost_version': xgb.__version__,
        'torch_version': torch.__version__,
        'device': device_name,
        'cohort': hist26['cohort'],
        'round26_repr_bundle_gate_passed': True,
        'family_coverage': 0.95,
        'bonferroni_interval_coverage': 1.0 - 0.05 / 6.0,
        'sha256': hashes,
        'per_repeat': per_repeat,
        'summary': summary,
        'comparisons_vs_linear_repr': decisions,
        'passing_candidates': passing,
        'selected': selected,
    }
    encoded = json.dumps(result, allow_nan=False, indent=2) + '\n'
    with RESULT.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'Done in {result["seconds"]:.1f}s. Selected: {selected}. Passing: {passing}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('selftest', 'final'))
    (selftest if parser.parse_args().stage == 'selftest' else final)()
