"""Round 11 (screen): artist-level model and artist-weighted training.

Pre-registration: docs/preregistration_round11.md. Train only, CPU only.
Reads data/train_features.csv, data/train_labels.csv, the train rows of
outputs/round9_groups.csv and outputs/round10_results.json (gate). No artist
names and no valid/test files are read.

    python -I scripts/round11.py smoke
    python -I scripts/round11.py final
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler, normalize

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
PREREG = ROOT / 'docs/preregistration_round11.md'
OUT = ROOT / 'outputs'

PRIMARY = ['B', 'AL', 'W']
C_GRID = [0.25, 1.0, 4.0]
PASS_DELTA = 0.03
PASS_REPEATS = 4
SIZE_BINS = [(1, 1, '1'), (2, 4, '2-4'), (5, 9, '5-9'), (10, 10**9, '>=10')]
METRICS = ['song_acc', 'song_bacc', 'merged_acc', 'merged_bacc']


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load() -> pd.DataFrame:
    feats = pd.read_csv(ROOT / 'data/train_features.csv')
    labels = pd.read_csv(ROOT / 'data/train_labels.csv')
    groups = pd.read_csv(ROOT / 'outputs/round9_groups.csv')
    groups = groups.loc[groups.split == 'train', ['trackID', 'group']]
    df = (feats.merge(labels, on='trackID', how='left', validate='1:1')
               .merge(groups, on='trackID', how='left', validate='1:1'))
    for col in ['genre', 'group']:
        if df[col].isna().any():
            raise SystemExit(f'{df[col].isna().sum()} train songs have no {col}')
    df['tags'] = df['tags'].fillna('')
    return df


def split_tags(s: str) -> list[str]:
    return [w.strip() for w in s.split(',') if w.strip()]


def song_blocks(tr: pd.DataFrame, te: pd.DataFrame, vect_cols: list[str]):
    """Same blocks as round 10 (audio, lyrics), fitted on the training part only."""
    lyr = TfidfVectorizer(tokenizer=split_tags, token_pattern=None, lowercase=False, min_df=2, sublinear_tf=True)
    sc = RobustScaler().fit(tr[vect_cols])
    scale = 1 / np.sqrt(len(vect_cols))
    btr = {'lyrics': lyr.fit_transform(tr.tags), 'audio': np.clip(sc.transform(tr[vect_cols]), -5, 5) * scale}
    bte = {'lyrics': lyr.transform(te.tags), 'audio': np.clip(sc.transform(te[vect_cols]), -5, 5) * scale}
    return btr, bte


def song_matrix(b: dict):
    # identical operations to round 10's stack() for {'audio': 1.0, 'lyrics': 1.0}
    return hstack([csr_matrix(b['audio']) * 1.0, b['lyrics'] * 1.0]).tocsr()


def aggregate(b: dict, groups: np.ndarray):
    """One row per group: mean lyrics TF-IDF (L2-normalised), audio mean and std."""
    codes, uniq = pd.factorize(groups)
    n = np.bincount(codes)
    G = csr_matrix((1.0 / n[codes], (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    lyr = normalize(G @ b['lyrics'])
    mean = G @ b['audio']
    std = np.sqrt(np.maximum(G @ (b['audio'] ** 2) - mean ** 2, 0.0))
    X = hstack([csr_matrix(mean), csr_matrix(std), lyr]).tocsr()
    return X, codes, uniq


def merged_pred(logp: np.ndarray, groups: np.ndarray) -> np.ndarray:
    g = pd.DataFrame(logp)
    g['group'] = groups
    return g.groupby('group').transform('mean').values.argmax(1)


def fit_predict(cfg: str, C: float, btr, bte, ytr, gtr, gte, classes):
    """Return (per-song class index or None, merged class index) for the held-out part."""
    if cfg in ('B', 'W'):
        clf = LogisticRegression(C=C, max_iter=5000)
        if cfg == 'W':
            codes, _ = pd.factorize(gtr)
            w = 1.0 / np.bincount(codes)[codes]
            clf.fit(song_matrix(btr), ytr, sample_weight=w * len(w) / w.sum())
        else:
            clf.fit(song_matrix(btr), ytr)
        assert list(clf.classes_) == list(classes)
        logp = clf.predict_log_proba(song_matrix(bte))
        return logp.argmax(1), merged_pred(logp, gte), logp
    if cfg == 'AL':
        Xtr, ctr, utr = aggregate(btr, gtr)
        ylab = pd.Series(ytr).groupby(ctr).agg(lambda s: s.unique())
        assert all(len(v) == 1 for v in ylab), 'training group with more than one genre'
        clf = LogisticRegression(C=C, max_iter=5000)
        clf.fit(Xtr, np.array([v[0] for v in ylab]))
        assert list(clf.classes_) == list(classes)
        Xte, cte, _ = aggregate(bte, gte)
        return None, clf.predict_proba(Xte).argmax(1)[cte], None
    raise ValueError(cfg)


def inner_select(cfg, tr, ytr, gtr, vect_cols, classes, n_inner, seed):
    cv = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    scores = {C: [] for C in C_GRID}
    for itr, ite in cv.split(tr, ytr, gtr):
        btr, bte = song_blocks(tr.iloc[itr], tr.iloc[ite], vect_cols)
        for C in C_GRID:
            _, merged, _ = fit_predict(cfg, C, btr, bte, ytr[itr], gtr[itr], gtr[ite], classes)
            scores[C].append(accuracy_score(ytr[ite], classes[merged]))
    best = None
    for C in C_GRID:  # ascending, strict > keeps the smaller C on ties
        if best is None or np.mean(scores[C]) > np.mean(scores[best]):
            best = C
    return best


def run(df, y, repeats, n_splits, n_inner, log):
    vect_cols = [c for c in df.columns if c.startswith('vect_')]
    classes = np.unique(y)
    groups = df.group.values
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).values
    names = PRIMARY + [c + '_Cg' for c in PRIMARY]
    res = {c: [] for c in names}
    chosen = {c: [] for c in PRIMARY}
    for r in repeats:
        song = {c: np.full(len(df), -1) for c in names}
        merged = {c: np.full(len(df), -1) for c in names}
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
        for k, (itr, ite) in enumerate(cv.split(df, y, groups)):
            assert not set(groups[itr]) & set(groups[ite]), 'group leaked across folds'
            tr = df.iloc[itr]
            btr, bte = song_blocks(tr, df.iloc[ite], vect_cols)
            for c in PRIMARY:
                s, m, _ = fit_predict(c, 1.0, btr, bte, y[itr], groups[itr], groups[ite], classes)
                merged[c][ite] = m
                if s is not None:
                    song[c][ite] = s
            for c in PRIMARY:
                C = inner_select(c, tr, y[itr], groups[itr], vect_cols, classes, n_inner, 100 + r)
                chosen[c].append(C)
                s, m, _ = fit_predict(c, C, btr, bte, y[itr], groups[itr], groups[ite], classes)
                merged[c + '_Cg'][ite] = m
                if s is not None:
                    song[c + '_Cg'][ite] = s
            log(f'repeat {r} fold {k} done; chosen C ' + ', '.join(f'{c}={chosen[c][-1]}' for c in PRIMARY))
        for c in names:
            assert (merged[c] >= 0).all()
            row = {'repeat': r,
                   'merged_acc': accuracy_score(y, classes[merged[c]]),
                   'merged_bacc': balanced_accuracy_score(y, classes[merged[c]])}
            if (song[c] >= 0).all():
                row['song_acc'] = accuracy_score(y, classes[song[c]])
                row['song_bacc'] = balanced_accuracy_score(y, classes[song[c]])
            for lo, hi, lab in SIZE_BINS:
                sel = (size >= lo) & (size <= hi)
                row[f'merged_acc_size_{lab}'] = accuracy_score(y[sel], classes[merged[c][sel]]) if sel.any() else None
            res[c].append(row)
    bins = {lab: {'songs': int(((size >= lo) & (size <= hi)).sum()),
                  'groups': int(pd.Series(groups[(size >= lo) & (size <= hi)]).nunique())}
            for lo, hi, lab in SIZE_BINS}
    return res, chosen, bins


def gate(res) -> None:
    ref = json.loads((OUT / 'round10_results.json').read_text(encoding='utf-8'))['per_repeat']['B']
    for a, b in zip(res['B'], ref):
        for m in METRICS:
            if abs(a[m] - b[m]) > 1e-12:
                raise SystemExit(f'gate failed: B {m} repeat {a["repeat"]}: {a[m]} vs round 10 {b[m]}')


def summarise(res, chosen, bins) -> dict:
    summ = {}
    for c, rows in res.items():
        summ[c] = {}
        for m in rows[0]:
            if m == 'repeat' or rows[0][m] is None:
                continue
            v = [r[m] for r in rows]
            summ[c][m] = {'mean': float(np.mean(v)), 'min': float(np.min(v)), 'max': float(np.max(v))}
    deltas, verdict = {}, {}
    for c in res:
        if c == 'B':
            continue
        d = [res[c][i]['merged_acc'] - res['B'][i]['merged_acc'] for i in range(len(res['B']))]
        db = [res[c][i]['merged_bacc'] - res['B'][i]['merged_bacc'] for i in range(len(res['B']))]
        deltas[c] = {'merged_acc': d, 'merged_bacc': db}
        verdict[c] = {'mean_delta_merged_acc': float(np.mean(d)), 'repeats_positive': int(sum(x > 0 for x in d)),
                      'pass': bool(np.mean(d) >= PASS_DELTA and sum(x > 0 for x in d) >= PASS_REPEATS)}
    chosen_counts = {c: {str(C): int(sum(x == C for x in v)) for C in C_GRID} for c, v in chosen.items()}
    return {'summary': summ, 'deltas_vs_B': deltas, 'verdict': verdict, 'chosen_C_counts': chosen_counts,
            'size_bins': bins}


def write_summary(out: dict, path: Path) -> None:
    s, v = out['summary'], out['verdict']
    f = lambda c, m: f"{s[c][m]['mean']:.4f} [{s[c][m]['min']:.4f}, {s[c][m]['max']:.4f}]" if m in s[c] else '—'
    lines = ['# 第 11 輪（篩選）：歌手層級模型與按歌手加權（只用 train）', '',
             '代理模型 L（logistic regression，CPU），5×5 StratifiedGroupKFold（與第 10 輪相同的折），'
             '分組為第 9 輪的 train 群號。不讀歌手名字、不讀 valid／test。登記：`docs/preregistration_round11.md`。', '',
             '守門：B 逐 repeat 重現第 10 輪（通過）。', '',
             '| 配置 | 逐首 acc | 合併 acc | 合併 bacc |', '|---|---|---|---|']
    for c in s:
        lines.append(f"| {c} | {f(c, 'song_acc')} | {f(c, 'merged_acc')} | {f(c, 'merged_bacc')} |")
    lines += ['', '平均 [最小, 最大]，5 個 repeat。AL 每群只有一個答案，沒有逐首分數。', '',
              '| 相對 B | 合併 acc | 合併 bacc | 合併 acc > 0 的 repeat | 判定 |', '|---|---|---|---|---|']
    for c, d in out['deltas_vs_B'].items():
        lines.append(f"| {c} − B | {np.mean(d['merged_acc'])*100:+.2f} pt | {np.mean(d['merged_bacc'])*100:+.2f} pt | "
                     f"{v[c]['repeats_positive']}/5 | {'通過' if v[c]['pass'] else '不通過'} |")
    lines += ['', '巢狀選到的 C（25 個外層折）：' + '；'.join(
        f"{c}: " + ', '.join(f'C={k}×{n}' for k, n in cnt.items()) for c, cnt in out['chosen_C_counts'].items()), '',
        '依每群歌數分層的合併 acc（5 個 repeat 平均）：', '',
        '| 每群歌數 | 歌曲數 | 群數 | B | AL | W |', '|---|---|---|---|---|---|']
    for lab, info in out['size_bins'].items():
        k = f'merged_acc_size_{lab}'
        lines.append(f"| {lab} | {info['songs']} | {info['groups']} | " +
                     ' | '.join(f"{s[c][k]['mean']:.4f}" for c in PRIMARY) + ' |')
    main = [c for c in PRIMARY if c != 'B']
    lines += ['', f"**判定（登記 §6，主要比較）**：" + '；'.join(
        f"{c} − B 合併 acc {v[c]['mean_delta_merged_acc']*100:+.2f} pt、{v[c]['repeats_positive']}/5 → "
        f"{'通過' if v[c]['pass'] else '不通過'}" for c in main) +
        f"（門檻 ≥ +{PASS_DELTA*100:.1f} pt 且 ≥ {PASS_REPEATS}/5）。", '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['smoke', 'final'])
    args = ap.parse_args()
    df = load()
    y = df.genre.values
    t0 = time.time()
    log_lines = []

    def log(msg):
        line = f'[{time.time() - t0:7.1f}s] {msg}'
        print(line, flush=True)
        log_lines.append(line)

    meta = {'stage': args.stage, 'started_utc': datetime.now(timezone.utc).isoformat(),
            'prereg_sha256': sha256(PREREG), 'script_sha256': sha256(Path(__file__)),
            'n_songs': int(len(df)), 'n_groups': int(df.group.nunique()), 'python': sys.version.split()[0]}
    log(json.dumps(meta, ensure_ascii=False))

    if args.stage == 'smoke':
        rng = np.random.default_rng(12345)
        g = df.groupby('group').genre.first()
        fake = pd.Series(rng.permutation(g.values), index=g.index)
        res, chosen, _ = run(df, df.group.map(fake).values, repeats=[0], n_splits=2, n_inner=2, log=log)
        for c, rows in res.items():
            print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[0].items()})
        print('chosen', chosen)
        print('smoke ok (group-shuffled labels, no files written)')
        return

    res, chosen, bins = run(df, y, repeats=[0, 1, 2, 3, 4], n_splits=5, n_inner=3, log=log)
    gate(res)
    log('gate passed: B reproduces round 10')
    out = {'meta': meta, 'per_repeat': res, **summarise(res, chosen, bins),
           'finished_utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.time() - t0}
    (OUT / 'round11_results.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    write_summary(out, OUT / 'round11_summary.md')
    (OUT / 'round11_log.txt').write_text('\n'.join(log_lines) + '\n', encoding='utf-8')
    print((OUT / 'round11_summary.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
