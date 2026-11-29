"""Controlled experiments explaining why the earlier notebooks plateaued (~45-52 % test).

Rules that keep this honest (no hindsight tuning):
  * each experiment changes ONE factor and is repeated over several seeds;
  * every result is reported on BOTH valid and test - a factor only "counts"
    when both held-out splits move the same way;
  * nothing here feeds back into train.py's hyper-parameters.

Sections
  0. distribution shift  - adversarial validation train/valid/test
  1. scaler bug          - replica of nn_audio_comet.ipynb (per-split vs train-fitted scaler)
  2. text factors        - truncation to 150 tokens, adding titles
  3. fusion              - audio vs text vs audio+text vs audio+text+title (same MLP)
  4. uncertainty         - bootstrap CI of the final test accuracy

Run:  uv run ablation.py
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import train as T

warnings.filterwarnings("ignore")
DEV = T.DEVICE
OUT = T.ROOT / "outputs"
N_OLD_SEEDS, N_NEW_SEEDS = 8, 5


def fmt(xs) -> str:
    xs = np.asarray(xs)
    return f"{xs.mean():.3f} ± {xs.std():.3f}"


def class_mix_acc(y_true, y_pred, target_counts: np.ndarray) -> float:
    """Accuracy this split WOULD have if its class mix matched `target_counts` (per-class recall re-weighted)."""
    recall = np.array([(y_pred[y_true == c] == c).mean() for c in range(len(target_counts))])
    return float((recall * target_counts).sum() / target_counts.sum())


# ----------------------------------------------------------------------------- 0. shift
def adversarial_auc(A: np.ndarray, B: np.ndarray, model) -> float:
    """5-fold AUC of a classifier telling A from B. 0.5 = indistinguishable."""
    X = sp.vstack([A, B]).tocsr() if sp.issparse(A) else np.vstack([A, B])
    z = np.r_[np.zeros(A.shape[0]), np.ones(B.shape[0])]
    p = cross_val_predict(model, X, z, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(z, p))


def section_shift(splits, feats):
    print("\n[0] distribution shift (adversarial validation AUC, 0.5 = same distribution)")
    tree = lambda: xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.5, device=DEV, tree_method="hist")
    lin = lambda: LogisticRegression(C=1.0, max_iter=3000)
    out = {}
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        out[f"{a}_vs_{b}"] = {
            "audio_meta": round(adversarial_auc(feats[a]["raw"], feats[b]["raw"], tree()), 3),
            "tags": round(adversarial_auc(feats[a]["tags"], feats[b]["tags"], lin()), 3),
        }
        print(f"  {a:>5s} vs {b:<5s}  audio+meta AUC={out[f'{a}_vs_{b}']['audio_meta']:.3f}   "
              f"tags AUC={out[f'{a}_vs_{b}']['tags']:.3f}")
    cols = T.AUDIO + T.NUM_META
    ks = {c: ks_2samp(splits["train"][c], splits["test"][c]) for c in cols}
    n_sig = int(sum(r.pvalue < 0.001 for r in ks.values()))
    top = sorted(ks.items(), key=lambda kv: kv[1].pvalue)[:5]
    print(f"  KS test train vs test: {n_sig}/{len(cols)} numeric columns differ at p<0.001; "
          f"largest: {', '.join(f'{c}(D={r.statistic:.2f})' for c, r in top)}")
    out["ks_train_vs_test_sig_cols"] = n_sig
    return out


# ----------------------------------------------------------------------------- 1. scaler bug
class OldMLP(nn.Module):
    """nn_audio_comet.ipynb: Dense(900,elu)-Dropout(.1)-BN-Dense(550,elu)-Dropout(.4)-BN-Dense(8)."""

    def __init__(self, d_in: int):
        super().__init__()
        bn = lambda n: nn.BatchNorm1d(n, momentum=0.01, eps=1e-3)  # Keras BN defaults
        self.net = nn.Sequential(nn.Linear(d_in, 900), nn.ELU(), nn.Dropout(0.1), bn(900),
                                 nn.Linear(900, 550), nn.ELU(), nn.Dropout(0.4), bn(550),
                                 nn.Linear(550, 8))

    def forward(self, x):
        return self.net(x)


def train_old(Xtr, ytr, Xva, yva, seed):
    """Notebook settings: Adam 1e-3, batch 64, <=40 epochs, balanced class weights,
    EarlyStopping(val_loss, patience=5) on the official valid WITHOUT restoring best
    weights, ReduceLROnPlateau(0.7, patience=2, min_lr=1e-4)."""
    torch.manual_seed(seed)
    w = torch.tensor(compute_class_weight("balanced", classes=np.arange(8), y=ytr.cpu().numpy()),
                     dtype=torch.float32, device=DEV)
    m = OldMLP(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.7, patience=2, min_lr=1e-4)
    ce = nn.CrossEntropyLoss(reduction="none")
    best, bad = float("inf"), 0
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(40):
        m.train()
        perm = torch.randperm(len(Xtr), device=DEV, generator=gen)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            (ce(m(Xtr[idx]), ytr[idx]) * w[ytr[idx]]).mean().backward()  # Keras class_weight semantics
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = ((ce(m(Xva), yva) * w[yva]).mean()).item()
        sched.step(vl)
        if vl < best:
            best, bad = vl, 0
        else:
            bad += 1
            if bad >= 5:
                break
    return m


def section_scaler(splits, y):
    print(f"\n[1] scaler bug - replica of the audio MLP notebook ({N_OLD_SEEDS} seeds)")
    raw = {k: v[T.AUDIO].to_numpy(np.float64) for k, v in splits.items()}
    tr_scaler = StandardScaler().fit(raw["train"])
    modes = {
        "per-split fit (old notebooks)": {k: StandardScaler().fit_transform(v) for k, v in raw.items()},
        "train-fitted (correct)": {k: tr_scaler.transform(v) for k, v in raw.items()},
    }
    out = {}
    for name, Xs in modes.items():
        g = {k: torch.tensor(v, dtype=torch.float32, device=DEV) for k, v in Xs.items()}
        yg = {k: torch.tensor(v, dtype=torch.long, device=DEV) for k, v in y.items()}
        va_acc, te_acc = [], []
        for s in range(N_OLD_SEEDS):
            m = train_old(g["train"], yg["train"], g["valid"], yg["valid"], seed=s)
            with torch.no_grad():
                va_acc.append(accuracy_score(y["valid"], m(g["valid"]).argmax(1).cpu().numpy()))
                te_acc.append(accuracy_score(y["test"], m(g["test"]).argmax(1).cpu().numpy()))
        out[name] = {"valid": [float(a) for a in va_acc], "test": [float(a) for a in te_acc]}
        print(f"  {name:<30s} valid {fmt(va_acc)}   test {fmt(te_acc)}")
    return out


# ----------------------------------------------------------------------------- 2. text
def section_text(splits, y):
    print("\n[2] text factors - logistic regression, deterministic")
    first150 = lambda s: ", ".join(T.split_tags(s)[:150])  # ktrain maxlen=150 keeps the first 150 word ids
    title_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=8000,
                                sublinear_tf=True).fit(splits["train"]["title"].str.lower())
    variants = {"tags, first 150 words (old maxlen)": (first150, False),
                "tags, all words": (lambda s: s, False),
                "tags + title char n-grams": (lambda s: s, True)}
    out = {}
    for name, (prep, use_title) in variants.items():
        vec = TfidfVectorizer(tokenizer=T.split_tags, token_pattern=None, lowercase=False, min_df=2,
                              sublinear_tf=True).fit(splits["train"]["tags"].map(prep))

        def X(k):
            m = vec.transform(splits[k]["tags"].map(prep))
            return sp.hstack([m, title_vec.transform(splits[k]["title"].str.lower())]).tocsr() if use_title else m

        clf = LogisticRegression(C=4.0, max_iter=5000, class_weight="balanced").fit(X("train"), y["train"])
        out[name] = {k: float(accuracy_score(y[k], clf.predict(X(k)))) for k in ("valid", "test")}
        print(f"  {name:<36s} valid {out[name]['valid']:.3f}   test {out[name]['test']:.3f}")
    return out


# ----------------------------------------------------------------------------- 3. fusion
def section_fusion(feats, y):
    print(f"\n[3] fusion - same MLP as train.py, {N_NEW_SEEDS} seeds, early stopping on a 10% slice of train")
    inner_tr, inner_es = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=0)
                              .split(np.zeros(len(y["train"])), y["train"]))
    variants = {"audio+meta": ("num",), "tags": ("tags",), "audio+meta+tags": ("num", "tags"),
                "audio+meta+tags+title": ("num", "tags", "title")}
    test_counts = np.bincount(y["test"], minlength=8)
    out = {}
    for name, keys in variants.items():
        def dense(k):
            parts = [feats[k][c].toarray() if sp.issparse(feats[k][c]) else feats[k][c] for c in keys]
            return torch.tensor(np.hstack(parts), dtype=torch.float32, device=DEV)

        g = {k: dense(k) for k in ("train", "valid", "test")}
        yt = torch.tensor(y["train"], dtype=torch.long, device=DEV)
        tr, es = torch.tensor(inner_tr, device=DEV), torch.tensor(inner_es, device=DEV)
        single = {"valid": [], "test": []}
        ens = {k: np.zeros((len(y[k]), 8)) for k in ("valid", "test")}
        for s in range(N_NEW_SEEDS):
            m = T.train_mlp(g["train"][tr], yt[tr], g["train"][es], yt[es], 8, seed=s)
            with torch.no_grad():
                for k in ("valid", "test"):
                    p = torch.softmax(m(g[k]), 1).cpu().numpy()
                    single[k].append(accuracy_score(y[k], p.argmax(1)))
                    ens[k] += p / N_NEW_SEEDS
        out[name] = {
            "valid_single": [float(a) for a in single["valid"]], "test_single": [float(a) for a in single["test"]],
            "valid_ensemble": float(accuracy_score(y["valid"], ens["valid"].argmax(1))),
            "test_ensemble": float(accuracy_score(y["test"], ens["test"].argmax(1))),
            "valid_reweighted_to_test_mix": class_mix_acc(y["valid"], ens["valid"].argmax(1), test_counts),
        }
        o = out[name]
        print(f"  {name:<22s} single: valid {fmt(single['valid'])} test {fmt(single['test'])} | "
              f"{N_NEW_SEEDS}-seed ens: valid {o['valid_ensemble']:.3f} test {o['test_ensemble']:.3f} | "
              f"valid@test-mix {o['valid_reweighted_to_test_mix']:.3f}")
    return out


# ----------------------------------------------------------------------------- 4. uncertainty
def section_ci():
    path = OUT / "test_predictions_train.csv"
    if not path.exists():
        print("\n[4] skipped - run train.py first")
        return {}
    df = pd.read_csv(path)
    correct = (df["genre"] == df["predicted"]).to_numpy()
    rng = np.random.default_rng(0)
    boots = correct[rng.integers(0, len(correct), (10000, len(correct)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"\n[4] final model test accuracy {correct.mean():.3f}, 95% bootstrap CI [{lo:.3f}, {hi:.3f}] (n={len(correct)})")
    return {"test_acc": float(correct.mean()), "ci95": [float(lo), float(hi)]}


def main():
    splits = {k: T.load_split(k) for k in ("train", "valid", "test")}
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}
    f = T.build_features(splits["train"], {"valid": splits["valid"], "test": splits["test"]})
    feats = {"train": f["pool"], "valid": f["valid"], "test": f["test"]}
    report = {"shift": section_shift(splits, feats), "scaler": section_scaler(splits, y),
              "text": section_text(splits, y), "fusion": section_fusion(feats, y), "final_ci": section_ci()}
    (OUT / "ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {OUT / 'ablation.json'}")


if __name__ == "__main__":
    main()
