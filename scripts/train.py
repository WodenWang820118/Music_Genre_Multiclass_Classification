"""Music genre classification: GPU-trained stacked ensemble.

Pipeline
  1. Features (all transforms fitted on the training split only):
       - audio vectors + numeric meta, quantile-normalised (robust to outliers)
       - key / mode / time_signature one-hot
       - lyrics tags TF-IDF (tags are a bag of stemmed words, not a sequence)
       - title character n-gram TF-IDF (language, "Remix", "Live", ...)
  2. Level-1 models, 5-fold out-of-fold (OOF) on the training pool:
       text_lr    logistic regression on tags + title
       xgb_audio  XGBoost (CUDA) on audio + meta
       mlp_all    PyTorch MLP (CUDA) on every feature, several seeds per fold
  3. Level-2 models on the OOF probabilities:
       xgb_stack  XGBoost (CUDA) on audio + meta + text_lr OOF probabilities
       final      multinomial LR stacker over all OOF probabilities  <- headline model
  4. Hyper-parameters are chosen by CV on the training pool only. The valid and
     test splits are never used for fitting or selection, so both are honest
     held-out estimates.

Usage
  python train.py                       # train on train, report valid + test
  python train.py --pool train+valid    # refit on train+valid, report test only
  python train.py --tune 20             # GPU random search for XGBoost first
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, QuantileTransformer
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]  # repository root (this file lives in scripts/)
DATA = ROOT / "data"
AUDIO = [f"vect_{i}" for i in range(1, 149)]
NUM_META = ["loudness", "tempo", "duration"]
CAT_META = ["key", "mode", "time_signature"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_split(name: str) -> pd.DataFrame:
    x = pd.read_csv(DATA / f"{name}_features.csv")
    y = pd.read_csv(DATA / f"{name}_labels.csv")
    df = x.merge(y, on="trackID", how="inner", validate="one_to_one")
    assert len(df) == len(x) == len(y), f"{name}: features/labels do not align"
    df["tags"] = df["tags"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def split_tags(s: str) -> list[str]:
    # Tags are "word, word, word": each word appears once, order is the global
    # vocabulary index, so this is a set of words rather than a sentence.
    return [t for t in s.split(", ") if t]


def build_features(pool: pd.DataFrame, others: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Fit every transform on `pool` only, then apply it to pool and the other splits."""
    num_cols = AUDIO + NUM_META
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
    qt.fit(pool[num_cols].to_numpy(np.float64))
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(pool[CAT_META].astype(str))
    tags_vec = TfidfVectorizer(tokenizer=split_tags, token_pattern=None, lowercase=False,
                               min_df=2, sublinear_tf=True).fit(pool["tags"])
    title_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3,
                                max_features=8000, sublinear_tf=True).fit(pool["title"].str.lower())

    def transform(df: pd.DataFrame) -> dict:
        num = np.hstack([qt.transform(df[num_cols].to_numpy(np.float64)),
                         ohe.transform(df[CAT_META].astype(str))]).astype(np.float32)
        raw = df[num_cols + CAT_META].to_numpy(np.float32)  # trees need no scaling
        tags = tags_vec.transform(df["tags"]).astype(np.float32)
        title = title_vec.transform(df["title"].str.lower()).astype(np.float32)
        return {"num": num, "raw": raw, "tags": tags, "title": title,
                "text": sp.hstack([tags, title]).tocsr()}

    feats = {"pool": transform(pool)}
    feats.update({k: transform(v) for k, v in others.items()})
    print(f"features: num={feats['pool']['num'].shape[1]}  raw={feats['pool']['raw'].shape[1]}  "
          f"tags={len(tags_vec.vocabulary_)}  title={len(title_vec.vocabulary_)}")
    return feats


# ----------------------------------------------------------------------------- models
def fit_text_lr(X, y, tr, va, evals, C=4.0):
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
    clf.fit(X["text"][tr], y[tr])
    return clf.predict_proba(X["text"][va]), {k: clf.predict_proba(e["text"]) for k, e in evals.items()}


XGB_PARAMS = dict(max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.5,
                  min_child_weight=3, reg_lambda=2.0, reg_alpha=0.0)


def make_fit_xgb(keys: tuple[str, ...], params: dict | None = None, seed: int = 0):
    params = {**XGB_PARAMS, **(params or {})}

    def matrix(d):
        return np.hstack([d[k] for k in keys])

    def fit(X, y, tr, va, evals):
        Xm = matrix(X)
        clf = xgb.XGBClassifier(objective="multi:softprob", n_estimators=4000, tree_method="hist",
                                device=DEVICE, early_stopping_rounds=150, eval_metric="mlogloss",
                                random_state=seed, **params)
        clf.fit(Xm[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]),
                eval_set=[(Xm[va], y[va])],
                sample_weight_eval_set=[compute_sample_weight("balanced", y[va])], verbose=False)
        return clf.predict_proba(Xm[va]), {k: clf.predict_proba(matrix(e)) for k, e in evals.items()}

    return fit


class MLP(nn.Module):
    def __init__(self, d_in: int, n_cls: int, h1=512, h2=256, p_in=0.25, p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p_in),
            nn.Linear(d_in, h1), nn.BatchNorm1d(h1), nn.GELU(), nn.Dropout(p),
            nn.Linear(h1, h2), nn.BatchNorm1d(h2), nn.GELU(), nn.Dropout(p * 0.8),
            nn.Linear(h2, n_cls),
        )

    def forward(self, x):
        return self.net(x)


def dense_all(d: dict) -> np.ndarray:
    return np.hstack([d["num"], d["text"].toarray()])


def train_mlp(Xtr, ytr, Xva, yva, n_cls, seed, bs=256, lr=1e-3, wd=1e-4, max_epochs=300, patience=20):
    """Xtr/Xva are torch tensors already on the GPU, so an epoch is a handful of kernel launches."""
    torch.manual_seed(seed)
    w = torch.tensor(compute_class_weight("balanced", classes=np.arange(n_cls), y=ytr.cpu().numpy()),
                     dtype=torch.float32, device=DEVICE)
    model = MLP(Xtr.shape[1], n_cls).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    train_loss = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    val_loss_fn = nn.CrossEntropyLoss(weight=w)
    best, best_state, bad = float("inf"), None, 0
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEVICE, generator=gen)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # BatchNorm needs >1 sample
                continue
            opt.zero_grad(set_to_none=True)
            train_loss(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = val_loss_fn(model(Xva), yva).item()
        sched.step(vl)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def make_fit_mlp(n_seeds: int):
    cache: dict = {}

    def to_gpu(key, d):
        if key not in cache:
            cache[key] = torch.tensor(dense_all(d), dtype=torch.float32, device=DEVICE)
        return cache[key]

    def fit(X, y, tr, va, evals):
        Xg = to_gpu("pool", X)
        yg = torch.tensor(y, dtype=torch.long, device=DEVICE)
        trg = torch.tensor(tr, device=DEVICE)
        vag = torch.tensor(va, device=DEVICE)
        n_cls = int(y.max()) + 1
        p_va = np.zeros((len(va), n_cls))
        p_ev = {k: np.zeros((e["num"].shape[0], n_cls)) for k, e in evals.items()}
        for s in range(n_seeds):
            m = train_mlp(Xg[trg], yg[trg], Xg[vag], yg[vag], n_cls, seed=1000 * s + len(tr) % 997)
            with torch.no_grad():
                p_va += torch.softmax(m(Xg[vag]), 1).cpu().numpy() / n_seeds
                for k, e in evals.items():
                    p_ev[k] += torch.softmax(m(to_gpu(k, e)), 1).cpu().numpy() / n_seeds
        return p_va, p_ev

    return fit


# ----------------------------------------------------------------------------- CV + metrics
TIMINGS: dict[str, float] = {}  # wall-clock seconds per CV stage, written to the results JSON


def run_cv(name, fit_fn, X, y, evals, folds):
    t0 = time.time()
    n_cls = int(y.max()) + 1
    oof = np.zeros((len(y), n_cls))
    ev = {k: np.zeros((e["num"].shape[0], n_cls)) for k, e in evals.items()}
    for tr, va in folds:
        p_va, p_ev = fit_fn(X, y, tr, va, evals)
        oof[va] = p_va
        for k in ev:
            ev[k] += p_ev[k] / len(folds)
    TIMINGS[name] = round(time.time() - t0, 2)
    print(f"  {name:<10s} OOF bal-acc={balanced_acc(y, oof):.4f}  ({TIMINGS[name]:.0f}s)")
    return oof, ev


def balanced_acc(y, p):
    # Valid/test are close to class-balanced while train is not, so CV selection
    # uses class-balanced accuracy to estimate held-out behaviour.
    return accuracy_score(y, p.argmax(1), sample_weight=compute_sample_weight("balanced", y))


def scores(y, p):
    return {"acc": round(accuracy_score(y, p.argmax(1)), 4),
            "macro_f1": round(f1_score(y, p.argmax(1), average="macro"), 4),
            "logloss": round(log_loss(y, np.clip(p, 1e-7, 1), labels=np.arange(p.shape[1])), 4)}


def stack_features(probs: list[np.ndarray]) -> np.ndarray:
    return np.hstack([np.log(np.clip(p, 1e-6, 1)) for p in probs])


def tune_xgb(X, y, folds, n_trials, keys):
    """GPU random search over XGBoost params, scored by OOF balanced accuracy on the pool."""
    rng = np.random.default_rng(0)
    best = (-1.0, None)
    for t in range(n_trials):
        params = dict(max_depth=int(rng.integers(3, 9)), learning_rate=float(rng.choice([0.02, 0.03, 0.05])),
                      subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.3, 0.9)),
                      min_child_weight=float(rng.choice([1, 2, 3, 5, 8])), reg_lambda=float(rng.choice([0.5, 1, 2, 5, 10])),
                      reg_alpha=float(rng.choice([0, 0.1, 0.5, 1])))
        oof, _ = run_cv(f"tune{t:02d}", make_fit_xgb(keys, params), X, y, {}, folds)
        score = balanced_acc(y, oof)
        if score > best[0]:
            best = (score, params)
    print(f"  best tuned params ({best[0]:.4f}): {best[1]}")
    return best[1]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["train", "train+valid"], default="train")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--mlp-seeds", type=int, default=5)
    ap.add_argument("--tune", type=int, default=0, help="XGBoost random-search trials (0 = defaults)")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))

    train, valid, test = load_split("train"), load_split("valid"), load_split("test")
    if args.pool == "train":
        pool, held = train, {"valid": valid, "test": test}
    else:
        pool, held = pd.concat([train, valid], ignore_index=True), {"test": test}

    le = LabelEncoder().fit(pool["genre"])
    y = le.transform(pool["genre"])
    y_held = {k: le.transform(v["genre"]) for k, v in held.items()}
    feats = build_features(pool, held)
    X, evals = feats["pool"], {k: feats[k] for k in held}
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

    xgb_params = tune_xgb(X, y, folds, args.tune, ("raw",)) if args.tune else None

    print("level-1")
    res = {}
    res["text_lr"] = run_cv("text_lr", fit_text_lr, X, y, evals, folds)
    res["xgb_audio"] = run_cv("xgb_audio", make_fit_xgb(("raw",), xgb_params), X, y, evals, folds)
    res["mlp_all"] = run_cv("mlp_all", make_fit_mlp(args.mlp_seeds), X, y, evals, folds)

    print("level-2")
    X["text_oof"] = res["text_lr"][0].astype(np.float32)
    for k in evals:
        evals[k]["text_oof"] = res["text_lr"][1][k].astype(np.float32)
    res["xgb_stack"] = run_cv("xgb_stack", make_fit_xgb(("raw", "text_oof"), xgb_params), X, y, evals, folds)

    base = ["text_lr", "xgb_audio", "mlp_all", "xgb_stack"]
    stacker = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced")
    stacker.fit(stack_features([res[m][0] for m in base]), y)
    final_ev = {k: stacker.predict_proba(stack_features([res[m][1][k] for m in base])) for k in evals}
    res["final"] = (None, final_ev)
    res["avg_mlp_xgbstack"] = (None, {k: (res["mlp_all"][1][k] + res["xgb_stack"][1][k]) / 2 for k in evals})

    print("\nheld-out results (no held-out data used for fitting or selection)")
    report = {"pool": args.pool, "device": DEVICE, "python": sys.version.split()[0], "torch": torch.__version__,
              "train_seconds": TIMINGS, "xgb_params": xgb_params or XGB_PARAMS, "models": {}}
    header = "  ".join(f"{k + ' acc':>10s}  {k + ' F1':>9s}" for k in evals)
    print(f"{'model':<18s}  {header}")
    for name, (_, ev) in res.items():
        report["models"][name] = {k: scores(y_held[k], ev[k]) for k in evals}
        row = "  ".join(f"{report['models'][name][k]['acc']:>10.4f}  {report['models'][name][k]['macro_f1']:>9.4f}"
                        for k in evals)
        print(f"{name:<18s}  {row}")

    p_test = final_ev["test"]
    print("\nfinal model on test\n" + classification_report(y_held["test"], p_test.argmax(1), target_names=le.classes_, digits=3))
    cm = confusion_matrix(y_held["test"], p_test.argmax(1))
    report["test_confusion"] = {"labels": le.classes_.tolist(), "matrix": cm.tolist()}
    tag = args.pool.replace("+", "_")
    (args.out / f"results_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({"trackID": test["trackID"], "genre": test["genre"],
                  "predicted": le.inverse_transform(p_test.argmax(1))}).to_csv(args.out / f"test_predictions_{tag}.csv", index=False)
    print(f"saved {args.out / f'results_{tag}.json'}")


if __name__ == "__main__":
    main()
