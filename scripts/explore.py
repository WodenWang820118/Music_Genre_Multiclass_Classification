"""Second-round exploration that follows docs/preregistration.md to the letter.

Stages (results cached under outputs/cache/explore, so an interrupted run resumes):
  stopwords  NLTK English stop-word removal vs keeping them            (diagnostic only)
  curve      learning curve on 10..100 % of train                      (diagnostic only)
  select     stage A feature variants + stage B TabM / TabPFN v2, chosen by 5x5 repeated CV on train
  final      selected stack: train-only -> valid/test, train+valid refit -> test, McNemar vs v1

Run:  uv run --group explore explore.py              # every stage in order
      uv run --group explore explore.py select       # one stage
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit,
                                     cross_val_predict)
from sklearn.preprocessing import LabelEncoder, StandardScaler, normalize
from sklearn.utils.class_weight import compute_class_weight

import train as T

warnings.filterwarnings("ignore")
DEV = T.DEVICE
OUT = T.ROOT / "outputs"
CACHE = OUT / "cache" / "explore"
N_REPEATS, N_FOLDS = 5, 5
MLP_SEEDS = 3          # per fold; the 5 repeats already average over splits
TABPFN_ESTIMATORS = 4
EMB_MODEL = "intfloat/multilingual-e5-small"  # MIT licence, general-purpose, no genre supervision
N_AUDIO_META = len(T.AUDIO) + len(T.NUM_META)  # leading quantile-normal columns of feats["num"]
VARIANTS = {"F0": (), "F1": ("stats",), "F2": ("emb",), "F3": ("stats", "emb")}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def cached(name: str, fn):
    """Cache (oof, {split: probs}) results so reruns skip finished work."""
    path = CACHE / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        return z["oof"], {k: z[k] for k in z.files if k != "oof"}
    oof, ev = fn()
    np.savez(path, oof=oof, **ev)
    return oof, ev


# ----------------------------------------------------------------------------- extra features
def stopword_lists() -> tuple[set[str], set[str]]:
    import nltk
    d = CACHE / "nltk_data"
    nltk.download("stopwords", download_dir=str(d), quiet=True)
    nltk.data.path.insert(0, str(d))
    from nltk.corpus import stopwords
    return set(stopwords.words("english")), set(stopwords.words("spanish"))


def text_stats(df: pd.DataFrame, en: set[str], es: set[str]) -> np.ndarray:
    # TF-IDF rows are L2-normalised, so the number of distinct words is lost; add it back,
    # plus how much of the song is English vs Spanish function words.
    toks = df["tags"].map(T.split_tags)
    n = toks.map(len).to_numpy(np.float32)
    ratio = lambda vocab: np.array([sum(w in vocab for w in t) / max(len(t), 1) for t in toks], np.float32)
    return np.c_[np.log1p(n), ratio(en), ratio(es)].astype(np.float32)


def embeddings(pool: pd.DataFrame, dfs: dict[str, pd.DataFrame], tag: str) -> dict[str, np.ndarray]:
    """Tags: IDF-weighted mean of per-word e5 vectors (the tags are a set, so no sentence order to encode).
    Title: e5 sentence vector."""
    path = CACHE / f"emb_{tag}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMB_MODEL, device=DEV)
    vec = TfidfVectorizer(tokenizer=T.split_tags, token_pattern=None, lowercase=False, min_df=2,
                          sublinear_tf=True).fit(pool["tags"])
    W = model.encode([f"query: {w}" for w in vec.get_feature_names_out()], batch_size=512,
                     normalize_embeddings=True, convert_to_numpy=True)
    out = {}
    for k, df in dfs.items():
        tag_vec = normalize(np.asarray(vec.transform(df["tags"]) @ W))
        title_vec = model.encode([f"query: {t}" for t in df["title"]], batch_size=512,
                                 normalize_embeddings=True, convert_to_numpy=True)
        out[k] = np.hstack([tag_vec, title_vec]).astype(np.float32)
    del model
    torch.cuda.empty_cache()
    np.savez(path, **out)
    return out


def prepare(pool: pd.DataFrame, held: dict[str, pd.DataFrame], tag: str) -> dict[str, dict]:
    feats = T.build_features(pool, held)
    dfs = {"pool": pool, **held}
    en, es = stopword_lists()
    stats = {k: text_stats(df, en, es) for k, df in dfs.items()}
    emb = embeddings(pool, dfs, tag)
    st_sc = StandardScaler().fit(stats["pool"])
    emb_sc = StandardScaler().fit(emb["pool"])
    pca = PCA(32, random_state=0).fit(emb["pool"])
    svd = TruncatedSVD(64, random_state=0).fit(feats["pool"]["text"])
    svd_sc = StandardScaler().fit(svd.transform(feats["pool"]["text"]))
    cat_maps = [{v: i for i, v in enumerate(sorted(pool[c].unique()))} for c in T.CAT_META]
    for k, d in feats.items():
        d["stats_raw"], d["stats_std"] = stats[k], st_sc.transform(stats[k]).astype(np.float32)
        d["emb_std"], d["emb_pca"] = emb_sc.transform(emb[k]).astype(np.float32), pca.transform(emb[k]).astype(np.float32)
        d["svd"] = svd_sc.transform(svd.transform(d["text"])).astype(np.float32)
        # unseen category -> 0 (never happens on this data, but keeps TabM's one-hot in range)
        d["cat"] = np.stack([dfs[k][c].map(m).fillna(0).astype(int).to_numpy()
                             for c, m in zip(T.CAT_META, cat_maps)], 1)
    return feats


# ----------------------------------------------------------------------------- models
def mlp_dense(d: dict, extras: tuple[str, ...]) -> np.ndarray:
    parts = [d["num"]] + ([d["stats_std"]] if "stats" in extras else []) + \
            ([d["emb_std"]] if "emb" in extras else []) + [d["text"].toarray()]
    return np.hstack(parts).astype(np.float32)


def xgb_keys(extras: tuple[str, ...]) -> tuple[str, ...]:
    return ("raw",) + (("stats_raw",) if "stats" in extras else ()) + \
           (("emb_pca",) if "emb" in extras else ()) + ("text_oof",)


def make_fit_mlp(G: dict[str, torch.Tensor], n_seeds: int = MLP_SEEDS):
    """G: dense feature tensors already on the GPU, keyed like the feature dicts."""
    def fit(X, y, tr, va, evals):
        n_cls = int(y.max()) + 1
        yg = torch.tensor(y, dtype=torch.long, device=DEV)
        trg, vag = torch.tensor(tr, device=DEV), torch.tensor(va, device=DEV)
        p_va = np.zeros((len(va), n_cls))
        p_ev = {k: np.zeros((G[k].shape[0], n_cls)) for k in evals}
        for s in range(n_seeds):
            m = T.train_mlp(G["pool"][trg], yg[trg], G["pool"][vag], yg[vag], n_cls, seed=1000 * s + int(va[0]))
            with torch.no_grad():
                p_va += torch.softmax(m(G["pool"][vag]), 1).cpu().numpy() / n_seeds
                for k in evals:
                    p_ev[k] += torch.softmax(m(G[k]), 1).cpu().numpy() / n_seeds
        return p_va, p_ev
    return fit


def train_tabm(xn, xc, y, tr, va, cards, n_cls, seed, lr=2e-3, wd=3e-4, bs=256, max_epochs=200, patience=16):
    import rtdl_num_embeddings as rne
    import tabm
    torch.manual_seed(seed)
    bins = rne.compute_bins(xn[tr], n_bins=48)  # bins from the fold's training rows only
    emb = rne.PiecewiseLinearEmbeddings(bins, d_embedding=16, activation=False, version="B")
    model = tabm.TabM.make(n_num_features=xn.shape[1], cat_cardinalities=cards, d_out=n_cls,
                           num_embeddings=emb).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    w = torch.tensor(compute_class_weight("balanced", classes=np.arange(n_cls), y=y[tr].cpu().numpy()),
                     dtype=torch.float32, device=DEV)
    k = model.k
    gen = torch.Generator(device=DEV).manual_seed(seed)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEV, generator=gen)]
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            out = model(xn[idx], xc[idx])  # (B, k, C): k sub-models trained in parallel
            F.cross_entropy(out.flatten(0, 1), y[idx].repeat_interleave(k), weight=w).backward()
            opt.step()
        vl = F.nll_loss(torch.log(tabm_proba(model, xn[va], xc[va]) + 1e-9), y[va], weight=w).item()
        if vl < best - 1e-4:  # early stopping on the *ensemble* loss, as the TabM paper recommends
            best, bad = vl, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def tabm_proba(model, xn, xc, chunk=512):
    model.eval()
    out = [torch.softmax(model(xn[i:i + chunk], xc[i:i + chunk]), -1).mean(1) for i in range(0, len(xn), chunk)]
    model.train()
    return torch.cat(out)


def make_fit_tabm(feats_by_key: dict[str, dict]):
    tens = {k: (torch.tensor(np.hstack([d["num"][:, :N_AUDIO_META], d["svd"]]), dtype=torch.float32, device=DEV),
                torch.tensor(d["cat"], dtype=torch.long, device=DEV)) for k, d in feats_by_key.items()}
    cards = [int(max(d["cat"][:, j].max() for d in feats_by_key.values())) + 1 for j in range(len(T.CAT_META))]

    def fit(X, y, tr, va, evals):
        n_cls = int(y.max()) + 1
        xn, xc = tens["pool"]
        yg = torch.tensor(y, dtype=torch.long, device=DEV)
        m = train_tabm(xn, xc, yg, torch.tensor(tr, device=DEV), torch.tensor(va, device=DEV), cards, n_cls,
                       seed=int(va[0]))
        p_va = tabm_proba(m, xn[va], xc[va]).cpu().numpy()
        return p_va, {k: tabm_proba(m, *tens[k]).cpu().numpy() for k in evals}
    return fit


def fit_tabpfn(X, y, tr, va, evals):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, device=DEV, n_estimators=TABPFN_ESTIMATORS, random_state=int(va[0]),
        balance_probabilities=True)  # train is imbalanced, held-out splits are close to balanced
    M = lambda d: np.hstack([d["raw"], d["text_oof"]]).astype(np.float32)
    Xm = M(X)
    clf.fit(Xm[tr], y[tr])
    pred = lambda A: np.vstack([clf.predict_proba(A[i:i + 1000]) for i in range(0, len(A), 1000)])
    out = pred(Xm[va]), {k: pred(M(e)) for k, e in evals.items()}
    del clf
    torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------- repeated CV
def repeat_folds(y):
    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=42)
    splits = list(rskf.split(np.zeros(len(y)), y))
    return [splits[r * N_FOLDS:(r + 1) * N_FOLDS] for r in range(N_REPEATS)]


class Runner:
    """Computes (and caches) every base model for every repeat on one training pool."""

    def __init__(self, tag: str, feats: dict, y: np.ndarray, eval_keys: tuple[str, ...]):
        self.tag, self.feats, self.y = tag, feats, y
        self.X = feats["pool"]
        self.evals = {k: feats[k] for k in eval_keys}
        self.folds = repeat_folds(y)
        self._gpu: dict = {}

    def _cv(self, name, fit, r):
        return cached(f"{self.tag}_{name}_r{r}", lambda: T.run_cv(f"{name}_r{r}", fit, self.X, self.y,
                                                                    self.evals, self.folds[r]))

    def text_lr(self, r):
        return self._cv("text_lr", T.fit_text_lr, r)

    def _set_text_oof(self, r):
        oof, ev = self.text_lr(r)
        self.X["text_oof"] = oof.astype(np.float32)
        for k in self.evals:
            self.evals[k]["text_oof"] = ev[k].astype(np.float32)

    def xgb_audio(self, r):
        return self._cv("xgb_audio", T.make_fit_xgb(("raw",)), r)

    def xgb_stack(self, variant, r):
        self._set_text_oof(r)
        return self._cv(f"xgb_stack_{variant}", T.make_fit_xgb(xgb_keys(VARIANTS[variant])), r)

    def free_gpu(self):
        self._gpu.clear()
        torch.cuda.empty_cache()

    def _lazy(self, key, build):
        """Upload a model's GPU tensors only when a fold actually trains (cache hits skip this)."""
        def fit(*a):
            if key not in self._gpu:
                self.free_gpu()  # one block of tensors at a time keeps TabPFN within 8 GB
                self._gpu[key] = build()
            return self._gpu[key](*a)
        return fit

    def mlp(self, variant, r):
        build = lambda: make_fit_mlp({k: torch.tensor(mlp_dense(self.feats[k], VARIANTS[variant]), device=DEV)
                                      for k in ("pool", *self.evals)})
        return self._cv(f"mlp_{variant}", self._lazy(("mlp", variant), build), r)

    def tabm(self, r):
        build = lambda: make_fit_tabm({k: self.feats[k] for k in ("pool", *self.evals)})
        return self._cv("tabm", self._lazy(("tabm",), build), r)

    def tabpfn(self, r):
        self._set_text_oof(r)
        return self._cv("tabpfn", self._lazy(("tabpfn",), lambda: fit_tabpfn), r)

    def components(self, variant, extra_models: tuple[str, ...], r):
        comps = [self.text_lr(r), self.xgb_audio(r), self.mlp(variant, r), self.xgb_stack(variant, r)]
        comps += [getattr(self, m)(r) for m in extra_models]
        return comps


def stack_cv_score(oofs: list[np.ndarray], y: np.ndarray, r: int) -> float:
    """Nested CV of the LR stacker on train OOF probabilities -> class-balanced accuracy."""
    p = cross_val_predict(LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"),
                          T.stack_features(oofs), y, method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=100 + r))
    return T.balanced_acc(y, p)


def beats(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.mean() > b.mean() and int((a > b).sum()) >= 4  # pre-registered: better on average AND in >=4/5 repeats


def choose(scores: dict[str, list[float]], contains: dict[str, list[str]], order: list[str]) -> str:
    eligible = [order[0]]
    for name in order[1:]:
        if all(beats(scores[name], scores[s]) for s in contains[name] if s in eligible):
            eligible.append(name)
    return max(eligible, key=lambda n: np.mean(scores[n]))


# ----------------------------------------------------------------------------- stages
def stage_select(run: Runner, y) -> dict:
    log("stage A: feature variants (stack = text_lr, xgb_audio, mlp_F, xgb_stack_F)")
    a_scores = {}
    for v in VARIANTS:
        a_scores[v] = [stack_cv_score([c[0] for c in run.components(v, (), r)], y, r) for r in range(N_REPEATS)]
        log(f"  {v}: {np.round(a_scores[v], 4).tolist()}  mean={np.mean(a_scores[v]):.4f}")
    best_f = choose(a_scores, {"F1": ["F0"], "F2": ["F0"], "F3": ["F0", "F1", "F2"]}, list(VARIANTS))
    log(f"  -> selected feature variant: {best_f}")

    log("stage B: model additions")
    configs = {"S": (), "S+TabM": ("tabm",), "S+TabPFN": ("tabpfn",), "S+TabM+TabPFN": ("tabm", "tabpfn")}
    b_scores = {}
    for name, extra in configs.items():
        b_scores[name] = [stack_cv_score([c[0] for c in run.components(best_f, extra, r)], y, r)
                          for r in range(N_REPEATS)]
        log(f"  {name}: {np.round(b_scores[name], 4).tolist()}  mean={np.mean(b_scores[name]):.4f}")
    for m in ("tabm", "tabpfn"):  # single-model OOF, for the record
        log(f"  single {m} OOF bal-acc: {np.mean([T.balanced_acc(y, getattr(run, m)(r)[0]) for r in range(N_REPEATS)]):.4f}")
    best_s = choose(b_scores, {"S+TabM": ["S"], "S+TabPFN": ["S"], "S+TabM+TabPFN": ["S", "S+TabM", "S+TabPFN"]},
                    list(configs))
    log(f"  -> selected stack: {best_s}")
    return {"stage_a": a_scores, "feature_variant": best_f, "stage_b": b_scores, "stack": best_s,
            "extra_models": list(configs[best_s])}


def fit_stack(run: Runner, variant: str, extra: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Stacker on repeat-averaged OOF; held-out probs = average over all 25 fold models."""
    comps = [run.components(variant, extra, r) for r in range(N_REPEATS)]
    oof = [np.mean([c[i][0] for c in comps], 0) for i in range(len(comps[0]))]
    ev = {k: [np.mean([c[i][1][k] for c in comps], 0) for i in range(len(comps[0]))] for k in run.evals}
    stk = LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced").fit(T.stack_features(oof), run.y)
    return {k: stk.predict_proba(T.stack_features(v)) for k, v in ev.items()}


def ci95(correct: np.ndarray) -> list[float]:
    rng = np.random.default_rng(0)
    b = correct[rng.integers(0, len(correct), (10000, len(correct)))].mean(1)
    return [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]


def stage_final(sel: dict, data: dict) -> dict:
    le, y_tr, y_va, y_te = data["le"], data["y_train"], data["y_valid"], data["y_test"]
    res = {}
    log("final (train only): every stage-B config on valid/test, AFTER selection")
    run = data["run"]
    for name, extra in {"S": (), "S+TabM": ("tabm",), "S+TabPFN": ("tabpfn",),
                        "S+TabM+TabPFN": ("tabm", "tabpfn")}.items():
        p = fit_stack(run, sel["feature_variant"], extra)
        res[name] = {"valid_acc": round(accuracy_score(y_va, p["valid"].argmax(1)), 4),
                     "test_acc": round(accuracy_score(y_te, p["test"].argmax(1)), 4),
                     "test_macro_f1": round(f1_score(y_te, p["test"].argmax(1), average="macro"), 4),
                     "selected": name == sel["stack"]}
        if name == sel["stack"]:
            pred_new = p["test"].argmax(1)
        log(f"  {name:<15s} valid {res[name]['valid_acc']:.4f}  test {res[name]['test_acc']:.4f}"
            f"{'   <- selected' if name == sel['stack'] else ''}")
    correct_new = pred_new == y_te
    res["selected_test_ci95"] = ci95(correct_new)
    v1 = pd.read_csv(OUT / "test_predictions_train.csv")
    correct_v1 = (v1["genre"] == v1["predicted"]).to_numpy()
    b, c = int((correct_v1 & ~correct_new).sum()), int((~correct_v1 & correct_new).sum())
    res["mcnemar_vs_v1"] = {"v1_acc": round(float(correct_v1.mean()), 4), "new_acc": round(float(correct_new.mean()), 4),
                            "v1_only_correct": b, "new_only_correct": c,
                            "p_value": round(binomtest(min(b, c), b + c, 0.5).pvalue, 4) if b + c else 1.0}
    log(f"  selected test CI95 {res['selected_test_ci95']}; McNemar vs v1: {res['mcnemar_vs_v1']}")

    log("final (train+valid refit) -> test only")
    run.free_gpu()
    pool = pd.concat([data["splits"]["train"], data["splits"]["valid"]], ignore_index=True)
    y_pool = le.transform(pool["genre"])
    run_tv = Runner("tv", prepare(pool, {"test": data["splits"]["test"]}, "tv"), y_pool, ("test",))
    p = fit_stack(run_tv, sel["feature_variant"], tuple(sel["extra_models"]))
    res["train_valid_refit"] = {"test_acc": round(accuracy_score(y_te, p["test"].argmax(1)), 4),
                                "test_macro_f1": round(f1_score(y_te, p["test"].argmax(1), average="macro"), 4),
                                "test_ci95": ci95(p["test"].argmax(1) == y_te)}
    log(f"  train+valid refit test {res['train_valid_refit']}")
    pd.DataFrame({"trackID": data["splits"]["test"]["trackID"], "genre": data["splits"]["test"]["genre"],
                  "predicted": le.inverse_transform(p["test"].argmax(1))}).to_csv(
        OUT / "test_predictions_explore_train_valid.csv", index=False)
    return res


def stage_stopwords(data: dict) -> dict:
    log("diagnostic: stop-word removal (text-only LR, as in the old notebooks)")
    en, _ = stopword_lists()
    s, y = data["splits"], data
    out = {}
    for name, remove in (("keep stop-words", False), ("remove NLTK English stop-words", True)):
        prep = (lambda t: ", ".join(w for w in T.split_tags(t) if w not in en)) if remove else (lambda t: t)
        vec = TfidfVectorizer(tokenizer=T.split_tags, token_pattern=None, lowercase=False, min_df=2,
                              sublinear_tf=True).fit(s["train"]["tags"].map(prep))
        X = {k: vec.transform(s[k]["tags"].map(prep)) for k in ("train", "valid", "test")}
        clf = lambda: LogisticRegression(C=4.0, max_iter=5000, class_weight="balanced")
        oof = cross_val_predict(clf(), X["train"], y["y_train"], method="predict_proba",
                                cv=StratifiedKFold(5, shuffle=True, random_state=42))
        m = clf().fit(X["train"], y["y_train"])
        out[name] = {"oof_bal_acc": round(T.balanced_acc(y["y_train"], oof), 4),
                     "valid_acc": round(accuracy_score(y["y_valid"], m.predict(X["valid"])), 4),
                     "test_acc": round(accuracy_score(y["y_test"], m.predict(X["test"])), 4)}
        log(f"  {name:<32s} {out[name]}")
    return out


def stage_curve(data: dict) -> dict:
    log("diagnostic: learning curve (fusion MLP / xgb audio / text LR)")
    feats, y = data["feats"], data["y_train"]
    rest, hold = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=0).split(np.zeros(len(y)), y))
    X = feats["pool"]
    hold_d = {k: (v[hold] if hasattr(v, "shape") else v) for k, v in X.items()}
    evals = {"hold": hold_d, "valid": feats["valid"], "test": feats["test"]}
    ys = {"hold": y[hold], "valid": data["y_valid"], "test": data["y_test"]}
    G = {"pool": torch.tensor(mlp_dense(X, ()), device=DEV),
         **{k: torch.tensor(mlp_dense(e, ()), device=DEV) for k, e in evals.items()}}
    out = []
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        for rep in range(3 if frac < 1 else 1):
            sub = rest if frac == 1 else rest[next(StratifiedShuffleSplit(1, train_size=frac, random_state=rep)
                                                   .split(np.zeros(len(rest)), y[rest]))[0]]
            tr, es = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=rep).split(np.zeros(len(sub)), y[sub]))
            tr, es = sub[tr], sub[es]
            row = {"frac": frac, "n_train": int(len(tr)), "rep": rep}
            for model, fit in (("text_lr", T.fit_text_lr), ("xgb_audio", T.make_fit_xgb(("raw",))),
                               ("mlp_fusion", make_fit_mlp(G))):
                _, p = fit(X, y, tr, es, evals)
                for k in evals:
                    row[f"{model}_{k}"] = round(accuracy_score(ys[k], p[k].argmax(1)), 4)
            out.append(row)
            log(f"  frac={frac:<5} rep={rep} " + " ".join(f"{k}={v}" for k, v in row.items() if "mlp" in k))
    del G
    torch.cuda.empty_cache()
    return {"rows": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*", default=["stopwords", "curve", "select", "final"])
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    log(f"device {DEV}; stages {args.stages}")

    splits = {k: T.load_split(k) for k in ("train", "valid", "test")}
    le = LabelEncoder().fit(splits["train"]["genre"])
    data = {"splits": splits, "le": le, **{f"y_{k}": le.transform(v["genre"]) for k, v in splits.items()}}
    feats = prepare(splits["train"], {"valid": splits["valid"], "test": splits["test"]}, "train")
    data["feats"] = feats
    data["run"] = Runner("train", feats, data["y_train"], ("valid", "test"))

    path = OUT / "explore_results.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for st in args.stages:
        if st == "stopwords":
            report["stopwords"] = stage_stopwords(data)
        elif st == "curve":
            report["curve"] = stage_curve(data)
        elif st == "select":
            report["selection"] = stage_select(data["run"], data["y_train"])
        elif st == "final":
            report["final"] = stage_final(report["selection"], data)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"saved {path}")


if __name__ == "__main__":
    main()
