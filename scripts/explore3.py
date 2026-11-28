"""Round 3, following docs/preregistration_round3.md to the letter.

Candidates (added to mlp / xgb_stack only; TabM and TabPFN unchanged):
  llm   Qwen3-4B-Instruct-2507 (4-bit NF4) zero-shot log-probs over the 8 genres, tags only
  qemb  Qwen3-Embedding-0.6B of tags and title, PCA-64
  km    k-means (k=32) centroid distances on audio+meta
  em    e-means (FAISS contrib, k=32) centroid distances on audio+meta
Control: round 2's S* (cached OOF). Selection: 5x5 repeated CV + leave-cluster-out gate.

Run:  uv run --group explore explore3.py
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.preprocessing import LabelEncoder, StandardScaler

import explore as E
import train as T

warnings.filterwarnings("ignore")
DEV = T.DEVICE
OUT, CACHE = E.OUT, E.CACHE
GROUPS = ("llm", "qemb", "km", "em")
EXTRA = ("tabm", "tabpfn")  # round-2 selection: S* = base four + TabM + TabPFN
LLM_ID, LLM_FALLBACK = "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-1.7B"
QEMB_ID = "Qwen/Qwen3-Embedding-0.6B"
LETTERS = "ABCDEFGH"
OPTIONS = ["classic pop and rock", "dance and electronica", "folk", "jazz and blues",
           "metal", "pop", "punk", "soul and reggae"]
PROMPT = ("The following words occur in a song's lyrics. They are stemmed and listed in no meaningful order.\n"
          "{title_line}Words: {tags}\n\n"
          "Which genre is this song most likely? Choose one option.\n"
          + "".join(f"{L}) {o}\n" for L, o in zip(LETTERS, OPTIONS))
          + "Answer with a single letter.")
QEMB_TASK_TAGS = "Instruct: Represent the themes and style of a song from the words of its lyrics\nQuery: "
QEMB_TASK_TITLE = "Instruct: Represent the title of a song\nQuery: "
N_DIAG = 2000  # train songs for the LLM memorisation diagnostic (tags vs tags+title)
log = E.log


def npz_cache(name: str, build):
    path = CACHE / f"r3_{name}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    out = build()
    np.savez(path, **out)
    return out


# ----------------------------------------------------------------------------- song-level features
def load_llm():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    try:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(LLM_ID, quantization_config=q, device_map="cuda:0")
        name = f"{LLM_ID} (4-bit NF4)"
        tok = AutoTokenizer.from_pretrained(LLM_ID, padding_side="left")
    except Exception as e:  # pre-registered fallback, decided on loadability only
        log(f"  4-bit load failed ({type(e).__name__}: {e}); falling back to {LLM_FALLBACK} bf16")
        model = AutoModelForCausalLM.from_pretrained(LLM_FALLBACK, dtype=torch.bfloat16, device_map="cuda:0")
        name = f"{LLM_FALLBACK} (bf16)"
        tok = AutoTokenizer.from_pretrained(LLM_FALLBACK, padding_side="left")
    model.eval()
    ids = [tok.encode(L, add_special_tokens=False) for L in LETTERS]
    assert all(len(i) == 1 for i in ids), f"option letters are not single tokens: {ids}"
    return model, tok, [i[0] for i in ids], name


@torch.inference_mode()
def llm_scores(model, tok, letter_ids, tags: list[str], titles: list[str] | None, bs: int = 8) -> np.ndarray:
    """Log-probabilities of the 8 option letters as the first answer token, renormalised over the 8."""
    prompts = []
    for i, t in enumerate(tags):
        title_line = f"Title: {titles[i]}\n" if titles is not None else ""
        msg = [{"role": "user", "content": PROMPT.format(title_line=title_line, tags=t)}]
        prompts.append(tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False,
                                               enable_thinking=False))
    order = np.argsort([len(p) for p in prompts])  # length-sorted batches waste less padding
    out = np.zeros((len(prompts), len(LETTERS)), np.float32)
    lid = torch.tensor(letter_ids, device=DEV)
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(DEV)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()  # last position only (memory)
        out[idx] = torch.log_softmax(logits[:, lid], -1).cpu().numpy()
        if b // bs % 100 == 0:
            log(f"    llm {b + len(idx)}/{len(prompts)}  ({time.time() - t0:.0f}s)")
    return out


def song_features(splits: dict[str, pd.DataFrame], y_train: np.ndarray) -> tuple[dict, dict]:
    """Per-song LLM log-probs (tags only) and Qwen3 embeddings for train/valid/test, cached."""
    def build_llm():
        model, tok, lids, name = load_llm()
        log(f"  LLM: {name}")
        res = {k: llm_scores(model, tok, lids, df["tags"].tolist(), None) for k, df in splits.items()}
        # memorisation diagnostic: same songs with and without the title (diagnostic only, never a feature)
        tr = splits["train"]
        sub = next(StratifiedShuffleSplit(1, train_size=N_DIAG, random_state=0).split(np.zeros(len(tr)), y_train))[0]
        res["diag_idx"] = sub
        res["diag_title"] = llm_scores(model, tok, lids, tr["tags"].iloc[sub].tolist(), tr["title"].iloc[sub].tolist())
        res["model_name"] = np.array(name)
        del model
        torch.cuda.empty_cache()
        return res

    def build_qemb():
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(QEMB_ID, device=DEV, model_kwargs={"dtype": torch.bfloat16})
        enc = lambda texts: m.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)
        res = {k: np.hstack([enc([QEMB_TASK_TAGS + t for t in df["tags"]]),
                             enc([QEMB_TASK_TITLE + t for t in df["title"]])]).astype(np.float32)
               for k, df in splits.items()}
        del m
        torch.cuda.empty_cache()
        return res

    log("song-level features: LLM zero-shot")
    llm = npz_cache("llm", build_llm)
    log("song-level features: Qwen3 embeddings")
    qemb = npz_cache("qemb", build_qemb)
    return llm, qemb


def cluster_distances(Xpool: np.ndarray, Xs: dict[str, np.ndarray], method: str, k: int = 32) -> tuple[dict, float]:
    """Distances to k centroids fitted on the pool only; also returns the pool k-means loss (MSE)."""
    if method == "km":
        cent = KMeans(k, n_init=10, random_state=0).fit(Xpool).cluster_centers_.astype(np.float32)
    else:
        try:
            from faiss.contrib.e_means import Emeans
            em = Emeans(Xpool.shape[1], k, seed=0, assignment_backend="native")
            cent, _ = em.train(torch.tensor(Xpool, dtype=torch.float32, device=DEV))
            cent = cent.float().cpu().numpy()
        except Exception as e:  # CPU reference implementation as a fallback
            log(f"  e-means GPU path failed ({type(e).__name__}: {e}); using NumpyEmeans")
            from faiss.contrib.e_means import NumpyEmeans
            cent, _ = NumpyEmeans(Xpool.shape[1], k, seed=0).train(np.ascontiguousarray(Xpool, np.float32))
    dist = lambda X: torch.cdist(torch.tensor(X, device=DEV), torch.tensor(cent, device=DEV)).cpu().numpy()
    loss = float((dist(Xpool).min(1) ** 2).mean())
    return {k_: dist(X).astype(np.float32) for k_, X in Xs.items()}, loss


def add_round3_features(feats: dict, song: dict[str, dict[str, np.ndarray]]) -> dict:
    """song[group][split] holds per-song arrays aligned with feats[split]; fit transforms on 'pool' only."""
    keys = list(feats)
    llm_sc = StandardScaler().fit(song["llm"]["pool"])
    pca = PCA(64, random_state=0).fit(song["qemb"]["pool"])
    q_sc = StandardScaler().fit(pca.transform(song["qemb"]["pool"]))
    audio = {k: feats[k]["num"][:, :E.N_AUDIO_META] for k in keys}
    losses = {}
    for g in ("km", "em"):
        d, losses[g] = cluster_distances(audio["pool"], audio, g)
        sc = StandardScaler().fit(d["pool"])
        for k in keys:
            feats[k][f"{g}_raw"], feats[k][f"{g}_std"] = d[k], sc.transform(d[k]).astype(np.float32)
    for k in keys:
        feats[k]["llm_raw"], feats[k]["llm_std"] = song["llm"][k], llm_sc.transform(song["llm"][k]).astype(np.float32)
        q = pca.transform(song["qemb"][k]).astype(np.float32)
        feats[k]["qemb_raw"], feats[k]["qemb_std"] = q, q_sc.transform(q).astype(np.float32)
    return losses


# ----------------------------------------------------------------------------- runner
def vname(groups: tuple[str, ...]) -> str:
    return "F0" if not groups else "r3_" + "+".join(groups)  # () reuses round-2 caches exactly


def mlp_dense3(d: dict, groups: tuple[str, ...]) -> np.ndarray:
    return np.hstack([d["num"], *[d[f"{g}_std"] for g in groups], d["text"].toarray()]).astype(np.float32)


class Runner3(E.Runner):
    def mlp(self, groups, r):
        build = lambda: E.make_fit_mlp({k: torch.tensor(mlp_dense3(self.feats[k], groups), device=DEV)
                                        for k in ("pool", *self.evals)})
        return self._cv(f"mlp_{vname(groups)}", self._lazy(("mlp", groups), build), r)

    def xgb_stack(self, groups, r):
        self._set_text_oof(r)
        keys = ("raw", *[f"{g}_raw" for g in groups], "text_oof")
        return self._cv(f"xgb_stack_{vname(groups)}", T.make_fit_xgb(keys), r)


def repeated_scores(run, groups, y) -> list[float]:
    return [E.stack_cv_score([c[0] for c in run.components(groups, EXTRA, r)], y, r) for r in range(E.N_REPEATS)]


def loco_score(feats, y, groups, cluster_ids) -> float:
    """Leave-cluster-out: base OOF and stacker CV both split by audio cluster (simulated covariate shift)."""
    run = Runner3("loco", feats, y, ("valid", "test"))
    run.folds = [list(GroupKFold(5).split(np.zeros(len(y)), y, cluster_ids))]
    oofs = [c[0] for c in run.components(groups, EXTRA, 0)]
    p = cross_val_predict(LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"),
                          T.stack_features(oofs), y, groups=cluster_ids, cv=GroupKFold(5), method="predict_proba")
    run.free_gpu()
    return T.balanced_acc(y, p)


def main():
    E.CACHE.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    log(f"round 3 on {DEV}")
    splits = {k: T.load_split(k) for k in ("train", "valid", "test")}
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}

    llm, qemb = song_features(splits, y["train"])
    acc = lambda p, yy: (round(accuracy_score(yy, p.argmax(1)), 4), round(T.balanced_acc(yy, p), 4))
    diag = {"llm_model": str(llm["model_name"]),
            "llm_zero_shot_train_tags_only(acc, bal_acc)": acc(llm["train"], y["train"]),
            "memorisation_subset_tags_only": acc(llm["train"][llm["diag_idx"]], y["train"][llm["diag_idx"]]),
            "memorisation_subset_tags_plus_title": acc(llm["diag_title"], y["train"][llm["diag_idx"]])}
    log(f"diagnostics: {diag}")

    feats = E.prepare(splits["train"], {"valid": splits["valid"], "test": splits["test"]}, "train")
    song = {"llm": {"pool": llm["train"], "valid": llm["valid"], "test": llm["test"]},
            "qemb": {"pool": qemb["train"], "valid": qemb["valid"], "test": qemb["test"]}}
    diag["kmeans_loss(km, em)"] = add_round3_features(feats, song)
    log(f"  k-means loss on train: {diag['kmeans_loss(km, em)']}")

    run = Runner3("train", feats, y["train"], ("valid", "test"))
    log("step 1: each candidate vs S*")
    scores = {"S*": repeated_scores(run, (), y["train"])}
    log(f"  S*: {np.round(scores['S*'], 4).tolist()} mean={np.mean(scores['S*']):.4f}")
    for g in GROUPS:
        scores[g] = repeated_scores(run, (g,), y["train"])
        log(f"  +{g}: {np.round(scores[g], 4).tolist()} mean={np.mean(scores[g]):.4f}  "
            f"passes={E.beats(scores[g], scores['S*'])}")
    passing = [g for g in GROUPS if E.beats(scores[g], scores["S*"])]
    final: tuple[str, ...] = ()
    if len(passing) == 1:
        final = (passing[0],)
    elif len(passing) >= 2:
        log("step 2: combination of passing candidates vs best single")
        combo, best = tuple(passing), max(passing, key=lambda g: np.mean(scores[g]))
        scores["+".join(combo)] = repeated_scores(run, combo, y["train"])
        log(f"  {'+'.join(combo)}: {np.round(scores['+'.join(combo)], 4).tolist()}")
        final = combo if E.beats(scores["+".join(combo)], scores[best]) else (best,)
    loco = {}
    if final:
        log(f"step 3: leave-cluster-out gate for {final}")
        cid = KMeans(10, n_init=10, random_state=0).fit_predict(feats["pool"]["num"][:, :E.N_AUDIO_META])
        loco = {"S*": loco_score(feats, y["train"], (), cid), "+".join(final): loco_score(feats, y["train"], final, cid)}
        log(f"  LOCO balanced acc: {loco}")
        if loco["+".join(final)] < loco["S*"]:
            log("  candidate is worse under leave-cluster-out -> keep S*")
            final = ()
    log(f"-> round-3 selection: {'S* (no change)' if not final else 'S* + ' + '+'.join(final)}")

    log("final report (held-out, once)")
    run.free_gpu()
    report_models = {"S*": ()} | {f"S*+{g}": (g,) for g in GROUPS}
    if len(final) > 1:
        report_models[f"S*+{'+'.join(final)}"] = final
    res, preds = {}, {}
    for name, groups in report_models.items():
        p = E.fit_stack(run, groups, EXTRA)
        preds[name] = p["test"].argmax(1)
        res[name] = {"valid_acc": round(accuracy_score(y["valid"], p["valid"].argmax(1)), 4),
                     "test_acc": round(accuracy_score(y["test"], preds[name]), 4),
                     "test_macro_f1": round(f1_score(y["test"], preds[name], average="macro"), 4),
                     "selected": groups == final}
        log(f"  {name:<16s} valid {res[name]['valid_acc']:.4f}  test {res[name]['test_acc']:.4f}"
            f"{'   <- selected' if groups == final else ''}")
    sel = "S*" if not final else f"S*+{'+'.join(final)}"
    correct = preds[sel] == y["test"]
    v1 = pd.read_csv(OUT / "test_predictions_train.csv")
    correct_v1 = (v1["genre"] == v1["predicted"]).to_numpy()

    def mcnemar(a, b):
        n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
        return {"ref_only_correct": n01, "new_only_correct": n10,
                "p_value": round(float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue), 4) if n01 + n10 else 1.0}

    summary = {"selected": sel, "test_ci95": E.ci95(correct), "mcnemar_vs_v1": mcnemar(correct_v1, correct),
               "mcnemar_vs_S*": mcnemar(preds["S*"] == y["test"], correct)}
    log(f"  {summary}")
    if final:  # pre-registered: refit on train+valid only when round 3 changes the model
        log("train+valid refit of the selected model -> test")
        run.free_gpu()
        pool = pd.concat([splits["train"], splits["valid"]], ignore_index=True)  # same order as round 2
        feats_tv = E.prepare(pool, {"test": splits["test"]}, "tv")
        add_round3_features(feats_tv, {g: {"pool": np.vstack([arr["train"], arr["valid"]]), "test": arr["test"]}
                                       for g, arr in (("llm", llm), ("qemb", qemb))})
        p = E.fit_stack(Runner3("tv", feats_tv, le.transform(pool["genre"]), ("test",)), final, EXTRA)
        summary["train_valid_refit"] = {"test_acc": round(accuracy_score(y["test"], p["test"].argmax(1)), 4),
                                        "test_ci95": E.ci95(p["test"].argmax(1) == y["test"])}
        log(f"  {summary['train_valid_refit']}")
    report = {"diagnostics": diag, "repeated_cv": scores, "passing": passing, "loco": loco,
              "held_out": res, "summary": summary}
    (OUT / "explore3_results.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(f"saved {OUT / 'explore3_results.json'}")


if __name__ == "__main__":
    main()
