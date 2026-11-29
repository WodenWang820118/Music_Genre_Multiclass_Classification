"""Hyper-parameter tuning of the main-track final model C4 = S*+qemb + M5, following
docs/preregistration_tuning.md literally. Selection uses train only; held-out labels are read in `final` / `refit`.

Members of C4 (explore4.Context.members order): text_lr, xgb_audio, mlp_qemb, xgb_stack_qemb, tabm, tabpfn, moe.
Tuned: xgb_audio, xgb_stack_qemb, mlp_qemb, tabm, moe (16 random configurations each) and the stacker's C.

Subcommands
  selftest  CPU, synthetic: sampling, decision rules, stack score, and the held-out report (assembly, summary, file
            writing) on synthetic arrays.
  search    GPU. Step 0 guards (C4's recorded stack scores; default hyper-parameters through this script's code path
            on repeat 0) and step 1 (every configuration on repeat 0, objective = repeat-0 stack score with the
            member swapped). Resumable: every fit is cached as outputs/cache/explore/<tag>_hp_<member>_<id>_r<r>.npz.
  confirm   GPU. Step 2 (winners on repeats 1-4, per-member and combined decisions), step 3 (stacker C grid),
            step 4 (leave-cluster-out gate). Writes outputs/tune_selection.json (once).
  final     Step 5, once: held-out report of the tuned model C5 next to C4 (nothing is scored if C5 = C4).
  refit     Only if C5 != C4: train+valid refit of C5 -> test (research control), once.

Run from the repo root:
  CUDA_VISIBLE_DEVICES=-1 uv run --group explore python -B tune.py selftest
  uv run --group explore python -B tune.py search|confirm|final|refit
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

import explore as E
import explore3 as E3
import explore4 as E4
import train as T

ROOT, OUT, CACHE = T.ROOT, E.OUT, E.CACHE
SCRIPT = Path(__file__).resolve()
PREREG = ROOT / "docs" / "preregistration_tuning.md"
GROUPS, C4_NAME = ("qemb",), "M5"
ROUND4_GPU = OUT / "explore4_gpu_results_Sstar+qemb.json"
ROUND4_RESULTS = OUT / "explore4_results_Sstar+qemb.json"
AE_INPUTS = OUT / "analysis_inputs.npz"
SEARCH, SELECTION = OUT / "tune_search.json", OUT / "tune_selection.json"
RESULTS, SUMMARY, LOGFILE = OUT / "tune_results.json", OUT / "tune_summary.md", OUT / "tune_log.txt"
REFIT = OUT / "tune_refit.json"
FINAL_STARTED, REFIT_STARTED = OUT / "tune_final.started", OUT / "tune_refit.started"

MEMBERS = ("xgb_audio", "xgb_stack", "mlp", "tabm", "moe")           # j = 0..4: sampling seed 2026 + j
POS = {"xgb_audio": 1, "mlp": 2, "xgb_stack": 3, "tabm": 4, "moe": 6}  # index in Context.members(cfg_of("M5"), r)
C4_MEMBER_NAMES = ["text_lr", "xgb_audio", "mlp_r3_qemb", "xgb_stack_r3_qemb", "tabm", "tabpfn"]
N_TRIALS, SEED_BASE = 16, 2026
DEFAULT_C, C_GRID = 0.05, (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
REPRO_TOL, SCORE_TOL, PROB_TOL = 0.01, 1e-9, 1e-9
DEFAULT = {"xgb_audio": dict(T.XGB_PARAMS), "xgb_stack": dict(T.XGB_PARAMS),
           "mlp": dict(lr=1e-3, wd=1e-4, h1=512, h2=256, p=0.5, p_in=0.25, bs=256),
           "tabm": dict(lr=2e-3, wd=3e-4, bs=256),
           "moe": dict(n_experts=E4.MOE_EXPERTS, h1=E4.MOE_H1, h2=E4.MOE_H2, lr=1e-3, wd=1e-4, bs=256)}
SPACE = {
    "xgb": {"max_depth": [3, 4, 5, 6, 7, 8], "learning_rate": [0.02, 0.03, 0.05], "subsample": (0.6, 1.0),
            "colsample_bytree": (0.3, 0.9), "min_child_weight": [1.0, 2.0, 3.0, 5.0, 8.0],
            "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0], "reg_alpha": [0.0, 0.1, 0.5, 1.0]},
    "mlp": {"lr": [5e-4, 1e-3, 2e-3], "wd": [1e-5, 1e-4, 1e-3, 1e-2], "hidden": [(256, 128), (512, 256), (1024, 512)],
            "p": [0.3, 0.4, 0.5, 0.6], "p_in": [0.1, 0.25, 0.4], "bs": [128, 256, 512]},
    "tabm": {"lr": [5e-4, 1e-3, 2e-3, 3e-3, 5e-3], "wd": [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 1e-2], "bs": [128, 256, 512]},
    "moe": {"n_experts": [2, 3, 4, 6], "hidden": [(128, 64), (256, 128), (384, 192)], "lr": [5e-4, 1e-3, 2e-3],
            "wd": [1e-5, 1e-4, 1e-3, 1e-2], "bs": [128, 256, 512]}}
T0 = time.time()
_LOG = None


# ============================================================================= plumbing
def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')} {(time.time() - T0) / 60:6.1f} min] {msg}"
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


@contextlib.contextmanager
def logging_to(path: Path):
    global _LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOG = open(path, "a", encoding="utf-8")
    try:
        yield
    except BaseException:
        log("FAILED; traceback:\n" + traceback.format_exc())
        raise
    finally:
        _LOG.close()
        _LOG = None


def require(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"guard failed: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=jsonable, allow_nan=False)


def write_new(path: Path, text: str) -> None:
    with open(path, "x", encoding="utf-8") as f:  # exclusive: never overwrites
        f.write(text)


def replace_file(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def identity() -> dict:
    return {"script": SCRIPT.name, "script_sha256": sha256(SCRIPT), "prereg": PREREG.relative_to(ROOT).as_posix(),
            "prereg_sha256": sha256(PREREG)}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


# ============================================================================= search space
def pick(rng, options):
    return options[int(rng.integers(len(options)))]


def sample(member: str, n: int = N_TRIALS) -> list[dict]:
    """The pre-registered draws: default_rng(2026 + j), every parameter drawn independently in the listed order;
    duplicates and the default configuration are kept (no redraw)."""
    rng = np.random.default_rng(SEED_BASE + MEMBERS.index(member))
    out = []
    for _ in range(n):
        if member in ("xgb_audio", "xgb_stack"):
            s = SPACE["xgb"]
            hp = {"max_depth": int(pick(rng, s["max_depth"])), "learning_rate": float(pick(rng, s["learning_rate"])),
                  "subsample": float(rng.uniform(*s["subsample"])),
                  "colsample_bytree": float(rng.uniform(*s["colsample_bytree"])),
                  "min_child_weight": float(pick(rng, s["min_child_weight"])),
                  "reg_lambda": float(pick(rng, s["reg_lambda"])), "reg_alpha": float(pick(rng, s["reg_alpha"]))}
        elif member == "mlp":
            s = SPACE["mlp"]
            lr, wd, (h1, h2) = pick(rng, s["lr"]), pick(rng, s["wd"]), pick(rng, s["hidden"])
            hp = {"lr": lr, "wd": wd, "h1": h1, "h2": h2, "p": pick(rng, s["p"]), "p_in": pick(rng, s["p_in"]),
                  "bs": pick(rng, s["bs"])}
        elif member == "tabm":
            s = SPACE["tabm"]
            hp = {"lr": pick(rng, s["lr"]), "wd": pick(rng, s["wd"]), "bs": pick(rng, s["bs"])}
        elif member == "moe":
            s = SPACE["moe"]
            k, (h1, h2) = pick(rng, s["n_experts"]), pick(rng, s["hidden"])
            hp = {"n_experts": k, "h1": h1, "h2": h2, "lr": pick(rng, s["lr"]), "wd": pick(rng, s["wd"]),
                  "bs": pick(rng, s["bs"])}
        else:
            raise ValueError(member)
        out.append(hp)
    return out


def tid_of(t: int) -> str:
    return f"t{t:02d}"


# ============================================================================= fits with hyper-parameters
_G: dict = {}


def gpu_block(key, build):
    """One block of GPU tensors at a time (as explore.Runner._lazy)."""
    if key not in _G:
        _G.clear()
        torch.cuda.empty_cache()
        _G[key] = build()
    return _G[key]


@contextlib.contextmanager
def swap_mlp(factory):
    """train.train_mlp builds `MLP(d_in, n_cls)`; swapping the name keeps its loss, optimiser, schedule, early
    stopping and class weights (the mechanism of explore4.moe_in_train_mlp)."""
    saved = T.MLP
    T.MLP = factory
    try:
        yield
    finally:
        T.MLP = saved


def make_fit_mlp_hp(G: dict, factory, train_kw: dict, n_seeds: int = E.MLP_SEEDS):
    """explore.make_fit_mlp with the architecture factory and train.train_mlp's lr / wd / bs passed through
    (same seeds, same 3-seed averaging)."""
    def fit(X, y, tr, va, evals):
        n_cls = int(y.max()) + 1
        yg = torch.tensor(y, dtype=torch.long, device=E.DEV)
        trg, vag = torch.tensor(tr, device=E.DEV), torch.tensor(va, device=E.DEV)
        p_va = np.zeros((len(va), n_cls))
        p_ev = {k: np.zeros((G[k].shape[0], n_cls)) for k in evals}
        for s in range(n_seeds):
            with swap_mlp(factory):
                m = T.train_mlp(G["pool"][trg], yg[trg], G["pool"][vag], yg[vag], n_cls,
                                seed=1000 * s + int(va[0]), **train_kw)
            with torch.no_grad():
                p_va += torch.softmax(m(G["pool"][vag]), 1).cpu().numpy() / n_seeds
                for k in evals:
                    p_ev[k] += torch.softmax(m(G[k]), 1).cpu().numpy() / n_seeds
        return p_va, p_ev
    return fit


def make_fit_tabm_hp(tens: dict, cards: list, train_kw: dict):
    """explore.make_fit_tabm with explore.train_tabm's lr / wd / bs passed through."""
    def fit(X, y, tr, va, evals):
        n_cls = int(y.max()) + 1
        xn, xc = tens["pool"]
        yg = torch.tensor(y, dtype=torch.long, device=E.DEV)
        m = E.train_tabm(xn, xc, yg, torch.tensor(tr, device=E.DEV), torch.tensor(va, device=E.DEV), cards, n_cls,
                         seed=int(va[0]), **train_kw)
        p_va = E.tabm_proba(m, xn[va], xc[va]).cpu().numpy()
        return p_va, {k: E.tabm_proba(m, *tens[k]).cpu().numpy() for k in evals}
    return fit


def member_fit(ctx, member: str, hp: dict, r: int):
    """The fit function of one member with the given hyper-parameters, on the same inputs as C4's member."""
    run = ctx.run
    keys = ("pool", *run.evals)
    kw = {k: hp[k] for k in ("lr", "wd", "bs") if k in hp}
    if member == "xgb_audio":
        return T.make_fit_xgb(("raw",), hp)
    if member == "xgb_stack":
        run._set_text_oof(r)  # the same text_lr OOF C4's xgb_stack saw in this repeat (cache)
        return T.make_fit_xgb(ctx.keys, hp)
    if member == "mlp":
        G = gpu_block((ctx.tag, "mlp"), lambda: {k: torch.tensor(E3.mlp_dense3(run.feats[k], ctx.groups),
                                                               device=E.DEV) for k in keys})
        factory = functools.partial(E4._BaseMLP, h1=hp["h1"], h2=hp["h2"], p_in=hp["p_in"], p=hp["p"])
        return make_fit_mlp_hp(G, factory, kw)
    if member == "moe":
        G = gpu_block((ctx.tag, "moe"), lambda: {k: torch.tensor(E.mlp_dense(run.feats[k], ()), device=E.DEV)
                                                 for k in keys})
        d_gate = run.X["num"].shape[1]
        require(G["pool"].shape[1] > d_gate, "moe: gate input wider than the network input")
        factory = functools.partial(E4.MoEMLP, d_gate=d_gate, n_experts=hp["n_experts"], h1=hp["h1"], h2=hp["h2"])
        return make_fit_mlp_hp(G, factory, kw)
    if member == "tabm":
        def build():
            fk = {k: run.feats[k] for k in keys}
            tens = {k: (torch.tensor(np.hstack([d["num"][:, :E.N_AUDIO_META], d["svd"]]), dtype=torch.float32,
                                     device=E.DEV), torch.tensor(d["cat"], dtype=torch.long, device=E.DEV))
                    for k, d in fk.items()}
            cards = [int(max(d["cat"][:, j].max() for d in fk.values())) + 1 for j in range(len(T.CAT_META))]
            return tens, cards
        tens, cards = gpu_block((ctx.tag, "tabm"), build)
        return make_fit_tabm_hp(tens, cards, kw)
    raise ValueError(member)


def cache_name(tag: str, member: str, tid: str, r: int) -> str:
    return f"{tag}_hp_{member}_{tid}_r{r}"


def tuned_cv(ctx, member: str, hp: dict, tid: str, r: int):
    """(oof, {split: probs}) of one member / configuration / repeat on ctx's pool; cached."""
    name = cache_name(ctx.tag, member, tid, r)

    def compute():
        if E.DEV != "cuda":
            raise RuntimeError(f"{name} is not cached and would train on CPU; run this stage with the GPU")
        fit = member_fit(ctx, member, hp, r)
        return T.run_cv(f"hp_{member}_{tid}_r{r}", fit, ctx.run.X, ctx.y, ctx.run.evals, ctx.run.folds[r])
    return E.cached(name, compute)


# ============================================================================= scores and decision rules
def stack_score(oofs: list, y: np.ndarray, r: int, C: float = DEFAULT_C) -> float:
    """explore.stack_cv_score with the stacker's C as a parameter (C = 0.05 is the same call)."""
    p = cross_val_predict(LogisticRegression(C=C, max_iter=5000, class_weight="balanced"), T.stack_features(oofs), y,
                          method="predict_proba", cv=StratifiedKFold(5, shuffle=True, random_state=100 + r))
    return float(T.balanced_acc(y, p))


def loco_score(oofs: list, y: np.ndarray, cid: np.ndarray, C: float = DEFAULT_C) -> float:
    """explore3.loco_score's stacker step with C as a parameter."""
    p = cross_val_predict(LogisticRegression(C=C, max_iter=5000, class_weight="balanced"), T.stack_features(oofs), y,
                          groups=cid, cv=GroupKFold(5), method="predict_proba")
    return float(T.balanced_acc(y, p))


def swapped(base_members: list, swaps: dict) -> list:
    """OOF list of C4 with the given {member: oof} replacements."""
    oofs = [c[0] for c in base_members]
    for m, oof in swaps.items():
        oofs[POS[m]] = oof
    return oofs


def passes(new, base) -> dict:
    """Step 2: mean higher, >= 4/5 repeats higher, and mean higher on repeats 1-4 (repeat 0 chose the winner)."""
    new, base = np.asarray(new, float), np.asarray(base, float)
    out = {"mean": float(new.mean()), "mean_higher": bool(new.mean() > base.mean()),
           "n_repeats_higher": int((new > base).sum()),
           "mean_r1_4": float(new[1:].mean()), "mean_r1_4_higher": bool(new[1:].mean() > base[1:].mean())}
    out["passes"] = bool(out["mean_higher"] and out["n_repeats_higher"] >= 4 and out["mean_r1_4_higher"])
    return out


def decide_members(base, single: dict, combo_scores) -> dict:
    """single: {member: 5 scores}; combo_scores(list of members) -> 5 scores (called only if >= 2 members pass)."""
    verdict = {m: passes(s, base) for m, s in single.items()}
    passed = [m for m in MEMBERS if m in verdict and verdict[m]["passes"]]
    out = {"per_member": verdict, "passed": passed, "combination": None}
    if len(passed) <= 1:
        out["swapped"] = passed
        return out
    best = max(passed, key=lambda m: (verdict[m]["mean"], -MEMBERS.index(m)))
    combo = [float(x) for x in combo_scores(passed)]
    cv = passes(combo, base)
    ok = bool(cv["passes"] and cv["mean"] >= verdict[best]["mean"])
    out["combination"] = {"members": passed, "scores": combo, **cv, "best_single": best,
                          "not_below_best_single": bool(cv["mean"] >= verdict[best]["mean"]), "adopted": ok}
    out["swapped"] = passed if ok else [best]
    return out


def choose_c(scores: dict) -> dict:
    """Step 3. scores: {C: 5 scores}. A candidate must have a higher mean than C = 0.05 and be higher in >= 4/5
    repeats (explore.beats); best mean wins, ties -> closer to 0.05 on the log scale."""
    base = scores[DEFAULT_C]
    rows, ok = {}, []
    for c, s in scores.items():
        rows[str(c)] = {"scores": [float(x) for x in s], "mean": float(np.mean(s))}
        if c != DEFAULT_C:
            rows[str(c)]["passes"] = bool(E.beats(s, base))
            if rows[str(c)]["passes"]:
                ok.append(c)
    chosen = max(ok, key=lambda c: (np.mean(scores[c]), -abs(np.log(c / DEFAULT_C)))) if ok else DEFAULT_C
    return {"grid": rows, "passed": ok, "selected": float(chosen)}


# ============================================================================= contexts and guards
def train_ctx():
    """Train pool with labels; valid/test as features only (explore4.train_context never loads their labels)."""
    feats, ctx, _, classes = E4.train_context(GROUPS)
    require(ctx.model_names() == C4_MEMBER_NAMES, f"unexpected member order {ctx.model_names()}")
    return feats, ctx, [str(c) for c in classes]


def c4_members(ctx) -> list[list]:
    return [list(ctx.members(E4.cfg_of(C4_NAME), r)) for r in range(ctx.n_rep)]


def guard_c4(ctx, base: list[list]) -> dict:
    rec = json.loads(ROUND4_GPU.read_text(encoding="utf-8"))
    require(rec["final_selection"] == C4_NAME and rec["control_groups"] == list(GROUPS), "round 4 did not select C4")
    scores = [stack_score([c[0] for c in base[r]], ctx.y, r) for r in range(ctx.n_rep)]
    diff = float(np.abs(np.asarray(scores) - np.asarray(rec["repeated_cv"][C4_NAME])).max())
    log(f"  C4 stack scores {np.round(scores, 4).tolist()} mean {np.mean(scores):.4f}; max |diff| vs round 4 {diff:.2e}")
    require(diff < SCORE_TOL, f"C4's recorded stack scores are not reproduced (max diff {diff})")
    return {"scores": scores, "mean": float(np.mean(scores)), "max_abs_diff_vs_round4": diff,
            "loco_recorded": float(rec["loco"][C4_NAME])}


def heldout_probs(ctx, swaps: dict, C: float) -> dict:
    """As explore.fit_stack: stacker on the repeat-averaged OOF, held-out probabilities averaged over all fold
    models. swaps: {member: {"hp", "tid"}}."""
    comps = []
    for r in range(ctx.n_rep):
        mem = list(ctx.members(E4.cfg_of(C4_NAME), r))
        for m, s in swaps.items():
            mem[POS[m]] = tuned_cv(ctx, m, s["hp"], s["tid"], r)
        comps.append(mem)
    n_m = len(comps[0])
    oof = [np.mean([c[i][0] for c in comps], 0) for i in range(n_m)]
    ev = {k: [np.mean([c[i][1][k] for c in comps], 0) for i in range(n_m)] for k in ctx.run.evals}
    stk = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(T.stack_features(oof), ctx.y)
    return {k: stk.predict_proba(T.stack_features(v)) for k, v in ev.items()}


# ============================================================================= stage: search
def stage_search() -> None:
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION.name} exists: the search file must not change after the selection")
    if not torch.cuda.is_available():
        raise SystemExit("search needs CUDA (the networks would take hours on CPU)")
    with logging_to(LOGFILE):
        ident = identity()
        log(f"=== tuning search, started {now()}; script sha256 {ident['script_sha256']}; pre-registration sha256 "
            f"{ident['prereg_sha256']}")
        feats, ctx, classes = train_ctx()
        y = ctx.y
        base = c4_members(ctx)
        g = guard_c4(ctx, base)
        b0 = g["scores"][0]

        log("step 0: default hyper-parameters through this script's code path (repeat 0)")
        repro = {}
        for m in MEMBERS:
            oof, _ = tuned_cv(ctx, m, DEFAULT[m], "default", 0)
            new, old = float(T.balanced_acc(y, oof)), float(T.balanced_acc(y, base[0][POS[m]][0]))
            repro[m] = {"oof_bal_acc_new_path": new, "oof_bal_acc_cached_original": old, "abs_diff": abs(new - old),
                        "stack_score_r0_with_new_path": stack_score(swapped(base[0], {m: oof}), y, 0)}
            log(f"  {m}: OOF bal-acc new path {new:.4f} vs cached original {old:.4f} (|diff| {abs(new - old):.4f}); "
                f"r0 stack with it {repro[m]['stack_score_r0_with_new_path']:.4f}")
            require(abs(new - old) <= REPRO_TOL, f"{m}: default configuration not reproduced within {REPRO_TOL}")

        log(f"step 1: {N_TRIALS} configurations per member on repeat 0; objective = r0 stack score (C4: {b0:.4f})")
        search = {}
        for m in MEMBERS:
            trials = []
            for t, hp in enumerate(sample(m)):
                t0 = time.time()
                oof, _ = tuned_cv(ctx, m, hp, tid_of(t), 0)
                obj = stack_score(swapped(base[0], {m: oof}), y, 0)
                trials.append({"trial": t, "tid": tid_of(t), "hp": hp, "objective_r0_stack": obj,
                               "oof_bal_acc": float(T.balanced_acc(y, oof)), "seconds": round(time.time() - t0, 1)})
                log(f"  {m} {tid_of(t)}: objective {obj:.4f} ({obj - b0:+.4f} vs C4), single OOF "
                    f"{trials[-1]['oof_bal_acc']:.4f}  {hp}")
            best = max(trials, key=lambda d: (d["objective_r0_stack"], -d["trial"]))
            search[m] = {"trials": trials, "winner": best["trial"], "winner_objective": best["objective_r0_stack"],
                         "candidate": bool(best["objective_r0_stack"] > b0)}
            log(f"  -> {m}: winner {best['tid']} objective {best['objective_r0_stack']:.4f} "
                f"({'candidate' if search[m]['candidate'] else 'not above C4: keeps the default'})")
        replace_file(SEARCH, to_json({"stage": "search", **ident, "finished": now(), "c4": g, "c4_r0": b0,
                                      "default_reproduction": repro, "search": search, "n_trials": N_TRIALS,
                                      "space": SPACE, "defaults": DEFAULT, "device": E.DEV,
                                      "seconds": round(time.time() - T0, 1)}))
        log(f"saved {SEARCH}")


# ============================================================================= stage: confirm
def stage_confirm() -> None:
    if SELECTION.exists():
        raise SystemExit(f"{SELECTION.name} exists: the selection is made once; not overwriting")
    if not SEARCH.exists():
        raise SystemExit("run `search` first")
    with logging_to(LOGFILE):
        ident = identity()
        srch = json.loads(SEARCH.read_text(encoding="utf-8"))
        require(srch["prereg_sha256"] == ident["prereg_sha256"], "the search used another pre-registration version")
        if srch["script_sha256"] != ident["script_sha256"]:
            log(f"  NOTE: search ran with script sha256 {srch['script_sha256']}; confirm runs {ident['script_sha256']}")
        log(f"=== tuning confirm, started {now()}; script sha256 {ident['script_sha256']}")
        feats, ctx, classes = train_ctx()
        y = ctx.y
        base = c4_members(ctx)
        g = guard_c4(ctx, base)
        b = g["scores"]
        cands = {m: srch["search"][m]["trials"][srch["search"][m]["winner"]] for m in MEMBERS
                 if srch["search"][m]["candidate"]}
        log(f"step 2: candidates {list(cands)}")
        oofs = {m: [tuned_cv(ctx, m, c["hp"], c["tid"], r)[0] for r in range(ctx.n_rep)] for m, c in cands.items()}
        single = {m: [stack_score(swapped(base[r], {m: oofs[m][r]}), y, r) for r in range(ctx.n_rep)] for m in cands}
        for m, s in single.items():
            require(abs(s[0] - cands[m]["objective_r0_stack"]) < SCORE_TOL, f"{m}: repeat-0 score differs from search")
            log(f"  {m} ({cands[m]['tid']}): {np.round(s, 4).tolist()} mean {np.mean(s):.4f} (C4 {np.mean(b):.4f})")
        combo = lambda ms: [stack_score(swapped(base[r], {m: oofs[m][r] for m in ms}), y, r) for r in range(ctx.n_rep)]
        dec = decide_members(b, single, combo)
        swaps = {m: {"tid": cands[m]["tid"], "hp": cands[m]["hp"]} for m in dec["swapped"]}
        log(f"  passed {dec['passed']}; combination {dec['combination']}; swapped {dec['swapped']}")

        log("step 3: stacker C")
        final_oofs = [swapped(base[r], {m: oofs[m][r] for m in swaps}) for r in range(ctx.n_rep)]
        c_scores = {c: [stack_score(final_oofs[r], y, r, c) for r in range(ctx.n_rep)] for c in C_GRID}
        for c, s in c_scores.items():
            log(f"  C={c}: {np.round(s, 4).tolist()} mean {np.mean(s):.4f}")
        cdec = choose_c(c_scores)
        C = cdec["selected"]
        changed = bool(swaps) or C != DEFAULT_C
        log(f"  passed {cdec['passed']}; selected C = {C}; differs from C4: {changed}")

        loco = {"needed": changed}
        if changed:
            log("step 4: leave-cluster-out gate")
            _G.clear()
            torch.cuda.empty_cache()
            cid = KMeans(E4.LOCO_K, n_init=10, random_state=0).fit_predict(ctx.R)  # as explore4.stage_gpu
            folds = [list(GroupKFold(5).split(np.zeros(len(y)), y, cid))]
            lctx = E4.Context("loco", feats, y, ("valid", "test"), GROUPS, True, folds=folds, stack_groups=cid)
            lbase = list(lctx.members(E4.cfg_of(C4_NAME), 0))
            l_c4 = loco_score([c[0] for c in lbase], y, cid)
            require(abs(l_c4 - g["loco_recorded"]) < SCORE_TOL, f"C4's LOCO {l_c4} != recorded {g['loco_recorded']}")
            l_new = loco_score(swapped(lbase, {m: tuned_cv(lctx, m, s["hp"], s["tid"], 0)[0]
                                               for m, s in swaps.items()}), y, cid, C)
            loco |= {"C4": l_c4, "tuned": l_new, "passes": bool(l_new >= l_c4)}
            log(f"  LOCO balanced acc: C4 {l_c4:.4f}, tuned {l_new:.4f} -> {'pass' if loco['passes'] else 'FAIL'}")
            if not loco["passes"]:
                log("  tuned model is worse under leave-cluster-out -> keep C4 entirely")
        adopt = bool(changed and loco.get("passes", False))
        final = {"is_c4": not adopt, "swaps": swaps if adopt else {}, "C": C if adopt else DEFAULT_C,
                 "train_cv_scores": c_scores[C] if adopt else b,
                 "train_cv_mean": float(np.mean(c_scores[C] if adopt else b))}
        log(f"-> selection: {'C5 = ' + json.dumps(final, default=jsonable) if adopt else 'keep C4'}")
        write_new(SELECTION, to_json({"stage": "confirm", **ident, "finished": now(), "search_sha256": sha256(SEARCH),
                                      "c4": g, "candidates": cands, "single_swap_scores": single,
                                      "member_decision": dec, "stacker_C": cdec, "loco": loco, "final": final,
                                      "device": E.DEV, "seconds": round(time.time() - T0, 1)}))
        log(f"saved {SELECTION}")


# ============================================================================= stage: final (held-out, once)
def heldout_report(p_c4: dict, p_c5: dict, y_valid: np.ndarray, y_test: np.ndarray) -> dict:
    """Pure function of probabilities and labels (dry-run on synthetic arrays by `selftest`)."""
    def row(p):
        pv, pt = p["valid"].argmax(1), p["test"].argmax(1)
        return {"valid_acc": round(float(accuracy_score(y_valid, pv)), 4),
                "test_acc": round(float(accuracy_score(y_test, pt)), 4),
                "test_macro_f1": round(float(f1_score(y_test, pt, average="macro")), 4),
                "test_ci95": E.ci95(pt == y_test)}
    out = {"C4": row(p_c4), "C5": row(p_c5)}
    out["mcnemar_C5_vs_C4"] = E4.mcnemar(p_c4["test"].argmax(1) == y_test, p_c5["test"].argmax(1) == y_test)
    out["per_song_test"] = {"pred_C4": p_c4["test"].argmax(1), "pred_C5": p_c5["test"].argmax(1)}
    return out


def render_summary(res: dict) -> str:
    sel, srch = res["selection"], res["search"]
    b = sel["c4"]["scores"]
    out = ["# Hyper-parameter tuning of C4 (final step)", "",
           f"Pre-registration `{res['prereg']}` (sha256 `{res['prereg_sha256'][:16]}…`); script `{res['script']}`. "
           f"Finished {res['finished']}. Full numbers: `outputs/tune_search.json`, `outputs/tune_selection.json`, "
           "`outputs/tune_results.json`.", "",
           "## Step 1: search on repeat 0 (objective = repeat-0 stack balanced accuracy with the member swapped)", ""]
    rows = []
    for m in MEMBERS:
        s = srch["search"][m]
        obj = [t["objective_r0_stack"] for t in s["trials"]]
        w = s["trials"][s["winner"]]
        rows.append([m, f"{min(obj):.4f}", f"{np.median(obj):.4f}", f"{max(obj):.4f}", w["tid"],
                     f"{w['oof_bal_acc']:.4f}", "yes" if s["candidate"] else "no", json.dumps(w["hp"])])
    out += table(["member", "min", "median", "max", "winner", "winner single OOF", "above C4 (candidate)",
                  "winner hyper-parameters"], rows)
    out += [f"C4 on the search repeat: {srch['c4_r0']:.4f}. {srch['n_trials']} configurations per member. The search "
            "repeat is the first of the 5 repeats (column r1 below; called repeat 0 in the code and registration).",
            "", "All configurations:", ""]
    out += table(["member", "trial", "objective", "single OOF bal-acc", "hyper-parameters"],
                 [[m, t["tid"], f"{t['objective_r0_stack']:.4f}", f"{t['oof_bal_acc']:.4f}", json.dumps(t["hp"])]
                  for m in MEMBERS for t in srch["search"][m]["trials"]])
    out += ["## Step 2: confirmation on all 5 repeats (stack balanced accuracy)", ""]
    rows = [["C4", *[f"{x:.4f}" for x in b], f"{np.mean(b):.4f}", "—", "—", "—"]]
    for m, s in sel["single_swap_scores"].items():
        v = sel["member_decision"]["per_member"][m]
        rows.append([f"C4 with tuned {m}", *[f"{x:.4f}" for x in s], f"{v['mean']:.4f}",
                     f"{v['n_repeats_higher']}/5", "yes" if v["mean_r1_4_higher"] else "no",
                     "yes" if v["passes"] else "no"])
    cb = sel["member_decision"]["combination"]
    if cb:
        rows.append([f"C4 with tuned {'+'.join(cb['members'])}", *[f"{x:.4f}" for x in cb["scores"]],
                     f"{cb['mean']:.4f}", f"{cb['n_repeats_higher']}/5", "yes" if cb["mean_r1_4_higher"] else "no",
                     "adopted" if cb["adopted"] else "not adopted"])
    out += table(["configuration", "r1", "r2", "r3", "r4", "r5", "mean", "repeats > C4",
                  "mean of repeats 2–5 higher", "passes"], rows)
    out += [f"Members swapped: {sel['member_decision']['swapped'] or 'none'}.", "", "## Step 3: stacker C", ""]
    out += table(["C", "r1", "r2", "r3", "r4", "r5", "mean", "passes vs C = 0.05"],
                 [[c, *[f"{x:.4f}" for x in v["scores"]], f"{v['mean']:.4f}",
                   "—" if "passes" not in v else ("yes" if v["passes"] else "no")]
                  for c, v in sel["stacker_C"]["grid"].items()])
    out += [f"Selected C = {sel['stacker_C']['selected']}.", "", "## Step 4: leave-cluster-out gate", ""]
    lo = sel["loco"]
    out += [f"C4 {lo['C4']:.4f}, tuned {lo['tuned']:.4f} -> {'pass' if lo['passes'] else 'fail: keep C4'}."
            if lo["needed"] else "Not needed: the tuned model is C4.", "",
            "## Step 5: held-out (scored once)", ""]
    f = sel["final"]
    if f["is_c4"]:
        out += ["**No configuration passed the pre-registered rules: the final model stays C4.** Nothing was scored "
                "on valid / test.", ""]
    else:
        h = res["held_out"]
        out += [f"C5 = C4 with {json.dumps(f['swaps'])} and stacker C = {f['C']}; train CV mean "
                f"{f['train_cv_mean']:.4f} (C4 {np.mean(b):.4f}).", ""]
        out += table(["model", "valid acc (not a clean held-out since round 5)", "test acc", "test macro-F1",
                      "test 95% CI"],
                     [[k, f"{h[k]['valid_acc']:.4f}", f"{h[k]['test_acc']:.4f}", f"{h[k]['test_macro_f1']:.4f}",
                       f"[{h[k]['test_ci95'][0]:.4f}, {h[k]['test_ci95'][1]:.4f}]"] for k in ("C4", "C5")])
        mc = h["mcnemar_C5_vs_C4"]
        out += [f"McNemar C5 vs C4: C4-only correct {mc['ref_only_correct']}, C5-only correct "
                f"{mc['new_only_correct']}, exact p = {mc['p_value']:.4f}.", ""]
    return "\n".join(out)


def load_heldout_labels(classes: list[str]) -> dict:
    y = {}
    for k in ("valid", "test"):
        df = T.load_split(k)
        require(np.array_equal(df["trackID"].to_numpy(), E4.load_unlabelled(k)["trackID"].to_numpy()),
                f"{k}: label-merged rows are not in features-file order")
        idx = {c: i for i, c in enumerate(classes)}
        require(set(df["genre"]) <= set(classes), f"{k}: unknown genre")
        y[k] = df["genre"].map(idx).to_numpy(int)
    return y


def write_final(res: dict, results: Path, summary: Path) -> None:
    js, md = to_json(res), render_summary(res) + "\n"  # both complete in memory before either file is created
    write_new(results, js)
    write_new(summary, md)


def stage_final() -> None:
    for p in (RESULTS, SUMMARY, FINAL_STARTED):
        if p.exists():
            raise SystemExit(f"{p.name} exists: the held-out report runs once; not overwriting")
    if not SELECTION.exists():
        raise SystemExit("run `confirm` first")
    with logging_to(LOGFILE):
        ident = identity()
        sel = json.loads(SELECTION.read_text(encoding="utf-8"))
        srch = json.loads(SEARCH.read_text(encoding="utf-8"))
        require(sel["prereg_sha256"] == ident["prereg_sha256"], "the selection used another pre-registration version")
        require(sel["search_sha256"] == sha256(SEARCH), "the search file changed after the selection")
        log(f"=== tuning final, started {now()}; selection: {'keep C4' if sel['final']['is_c4'] else sel['final']}")
        res = {"stage": "final", **ident, "selection_sha256": sha256(SELECTION), "search": srch, "selection": sel}
        if sel["final"]["is_c4"]:
            res |= {"finished": now(), "held_out": None,
                    "note": "no configuration passed: the final model stays C4; no held-out label was read"}
            write_final(res, RESULTS, SUMMARY)
            log(f"saved {RESULTS} and {SUMMARY} (no held-out scoring)")
            return
        feats, ctx, classes = train_ctx()
        p_c4 = heldout_probs(ctx, {}, DEFAULT_C)
        z = np.load(AE_INPUTS, allow_pickle=False)
        diff = max(float(np.abs(p_c4[k] - z[f"p_c4_{k}"]).max()) for k in ("valid", "test"))
        log(f"  C4 held-out probabilities vs analysis_inputs.npz: max |diff| {diff:.2e}")
        require(diff < PROB_TOL, "C4's recorded held-out probabilities are not reproduced")
        swaps, C = sel["final"]["swaps"], sel["final"]["C"]
        # before the marker: C5 must be the selected model (cached fits only; a missing cache would be retrained on
        # the GPU and would not be bit-identical to the fits the selection was made on)
        for m, s in swaps.items():
            for r in range(ctx.n_rep):
                require((CACHE / f"{cache_name(ctx.tag, m, s['tid'], r)}.npz").exists(),
                        f"{cache_name(ctx.tag, m, s['tid'], r)}.npz is missing: C5's fits must come from the cache")
        base = c4_members(ctx)
        again = [stack_score(swapped(base[r], {m: tuned_cv(ctx, m, s["hp"], s["tid"], r)[0]
                                               for m, s in swaps.items()}), ctx.y, r, C) for r in range(ctx.n_rep)]
        d5 = float(np.abs(np.asarray(again) - np.asarray(sel["final"]["train_cv_scores"])).max())
        log(f"  C5 train CV scores recomputed from the cache: max |diff| vs the selection {d5:.2e}")
        require(d5 < SCORE_TOL, "C5's selected train CV scores are not reproduced from the cache")
        p_c5 = heldout_probs(ctx, swaps, C)
        rec = json.loads(ROUND4_RESULTS.read_text(encoding="utf-8"))["held_out"][C4_NAME]
        started = {"started": now(), **ident, "selection_sha256": sha256(SELECTION)}
        write_new(FINAL_STARTED, to_json(started))  # exclusive, before any held-out label is read
        log(f"started marker written: {FINAL_STARTED.name}; reading valid/test labels")
        y = load_heldout_labels(classes)
        h = heldout_report(p_c4, p_c5, y["valid"], y["test"])
        # recorded, not raised: C4's probabilities were already matched before the marker
        h["C4_matches_round4_record"] = bool(h["C4"]["valid_acc"] == rec["valid_acc"]
                                             and h["C4"]["test_acc"] == rec["test_acc"])
        log(f"  C4 held-out accuracy equals the round-4 record: {h['C4_matches_round4_record']}")
        for k in ("C4", "C5"):
            log(f"  {k}: valid {h[k]['valid_acc']:.4f}  test {h[k]['test_acc']:.4f}  macro-F1 "
                f"{h[k]['test_macro_f1']:.4f}  CI95 {h[k]['test_ci95']}")
        log(f"  McNemar C5 vs C4: {h['mcnemar_C5_vs_C4']}")
        res |= {"started_marker": started, "finished": now(), "held_out": h,
                "note": "valid is not a clean held-out since round 5; no held-out label was used for selection"}
        write_final(res, RESULTS, SUMMARY)
        log(f"saved {RESULTS} and {SUMMARY}")


# ============================================================================= stage: refit (train+valid -> test)
def stage_refit() -> None:
    for p in (REFIT, REFIT_STARTED):
        if p.exists():
            raise SystemExit(f"{p.name} exists: the refit is scored once; not overwriting")
    if not RESULTS.exists():
        raise SystemExit("run `final` first")
    sel = json.loads(SELECTION.read_text(encoding="utf-8"))
    if sel["final"]["is_c4"]:
        raise SystemExit("the final model is C4: its train+valid refit is already recorded (0.5584); nothing to do")
    if not torch.cuda.is_available():
        raise SystemExit("refit needs CUDA")
    with logging_to(LOGFILE):
        ident = identity()
        log(f"=== tuning refit (train+valid -> test), started {now()}")
        train, valid = T.load_split("train"), T.load_split("valid")  # valid labels are training data here
        test_x = E4.load_unlabelled("test")
        le = LabelEncoder().fit(train["genre"])
        pool = pd.concat([train, valid], ignore_index=True)  # same order as rounds 2-4
        feats_tv = E4.build_feats(pool, {"test": test_x}, "tv", GROUPS)
        ctx_tv = E4.Context("tv", feats_tv, le.transform(pool["genre"]), ("test",), GROUPS, True)
        pt = heldout_probs(ctx_tv, sel["final"]["swaps"], sel["final"]["C"])["test"]  # trains the tuned members
        c4_refit = json.loads(ROUND4_RESULTS.read_text(encoding="utf-8"))["summary"].get("train_valid_refit")
        started = {"started": now(), **ident, "selection_sha256": sha256(SELECTION)}
        write_new(REFIT_STARTED, to_json(started))  # exclusive, before the test labels are read
        test = T.load_split("test")
        require(np.array_equal(test["trackID"].to_numpy(), test_x["trackID"].to_numpy()), "test rows misaligned")
        out = refit_report(pt, le.transform(test["genre"]), c4_refit, {**ident, "started_marker": started})
        log(f"  C5 train+valid refit: {out['train_valid_refit']} (C4 refit: {out['c4_refit_recorded']})")
        write_new(REFIT, to_json(out))
        log(f"saved {REFIT}")


def refit_report(pt: np.ndarray, y_te: np.ndarray, c4_refit, head: dict) -> dict:
    """Pure function of the refit's test probabilities and the test labels (dry-run by `selftest`)."""
    ok = pt.argmax(1) == y_te
    return {"stage": "refit", **head, "finished": now(),
            "train_valid_refit": {"test_acc": round(float(ok.mean()), 4),
                                  "test_macro_f1": round(float(f1_score(y_te, pt.argmax(1), average="macro")), 4),
                                  "test_ci95": E.ci95(ok)},
            "c4_refit_recorded": c4_refit}


# ============================================================================= selftest (CPU, synthetic)
def check(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"selftest failed: {msg}")


def stage_selftest() -> None:
    log("selftest (synthetic; reads no project data)")
    for j, m in enumerate(MEMBERS):
        a, b = sample(m), sample(m)
        check(a == b and len(a) == N_TRIALS, f"{m}: sampling is not deterministic")
        check(set(a[0]) == set(DEFAULT[m]), f"{m}: sampled keys {sorted(a[0])} != default keys {sorted(DEFAULT[m])}")
        s = SPACE["xgb" if m.startswith("xgb") else m]
        for hp in a:
            if m.startswith("xgb"):
                check(hp["max_depth"] in s["max_depth"] and 0.6 <= hp["subsample"] <= 1.0
                      and 0.3 <= hp["colsample_bytree"] <= 0.9 and hp["learning_rate"] in s["learning_rate"]
                      and hp["min_child_weight"] in s["min_child_weight"] and hp["reg_lambda"] in s["reg_lambda"]
                      and hp["reg_alpha"] in s["reg_alpha"], f"{m}: out of space {hp}")
            else:
                check(hp["lr"] in s["lr"] and hp["wd"] in s["wd"] and hp["bs"] in s["bs"], f"{m}: out of space {hp}")
                if "h1" in hp:
                    check((hp["h1"], hp["h2"]) in s["hidden"], f"{m}: hidden {hp}")
                if m == "mlp":
                    check(hp["p"] in s["p"] and hp["p_in"] in s["p_in"], f"mlp dropout {hp}")
                if m == "moe":
                    check(hp["n_experts"] in s["n_experts"], f"moe experts {hp}")
        check(len({json.dumps(h, sort_keys=True) for h in a}) > 1, f"{m}: every draw is identical")
    check(sample("xgb_audio") != sample("xgb_stack"), "the two XGBoost members must use different seeds")
    check(sorted(POS.values()) == [1, 2, 3, 4, 6] and tid_of(3) == "t03", "positions / ids")
    check(cache_name("train", "mlp", "t03", 2) == "train_hp_mlp_t03_r2", "cache name")

    base = [0.7268, 0.7262, 0.7337, 0.7282, 0.7317]
    up = lambda d: [x + e for x, e in zip(base, d)]
    check(passes(up([.002] * 5), base)["passes"], "clear improvement")
    check(not passes(up([.05, -.001, -.001, -.001, -.001]), base)["passes"], "only the search repeat improves")
    check(not passes(up([.01, .001, .001, .001, -.02]), base)["passes"], "repeats 1-4 mean not higher")
    check(not passes(up([.02, .02, .02, -.001, -.001]), base)["n_repeats_higher"] >= 4, "3/5 only")
    check(passes(up([-.001, .002, .002, .002, .002]), base)["passes"], "4/5 with repeat 0 lower")
    never = lambda ms: (_ for _ in ()).throw(RuntimeError("combination must not be evaluated"))
    d = decide_members(base, {"mlp": up([.002] * 5), "tabm": up([-.002] * 5)}, never)
    check(d["swapped"] == ["mlp"] and d["combination"] is None, "single pass")
    check(decide_members(base, {"mlp": up([-.002] * 5)}, never)["swapped"] == [], "nothing passes")
    check(decide_members(base, {}, never)["swapped"] == [], "no candidates")
    two = {"mlp": up([.002] * 5), "moe": up([.003] * 5)}
    d = decide_members(base, two, lambda ms: up([.004] * 5))
    check(d["swapped"] == ["mlp", "moe"] and d["combination"]["adopted"], "combination adopted")
    d = decide_members(base, two, lambda ms: up([.0025] * 5))
    check(d["swapped"] == ["moe"] and not d["combination"]["adopted"], "combination below the best single")
    d = decide_members(base, two, lambda ms: up([-.01] * 5))
    check(d["swapped"] == ["moe"], "combination fails -> best single")
    cs = {c: list(base) for c in C_GRID}
    check(choose_c(cs)["selected"] == DEFAULT_C, "no C is better")
    cs[0.1], cs[0.02] = up([.001] * 5), up([.001] * 5)
    check(choose_c(cs)["selected"] == 0.1, "tie -> closer to 0.05 on the log scale")
    cs[2.0] = up([.01, .01, .01, -.001, -.001])
    check(choose_c(cs)["selected"] == 0.1 and 2.0 not in choose_c(cs)["passed"], "C needs >= 4/5")

    rng = np.random.default_rng(0)
    K, n = 8, 1200
    y = rng.integers(0, K, n)
    probs = lambda s: E4.torch.softmax(E4.torch.tensor(s * np.eye(K)[y] + rng.normal(size=(n, K))), 1).numpy()
    oofs = [probs(1.0), probs(1.5), probs(0.5)]
    check(abs(stack_score(oofs, y, 2) - E.stack_cv_score(oofs, y, 2)) < 1e-12, "stack_score != explore.stack_cv_score")
    check(stack_score(oofs, y, 0, 1.0) != stack_score(oofs, y, 0, 0.005), "C has no effect")
    base_m = [(o, {}) for o in [probs(1.0)] * 7]
    sw = swapped(base_m, {"moe": oofs[1], "xgb_audio": oofs[2]})
    check(sw[6] is oofs[1] and sw[1] is oofs[2] and sw[0] is base_m[0][0], "swap positions")
    cid = rng.integers(0, 10, n)
    check(0 < loco_score(oofs, y, cid) < 1, "loco score")

    # held-out report: assembly, summary and file writing on synthetic arrays, both outcomes
    yv, yt = rng.integers(0, K, 450), rng.integers(0, K, 428)
    pr = lambda yy, s: E4.torch.softmax(E4.torch.tensor(s * np.eye(K)[yy] + rng.normal(size=(len(yy), K))), 1).numpy()
    p4, p5 = {"valid": pr(yv, 1.0), "test": pr(yt, 1.0)}, {"valid": pr(yv, 1.2), "test": pr(yt, 1.2)}
    h = heldout_report(p4, p5, yv, yt)
    check(abs(h["C4"]["test_acc"] - round(float((p4["test"].argmax(1) == yt).mean()), 4)) < 1e-12, "report accuracy")
    rf = json.loads(to_json(refit_report(p5["test"], yt, {"test_acc": 0.5584}, {"started_marker": {"started": "x"}})))
    check(rf["train_valid_refit"]["test_acc"] == h["C5"]["test_acc"] and rf["c4_refit_recorded"]["test_acc"] == 0.5584
          and len(rf["train_valid_refit"]["test_ci95"]) == 2, "refit report")
    trials = [{"trial": t, "tid": tid_of(t), "hp": hp, "objective_r0_stack": 0.72 + 0.001 * t, "oof_bal_acc": 0.6,
               "seconds": 1.0} for t, hp in enumerate(sample("mlp"))]
    srch = {"c4_r0": base[0], "n_trials": N_TRIALS,
            "search": {m: {"trials": trials, "winner": 15, "winner_objective": 0.735, "candidate": True}
                       for m in MEMBERS}}
    d = decide_members(base, two, lambda ms: up([.004] * 5))
    for is_c4 in (False, True):
        sel = {"c4": {"scores": base}, "single_swap_scores": two, "member_decision": d,
               "stacker_C": choose_c(cs),
               "loco": {"needed": True, "C4": 0.6216, "tuned": 0.6230 if not is_c4 else 0.6, "passes": not is_c4},
               "final": {"is_c4": is_c4, "swaps": {} if is_c4 else {"mlp": {"tid": "t15", "hp": trials[15]["hp"]}},
                         "C": 0.05 if is_c4 else 0.1, "train_cv_scores": base, "train_cv_mean": float(np.mean(base))}}
        res = {"stage": "final", **identity(), "finished": now(), "search": srch, "selection": sel,
               "held_out": None if is_c4 else h}
        tmp = Path(tempfile.mkdtemp(prefix="tune_selftest_"))
        write_final(res, tmp / "r.json", tmp / "s.md")
        back, md = json.loads((tmp / "r.json").read_text(encoding="utf-8")), (tmp / "s.md").read_text(encoding="utf-8")
        check(("stays C4" in md) == is_c4 and ("McNemar C5 vs C4" in md) != is_c4, "summary outcome text")
        check(all(s in md for s in ("## Step 1", "## Step 2", "## Step 3", "## Step 4", "## Step 5")), "sections")
        check(is_c4 or back["held_out"]["per_song_test"]["pred_C5"] == p5["test"].argmax(1).tolist(), "round trip")
        try:
            write_final(res, tmp / "r.json", tmp / "s.md")
            raise RuntimeError("selftest failed: results must not be overwritten")
        except FileExistsError:
            pass
    log("selftest OK")


def main():
    ap = argparse.ArgumentParser(description="Hyper-parameter tuning of C4 (docs/preregistration_tuning.md)")
    ap.add_argument("command", choices=("selftest", "search", "confirm", "final", "refit"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"selftest": stage_selftest, "search": stage_search, "confirm": stage_confirm, "final": stage_final,
     "refit": stage_refit}[args.command]()


if __name__ == "__main__":
    main()
