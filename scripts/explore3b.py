"""Round 3b, following docs/preregistration_round3b.md to the letter.

Candidate (added to mlp / xgb_stack only; TabM and TabPFN unchanged):
  llm9b  Qwen3.5-9B zero-shot log-probs over the 8 genres, tags only. Round 3's PROMPT and feature handling are
         unchanged (renormalised log_softmax over the 8 option-letter logits; standardised for the MLP, raw for XGB).
Control: C3 = round 3's selection, i.e. S* plus the round-3 groups it adopted (--control-groups; empty = S*).
Selection: 5x5 repeated CV (mean higher AND >= 4/5 repeats) + leave-cluster-out gate, as in round 3.

Memory layout (8 GB RTX 4060 shared with another session; see the pre-registration for the numbers):
  - text decoder only: the vision tower and the MTP head are never built (Qwen3_5ForCausalLM + PrefixChange renaming)
  - decoder Linear layers in 4-bit NF4 with round 3's BitsAndBytesConfig            -> 3.62 GiB on the GPU
    (amendment 2: loaded through transformers with a lazy state dict read by seek/read, see LazyTensor)
  - embed_tokens rows are read from the shard per batch: an exact row gather       -> 0 GiB on the GPU
  - lm_head keeps only the 8 option-letter rows (the feature only uses those 8 logits) -> 64 KiB instead of 1.9 GiB
  - use_cache=False, batches of 8 length-sorted prompts, split when 8 x longest prompt > MAX_BATCH_TOKENS

Stages (separate commands; the held-out splits are scored only by `final`):
  dryrun    CPU only: tokenizer/template, prompts of 3 train songs, meta-device model, 4-layer CPU load test
  smoke     GPU: peak VRAM on the longest train batches, throughput on 64 train prompts, output check (no labels)
  features  GPU: features for train/valid/test + memorisation diagnostic -> outputs/cache/explore/r3b_llm9b.npz
  select    repeated CV + LOCO + diagnostics on train -> outputs/explore3b_results.json
  final     held-out report, once, after round 3's held-out report

Run:  CUDA_VISIBLE_DEVICES=-1 uv run --group explore explore3b.py dryrun
      uv run --group explore explore3b.py smoke | features | select | final  [--control-groups qemb,km]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

import explore as E
import explore3 as X3
import train as T

warnings.filterwarnings("ignore")
DEV = T.DEVICE
OUT, CACHE, log = E.OUT, E.CACHE, E.log
GROUP = "llm9b"
LLM9_ID = "Qwen/Qwen3.5-9B"
CODE_VERSION = "explore3b-rev2"  # part of every cache key: bump when anything that shapes the features changes
FEATURES = CACHE / "r3b_llm9b.npz"
SMOKE_JSON = OUT / "explore3b_smoke.json"
MEMORY_LOG = OUT / "explore3b_memory_log.json"   # every batch-size-1 memory failure (gates the double-quant fallback)
RESULTS_JSON = OUT / "explore3b_results.json"
FINAL_MARKER = OUT / "explore3b_final.started"  # created exclusively before any held-out number is computed
R3_RESULTS_JSON = OUT / "explore3_results.json"
# round 3's train pool k-means losses as printed in outputs/explore3_log.txt; used only while explore3_results.json
# does not exist yet (provisional runs), otherwise the value in that file is the reference
R3_KMEANS_LOSS_LOG = {"km": 65.43993377685547, "em": 67.35668182373047}
EMBED_KEY, HEAD_KEY = "model.language_model.embed_tokens.weight", "lm_head.weight"
# pre-registered settings; only the memory / runtime fallback rules of the pre-registration may change them
BATCH_SIZE = 8            # as round 3
MAX_BATCH_TOKENS = 4096   # a batch of 8 is split when 8 x its longest prompt exceeds this (bounds activation memory)
MIN_FREE_GIB = 6.5        # never start on a GPU with less free memory: another session shares it
MIN_FREE_COMMIT_GIB = 8.5 # nor with less free Windows commit charge, measured in-process after CUDA init. On this
                          # machine (WDDM) CUDA allocations are charged to commit (3 GiB cudaMalloc = +3 GiB): the run
                          # grows by <= PEAK_LIMIT_GIB on the GPU + ~1.5 GiB on the CPU (smoke: 2.6 -> 9.5 GiB peak)
PEAK_LIMIT_GIB = 6.0      # smoke: torch max_memory_reserved on the longest train batches must not exceed this
RUNTIME_LIMIT_H = 12.0    # smoke: projected time for every prompt must not exceed this
LOGIT_TOL = 0.25          # smoke: |GPU 8-row logits - CPU fp32 full-lm_head logits at the letters|
N_SMOKE = 64


# ----------------------------------------------------------------------------- small utilities
def atomic_savez(path: Path, **arrays) -> None:
    """Write to a temporary file, then rename: an interruption never leaves a truncated cache behind."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_unlabelled(name: str) -> pd.DataFrame:
    """valid/test features only (no *_labels.csv): labels are read by `final` alone. Same rows, order and tags/title
    handling as train.load_split (its inner merge on trackID keeps the order of the features file)."""
    df = pd.read_csv(T.DATA / f"{name}_features.csv")
    df["tags"] = df["tags"].fillna("")
    df["title"] = df["title"].fillna("")
    return df


def splits_without_heldout_labels() -> dict[str, pd.DataFrame]:
    return {"train": T.load_split("train"), "valid": load_unlabelled("valid"), "test": load_unlabelled("test")}


def read_memory_log() -> list[dict]:
    return json.loads(MEMORY_LOG.read_text(encoding="utf-8")) if MEMORY_LOG.exists() else []


def log_memory_failure(event: dict) -> None:
    atomic_write_text(MEMORY_LOG, json.dumps(read_memory_log() + [event], indent=1))


def gpu_free_gib() -> tuple[float, float]:
    free, total = torch.cuda.mem_get_info()
    return round(free / 2 ** 30, 3), round(total / 2 ** 30, 3)


def other_jobs_running() -> list[str]:
    """explore3 / explore4 processes share cache names with this script (last writer wins)."""
    import psutil
    hits = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except (psutil.Error, TypeError):
            continue
        if p.info["pid"] != os.getpid() and any(s in cmd for s in ("explore3.py", "explore4.py")):
            hits.append(f"{p.info['pid']}: {cmd[:120]}")
    return hits


# ----------------------------------------------------------------------------- model
def snapshot() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(LLM9_ID, local_files_only=True)  # offline: the weights are already in the HF cache


class Checkpoint:
    """Reads single BF16 tensors, or some of their rows, as raw bytes at the offsets in the safetensors header.

    Why not safetensors.safe_open (measured on this machine, 2026-11-27): the mmap backend returns zero-copy views
    that crashed once their handle was closed, and on Windows the mapping reserves commit charge for the whole
    5 GB shard; the pread backend took 0.64 s and peaked at 6.4 GiB of commit to return ONE row. The system had
    ~11 GiB of free commit, shared with other jobs. A plain read costs exactly the bytes asked for."""

    def __init__(self, path: str):
        self.path = path
        self.where = json.loads((Path(path) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self._headers: dict = {}

    DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}

    def _locate(self, key: str) -> tuple[str, int, list[int], torch.dtype]:
        shard = os.path.join(self.path, self.where[key])
        if shard not in self._headers:
            with open(shard, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self._headers[shard] = (8 + n, json.loads(fh.read(n)))
        data_start, header = self._headers[shard]
        meta = header[key]
        dtype = self.DTYPES[meta["dtype"]]
        begin, end = meta["data_offsets"]
        assert end - begin == math.prod(meta["shape"]) * dtype.itemsize, f"{key}: size does not match its header"
        return shard, data_start + begin, meta["shape"], dtype

    @staticmethod
    def _read(fh, offset: int, nbytes: int) -> bytearray:
        buf = bytearray(nbytes)
        fh.seek(offset)
        assert fh.readinto(buf) == nbytes, "short read"
        return buf

    def row_block(self, key: str, start: int, stop: int) -> torch.Tensor:
        shard, off, shape, dtype = self._locate(key)
        row = math.prod(shape[1:]) * dtype.itemsize
        with open(shard, "rb") as fh:
            buf = self._read(fh, off + start * row, (stop - start) * row)
        return torch.frombuffer(buf, dtype=dtype).view(stop - start, *shape[1:])

    def tensor(self, key: str) -> torch.Tensor:
        shape = self._locate(key)[2]
        return self.row_block(key, 0, shape[0]).view(*shape)

    def rows(self, key: str, rows) -> torch.Tensor:
        shard, off, shape, dtype = self._locate(key)
        row = math.prod(shape[1:]) * dtype.itemsize
        with open(shard, "rb") as fh:
            bufs = [self._read(fh, off + int(r) * row, row) for r in rows]
        return torch.frombuffer(bytearray(b"".join(bufs)), dtype=dtype).view(len(bufs), *shape[1:])


class LazyTensor:
    """Stands in for a safetensors slice in transformers' loader, whose only access is `tensor[...]` when it
    materialises a parameter (one at a time when quantising on the fly). The bytes are read then, with seek/read:
    no memory map, no shard-sized buffer; the loader's dtype cast and bitsandbytes quantisation are unchanged."""

    def __init__(self, ck: Checkpoint, key: str):
        self.ck, self.key = ck, key

    def __getitem__(self, idx):
        assert idx is Ellipsis, idx
        return self.ck.tensor(self.key)


def decoder_state_dict(ck: Checkpoint, n_layers: int) -> dict[str, LazyTensor]:
    """Checkpoint keys of the text decoder (original names; transformers renames them), without embed_tokens."""
    keep = lambda k: (k.startswith("model.language_model.") and "embed_tokens" not in k and
                      (not k.startswith("model.language_model.layers.") or int(k.split(".")[3]) < n_layers))
    return {k: LazyTensor(ck, k) for k in ck.where if keep(k)}


class DiskEmbedding:
    """embed_tokens lookup without holding the table: the rows of the tokens in a batch are read from the shard
    (a few hundred 8 KiB reads). The values equal F.embedding on the full table exactly (same bytes, same rows),
    and neither GPU memory nor 1.9 GiB of RAM / commit charge is spent on the table."""

    def __init__(self, ck: Checkpoint, key: str = EMBED_KEY):
        self.ck, self.key = ck, key

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        uniq, inv = torch.unique(ids, return_inverse=True)  # sorted: reads move forward through the file
        return F.embedding(inv, self.ck.rows(self.key, uniq.tolist()))


def decoder_class():
    from transformers import Qwen3_5ForCausalLM
    from transformers.conversion_mapping import (get_checkpoint_conversion_mapping,
                                                 register_checkpoint_conversion_mapping)

    class Qwen35Decoder(Qwen3_5ForCausalLM):
        """Qwen3.5 text decoder without embed_tokens and lm_head (both are read separately, see load_llm9b).
        The checkpoint's model.language_model.* keys are renamed to model.*; vision tower, MTP head, embeddings
        and lm_head are unexpected keys and are never read from disk."""
        _keys_to_ignore_on_load_unexpected = [r"^mtp\.", r"^model\.visual\.", r"^lm_head\.", r"embed_tokens\."]

        def __init__(self, config):
            super().__init__(config)
            self.model.embed_tokens = None
            self.lm_head = None

    # transformers skips its built-in key mappings for model classes defined outside the library, so register the
    # one it uses for Qwen3_5ForCausalLM (qwen3_5_text: PrefixChange model.language_model.* -> model.*) by class name
    register_checkpoint_conversion_mapping(Qwen35Decoder.__name__, get_checkpoint_conversion_mapping("qwen3_5_text"),
                                           overwrite=True)
    return Qwen35Decoder


def letter_ids(tok) -> list[int]:
    ids = [tok.encode(L, add_special_tokens=False) for L in X3.LETTERS]
    assert all(len(i) == 1 for i in ids), f"option letters are not single tokens: {ids}"
    return [i[0] for i in ids]


def load_llm9b(device: str = "cuda:0", double_quant: bool = False, n_layers: int | None = None,
               loader: str = "stream", standard_dir: str | None = None) -> dict:
    """n_layers: first n decoder layers only (dry run / equivalence test).
    loader="stream" (amendment 2): transformers' own from_pretrained with a lazy state dict whose tensors are read
    with seek/read, because its safetensors loader opens every 5 GB shard at once (os error 1455 on this machine).
    loader="standard": the unmodified path from `standard_dir` (used only to verify that both give the same bits)."""
    from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig
    path = snapshot()
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    cfg = AutoConfig.from_pretrained(path).get_text_config()
    if n_layers is not None:
        cfg.num_hidden_layers, cfg.layer_types = n_layers, cfg.layer_types[:n_layers]
    kw, quant = {}, None
    if device != "cpu":  # round 3's quantisation config (+ double quant only as a pre-registered memory fallback)
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                                       bnb_4bit_use_double_quant=double_quant)
        quant = {k: str(v) for k, v in kw["quantization_config"].to_dict().items()
                 if k.startswith(("load_in", "bnb_4bit"))}
    lids = letter_ids(tok)
    # everything that shapes the features (but not the batching, which only changes rounding): part of every cache key
    run_key = json.dumps({"model": LLM9_ID, "snapshot": Path(path).name, "device": "cpu" if device == "cpu" else "cuda",
                          "n_layers": n_layers, "quant": quant, "double_quant": double_quant, "letter_ids": lids,
                          "prompt_sha1": hashlib.sha1(X3.PROMPT.encode("utf-8")).hexdigest(), "code": CODE_VERSION,
                          "loader": loader, "embedding": "disk rows"}, sort_keys=True)
    ck = Checkpoint(path)
    common = dict(config=cfg, device_map={"": device}, output_loading_info=True, **kw)
    if loader == "stream":
        sd = decoder_state_dict(ck, cfg.num_hidden_layers)
        lm, info = decoder_class().from_pretrained(None, state_dict=sd, **common)
    else:
        lm, info = decoder_class().from_pretrained(standard_dir, **common)
    assert not info["missing_keys"], f"decoder weights missing from the checkpoint: {sorted(info['missing_keys'])[:5]}"
    assert not info.get("mismatched_keys"), f"shape mismatch: {info['mismatched_keys']}"
    lm.eval()
    head8 = ck.rows(HEAD_KEY, lids).to(device)  # == lm_head.weight[letter_ids], bf16 [8, hidden]
    emb = DiskEmbedding(ck)
    name = (f"{LLM9_ID}@{Path(path).name[:7]} (text decoder, 4-bit NF4{' + double quant' if double_quant else ''}, "
            f"lm_head 8 letter rows, CPU embeddings)" if device != "cpu" else f"{LLM9_ID} dry run ({n_layers} layers, bf16)")
    return {"lm": lm, "tok": tok, "embed": emb, "head8": head8, "letter_ids": lids, "device": device,
            "ck": ck, "name": name, "info": info, "oom_splits": 0, "double_quant": double_quant,
            "run_key": run_key, "key8": hashlib.sha1(run_key.encode("utf-8")).hexdigest()[:8]}


@torch.inference_mode()
def letter_logprobs(M: dict, enc) -> tuple[torch.Tensor, torch.Tensor]:
    """Same quantity as explore3.llm_scores: log_softmax over the 8 letter logits at the last prompt position."""
    x = M["embed"](enc["input_ids"]).to(M["device"])
    h = M["lm"].model(inputs_embeds=x, attention_mask=enc["attention_mask"].to(M["device"]),
                      use_cache=False).last_hidden_state[:, -1]  # left padding: last position = answer slot
    logits = F.linear(h, M["head8"]).float()  # = lm_head(h)[:, letter_ids] (same rows, same bf16 linear)
    return torch.log_softmax(logits, -1), h


def build_prompts(tok, tags: list[str], titles: list[str] | None = None) -> list[str]:
    """Exactly explore3.llm_scores' prompts (round-3 PROMPT, chat template, enable_thinking=False)."""
    out = []
    for i, t in enumerate(tags):
        title_line = f"Title: {titles[i]}\n" if titles is not None else ""
        msg = [{"role": "user", "content": X3.PROMPT.format(title_line=title_line, tags=t)}]
        out.append(tok.apply_chat_template(msg, add_generation_prompt=True, tokenize=False, enable_thinking=False))
    return out


def token_lengths(tok, prompts: list[str]) -> np.ndarray:
    return np.array([len(i) for i in tok(prompts)["input_ids"]])


def plan_batches(prompts: list[str], n_tok: np.ndarray, max_tokens: int = MAX_BATCH_TOKENS) -> list[np.ndarray]:
    order = np.argsort([len(p) for p in prompts])  # as round 3: length-sorted batches waste less padding
    out = []
    for b in range(0, len(order), BATCH_SIZE):
        idx = order[b:b + BATCH_SIZE]
        step = max(1, min(len(idx), max_tokens // int(n_tok[idx].max())))
        out += [idx[i:i + step] for i in range(0, len(idx), step)]
    return out


def padded_tokens(batches, n_tok) -> int:
    return int(sum(len(b) * n_tok[b].max() for b in batches))


def run_batch(M: dict, texts: list[str]) -> np.ndarray:
    """Pre-registered OOM rule: split the batch in two (padding is neutral, so only rounding can change)."""
    enc = M["tok"](texts, return_tensors="pt", padding=True)
    n_pos = int(enc["input_ids"].shape[1])
    oom = False
    try:
        return letter_logprobs(M, enc)[0].cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        oom = True  # leave the except block first: its traceback still references the failed batch's GPU tensors
    assert oom
    torch.cuda.empty_cache()
    free, total = gpu_free_gib()
    if len(texts) == 1:
        log(f"    OOM at 1 x {n_pos} tokens with {free} of {total} GiB free after empty_cache -> stop")
        raise torch.cuda.OutOfMemoryError(f"single prompt of {n_pos} tokens does not fit ({free} GiB free)")
    M["oom_splits"] += 1
    log(f"    OOM at {len(texts)} x {n_pos} tokens ({free} of {total} GiB free after empty_cache) -> split in two")
    h = len(texts) // 2
    return np.vstack([run_batch(M, texts[:h]), run_batch(M, texts[h:])])


def llm9b_scores(M: dict, prompts: list[str], tag: str | None, max_tokens: int = MAX_BATCH_TOKENS,
                 on_save=None) -> np.ndarray:
    """Letter log-probs for every prompt. With a tag, progress is saved atomically every 50 batches in a part file
    keyed by the run configuration (M["run_key"]) and the exact prompts, so a resume can never mix configurations;
    the batching may differ between sessions (fallback 3), since it only changes rounding."""
    n_tok = token_lengths(M["tok"], prompts)
    batches = plan_batches(prompts, n_tok, max_tokens)
    out, done = np.zeros((len(prompts), len(X3.LETTERS)), np.float32), np.zeros(len(prompts), bool)
    digest = hashlib.sha1((M["run_key"] + "\x00" + "\x00".join(prompts)).encode("utf-8")).hexdigest()
    part = CACHE / f"r3b_llm9b_part_{tag}_{M['key8']}.npz" if tag else None
    if part is not None and part.exists():
        with np.load(part, allow_pickle=False) as z:  # closed again: Windows cannot replace a file that is open
            if str(z["digest"]) != digest or str(z["run_key"]) != M["run_key"]:
                raise RuntimeError(f"{part} was written for other prompts or another configuration; refusing to mix")
            out, done = z["out"].copy(), z["done"].copy()
        assert np.isfinite(out[done]).all(), f"{part} holds non-finite values"
        log(f"    resuming {tag}: {int(done.sum())}/{len(done)} prompts cached")

    def save():
        if part is not None:
            atomic_savez(part, out=out, done=done, digest=np.array(digest), run_key=np.array(M["run_key"]))
            if on_save is not None:
                on_save()

    t0 = time.time()
    for bi, idx in enumerate(batches):
        if done[idx].all():
            continue
        r = run_batch(M, [prompts[i] for i in idx])
        if not np.isfinite(r).all():  # never cache (or resume from) a non-finite batch
            raise RuntimeError(f"non-finite log-probs in {tag} batch {bi} (prompts {idx.tolist()})")
        out[idx], done[idx] = r, True
        if bi % 100 == 0:
            log(f"    llm9b {tag} batch {bi + 1}/{len(batches)}  ({time.time() - t0:.0f}s)")
        if bi % 50 == 49:
            save()
    save()
    assert done.all() and np.isfinite(out).all()
    return out


def free_commit_gib() -> float:
    """Windows commit charge still available (RAM + page file). from_pretrained opens all 4 shards with
    safetensors' pread backend: opening one 5.3 GB shard peaked at 6.5 GiB of commit and kept 1.5 GiB (measured)."""
    if os.name != "nt":
        return float("inf")
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                      "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                      "ullAvailExtendedVirtual")]
    s = MemoryStatus()
    s.dwLength = ctypes.sizeof(MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.ullAvailPageFile / 2 ** 30


def peak_commit_gib() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_pagefile", mi.rss) / 2 ** 30


def wait_for_gpu(hours: float) -> tuple[float, float]:
    """Pre-registered start rule: enough free GPU memory AND enough free commit charge, else wait."""
    deadline = time.time() + hours * 3600
    while True:
        free, total = (x / 2 ** 30 for x in torch.cuda.mem_get_info())
        commit = free_commit_gib()
        if free >= MIN_FREE_GIB and commit >= MIN_FREE_COMMIT_GIB:
            return free, total
        msg = (f"{free:.2f} of {total:.2f} GiB free on the GPU (need {MIN_FREE_GIB}), "
               f"{commit:.1f} GiB free commit charge (need {MIN_FREE_COMMIT_GIB})")
        if time.time() > deadline:
            raise SystemExit(f"not starting: {msg}")
        log(f"  waiting: {msg}")
        time.sleep(60)


def diag_subset(y_train: np.ndarray) -> np.ndarray:
    """Round 3's memorisation subset (same call, same seed)."""
    return next(StratifiedShuffleSplit(1, train_size=X3.N_DIAG, random_state=0).split(np.zeros(len(y_train)), y_train))[0]


def train_labels(train: pd.DataFrame) -> np.ndarray:
    return LabelEncoder().fit(train["genre"]).transform(train["genre"])


# ----------------------------------------------------------------------------- stage: dryrun (CPU)
def stage_dryrun(args):
    assert DEV == "cpu", "the dry run must not see the GPU: prefix the command with CUDA_VISIBLE_DEVICES=-1"
    from transformers import AutoConfig, AutoTokenizer
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key
    path = snapshot()
    tr = T.load_split("train")  # train only
    # the label-free loader used for valid/test must give load_split's frame minus the label (checked on train)
    assert load_unlabelled("train").equals(tr.drop(columns="genre")), "load_unlabelled differs from load_split"
    log("load_unlabelled('train') == load_split('train') without the genre column")
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    lids = letter_ids(tok)
    log(f"tokenizer {type(tok).__name__}: letters {dict(zip(X3.LETTERS, lids))} (single tokens), "
        f"pad {tok.pad_token!r}, padding_side {tok.padding_side}")
    p3 = build_prompts(tok, tr["tags"].iloc[:3].tolist())
    assert p3[0].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"), repr(p3[0][-60:])
    enc3 = tok(p3)["input_ids"]
    for p, e in zip(p3, enc3):
        assert e == tok.encode(p, add_special_tokens=False), "tokenizer adds special tokens"
        for L, lid in zip(X3.LETTERS, lids):  # the answer letter is its own token right after the prompt
            assert tok.encode(p + L, add_special_tokens=False) == e + [lid]
    log(f"prompt of train song 0:\n{p3[0]}")
    log(f"token counts of train songs 0-2: {[len(e) for e in enc3]}; generation prompt ends with "
        f"{tok.convert_ids_to_tokens(enc3[0][-5:])}")
    prompts = build_prompts(tok, tr["tags"].tolist())
    n_tok = token_lengths(tok, prompts)
    batches = plan_batches(prompts, n_tok)
    sub = diag_subset(train_labels(tr))
    dp = build_prompts(tok, tr["tags"].iloc[sub].tolist(), tr["title"].iloc[sub].tolist())
    d_tok = token_lengths(tok, dp)
    log(f"train prompts: mean {n_tok.mean():.1f}, p95 {np.percentile(n_tok, 95):.0f}, max {n_tok.max()} tokens; "
        f"{len(batches)} batches ({sum(len(b) < BATCH_SIZE for b in batches)} smaller than {BATCH_SIZE}), "
        f"{padded_tokens(batches, n_tok)} padded tokens; diag tags+title: mean {d_tok.mean():.1f}, "
        f"{padded_tokens(plan_batches(dp, d_tok), d_tok)} padded tokens")

    cfg = AutoConfig.from_pretrained(path).get_text_config()
    with torch.device("meta"):  # accelerate's init_empty_weights first allocates each parameter on the CPU (3.8 GiB)
        meta = decoder_class()(cfg)
    sd = meta.state_dict()
    n = sum(p.numel() for p in meta.parameters())
    wm = get_model_conversion_mapping(meta)
    ren, conv = [w for w in wm if isinstance(w, WeightRenaming)], [w for w in wm if isinstance(w, WeightConverter)]
    ck = Checkpoint(path)
    renamed = {k: rename_source_key(k, ren, conv, meta.base_model_prefix, sd)[0] for k in ck.where}
    unexpected = sorted({".".join(v.split(".")[:2]) for v in renamed.values() if v not in sd})
    missing = sorted(set(sd) - set(renamed.values()))
    lin = sum(m.weight.numel() for m in meta.modules() if isinstance(m, torch.nn.Linear))
    log(f"meta {type(meta).__name__}: {n / 1e9:.4f} B params ({lin / 1e9:.4f} B in Linear layers -> NF4 "
        f"{lin * (0.5 + 4 / 64) / 2 ** 30:.2f} GiB); conversion {[type(w).__name__ for w in wm][:1]}; checkpoint "
        f"keys {len(ck.where)}, missing {len(missing)} {missing[:3]}, unexpected prefixes {unexpected}")
    assert not missing and meta.lm_head is None and meta.model.embed_tokens is None
    if args.dry_layers == 0:
        log(f"--dry-layers 0: no weights loaded; process peak commit {peak_commit_gib():.2f} GiB")
        return

    k = args.dry_layers
    M = load_llm9b("cpu", n_layers=k)
    up = "model.language_model.layers.0.mlp.up_proj.weight"
    w = ck.tensor(up)  # the raw reader must reproduce what transformers' own loader produced
    assert torch.equal(M["lm"].model.layers[0].mlp.up_proj.weight, w), "raw read differs from the loaded weight"
    assert torch.equal(ck.rows(up, [0, 5, w.shape[0] - 1]), w[[0, 5, w.shape[0] - 1]]), "row reads are misaligned"
    log(f"CPU load of the first {k} layers ({[cfg.layer_types[i] for i in range(k)]}): missing "
        f"{sorted(M['info']['missing_keys'])}, {len(M['info']['unexpected_keys'])} unexpected keys ignored, "
        f"weights equal the checkpoint")
    lp = llm9b_scores(M, p3, None)
    log(f"forward of 3 train prompts through {k} layers: shape {lp.shape}, finite {bool(np.isfinite(lp).all())}, "
        f"rows sum to 1: {bool(np.allclose(np.exp(lp).sum(1), 1, atol=1e-5))}")
    # the 8-row head equals the full lm_head restricted to the letter ids (shown on the first 32768 rows)
    enc = tok(p3, return_tensors="pt", padding=True)
    _, h = letter_logprobs(M, enc)
    full = F.linear(h, ck.row_block(HEAD_KEY, 0, 32768))[:, lids].float()
    eight = F.linear(h, M["head8"]).float()
    log(f"8-row head vs full lm_head block at the letter ids: max |diff| {float((full - eight).abs().max()):.3g}")
    log(f"process peak commit {peak_commit_gib():.2f} GiB; system free commit now {free_commit_gib():.1f} GiB")


# ----------------------------------------------------------------------------- stage: smoke (GPU, no labels)
def full_vocab_check(h: torch.Tensor, block, vocab: int, lids: list[int], chunk: int = 16384) -> dict:
    """Probability mass on the 8 letters under the full-vocabulary softmax, and the full-vocabulary argmax.
    block(start, stop) returns rows of lm_head, so the 1.9 GiB matrix is never held at once."""
    h = h.float().cpu()
    lse = best = arg = None
    for s in range(0, vocab, chunk):
        z = h @ block(s, min(s + chunk, vocab)).float().T
        m, a = z.max(1)
        if lse is None:
            lse, best, arg = torch.logsumexp(z, 1), m, a + s
        else:
            lse, arg, best = torch.logaddexp(lse, torch.logsumexp(z, 1)), torch.where(m > best, a + s, arg), torch.maximum(best, m)
    letters = h @ torch.cat([block(i, i + 1) for i in lids]).float().T
    mass = torch.exp(letters - lse[:, None]).sum(1)
    return {"letter_logits_fp32": letters, "mass": mass, "argmax_is_letter": torch.isin(arg, torch.tensor(lids))}


def double_quant_allowed() -> tuple[bool, list[dict]]:
    """Fallback 2 (double quant, the only weight-changing fallback) needs a batch-size-1 memory failure that
    reproduced: >= 2 such failures without double quant, each in a session that started with >= MIN_FREE_GIB free
    (so a spike of the other GPU session cannot trigger it)."""
    fails = [e for e in read_memory_log() if not e["double_quant"] and e["free_gib_at_start"] >= MIN_FREE_GIB]
    return len(fails) >= 2, fails


def stage_smoke(args):
    assert torch.cuda.is_available(), "the smoke test needs the GPU"
    if args.double_quant:
        ok, fails = double_quant_allowed()
        if not ok:
            raise SystemExit(f"--double-quant needs a reproduced batch-size-1 memory failure ({len(fails)} logged in "
                             f"{MEMORY_LOG}); rerun the smoke test without it first")
    free, total = wait_for_gpu(args.wait_hours)
    log(f"smoke test: {free:.2f} of {total:.2f} GiB free")
    tr = T.load_split("train")  # train only; the labels select round 3's diagnostic subset and nothing else
    t0 = time.time()
    M = load_llm9b(double_quant=args.double_quant)
    rep = {"model": M["name"], "load_s": round(time.time() - t0, 1), "double_quant": args.double_quant,
           "free_gib_at_start": round(free, 2), "total_gib": round(total, 2),
           "after_load_allocated_gib": round(torch.cuda.memory_allocated() / 2 ** 30, 3),
           "after_load_reserved_gib": round(torch.cuda.memory_reserved() / 2 ** 30, 3)}
    log(f"  loaded in {rep['load_s']}s: {rep['after_load_allocated_gib']} GiB allocated")
    tok = M["tok"]
    prompts = build_prompts(tok, tr["tags"].tolist())
    n_tok = token_lengths(tok, prompts)

    # 1. peak memory on the two largest planned batches; halve the token budget until it fits (pre-registered)
    budget, peaks = args.max_batch_tokens or MAX_BATCH_TOKENS, {}
    while True:
        batches = plan_batches(prompts, n_tok, budget)
        worst = sorted(batches, key=lambda b: -len(b) * int(n_tok[b].max()))[:2]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        oom = False
        try:
            for b in worst:
                letter_logprobs(M, tok([prompts[i] for i in b], return_tensors="pt", padding=True))
        except torch.cuda.OutOfMemoryError:
            oom = True  # handled below, outside the except block (its traceback holds the batch's GPU tensors)
        if oom:
            torch.cuda.empty_cache()
            peak = float("inf")
            log(f"  OOM at budget {budget}; GPU free/total after empty_cache {gpu_free_gib()} GiB")
        else:
            peak = torch.cuda.max_memory_reserved() / 2 ** 30
        peaks[budget] = {"shapes": [[len(b), int(n_tok[b].max())] for b in worst], "reserved_gib": round(peak, 3),
                         "allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "oom": oom}
        log(f"  budget {budget}: worst batches {peaks[budget]['shapes']} -> peak reserved {peak:.2f} GiB")
        if peak <= PEAK_LIMIT_GIB or budget <= int(n_tok.max()):
            break
        budget //= 2
    rep["peak_by_budget"], rep["max_batch_tokens"], rep["peak_reserved_gib"] = peaks, budget, round(peak, 3)
    if peak > PEAK_LIMIT_GIB:  # even single prompts do not fit: record it for the double-quant gate
        log_memory_failure({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "smoke",
                            "double_quant": args.double_quant, "free_gib_at_start": round(free, 3),
                            "peak_reserved_gib": peak if peak != float("inf") else "OOM", "gpu_free_now": gpu_free_gib()})

    # 2. throughput on 64 random train prompts, batched like the real run
    sm = np.random.default_rng(0).choice(len(prompts), N_SMOKE, replace=False)
    sp, st = [prompts[i] for i in sm], n_tok[sm]
    sb = plan_batches(sp, st, budget)
    lps, hs = [], []
    torch.cuda.synchronize()
    t1 = time.time()
    for b in sb:
        lp, h = letter_logprobs(M, tok([sp[i] for i in b], return_tensors="pt", padding=True))
        lps.append(lp.cpu())
        hs.append(h.cpu())
    torch.cuda.synchronize()
    sec_tok = (time.time() - t1) / padded_tokens(sb, st)
    order = np.concatenate(sb)
    lp, h = torch.cat(lps), torch.cat(hs)
    # padding neutrality: 8 of the 64 prompts again, one at a time (no padding at all), vs their batched values
    pos = {int(j): i for i, j in enumerate(order)}
    single = torch.cat([letter_logprobs(M, tok([sp[j]], return_tensors="pt", padding=True))[0].cpu() for j in range(8)])
    rep["padding_check"] = {"prompts": 8, "max_abs_dlogprob_unbatched_vs_batched":
                            round(float((single - lp[[pos[j] for j in range(8)]]).abs().max()), 5)}
    log(f"  padding check: {rep['padding_check']}")
    sub = diag_subset(train_labels(tr))
    dp = build_prompts(tok, tr["tags"].iloc[sub].tolist(), tr["title"].iloc[sub].tolist())
    d_tok = token_lengths(tok, dp)
    tr_pad = padded_tokens(plan_batches(prompts, n_tok, budget), n_tok)
    proj = {"train": tr_pad, "diag_title": padded_tokens(plan_batches(dp, d_tok, budget), d_tok),
            "valid+test (train mean)": int((450 + 428) * tr_pad / len(prompts))}
    rep["throughput"] = {"prompts": N_SMOKE, "seconds": round(sec_tok * padded_tokens(sb, st), 2),
                         "padded_tokens_per_s": round(1 / sec_tok, 1), "projected_padded_tokens": proj,
                         "projected_hours": round(sum(proj.values()) * sec_tok / 3600, 2)}
    log(f"  throughput {rep['throughput']}")

    # 3. output check on the same 64 train prompts (no labels)
    vocab = M["ck"]._locate(HEAD_KEY)[2][0]  # full lm_head, read in chunks (smoke test only)
    chk = full_vocab_check(h, lambda s, e: M["ck"].row_block(HEAD_KEY, s, e), vocab, M["letter_ids"])
    gpu_logits = torch.cat([F.linear(hh.to(M["device"]), M["head8"]).float().cpu() for hh in hs])
    diff = float((chk["letter_logits_fp32"] - gpu_logits).abs().max())
    hist = np.bincount(lp.argmax(1).numpy(), minlength=8)
    rep["output_check"] = {"finite": bool(torch.isfinite(lp).all()), "max_abs_logit_diff_vs_cpu_fp32": round(diff, 4),
                           "letter_mass_full_vocab(mean, min)": [round(float(chk["mass"].mean()), 4),
                                                                 round(float(chk["mass"].min()), 4)],
                           "full_vocab_argmax_is_letter": round(float(chk["argmax_is_letter"].float().mean()), 4),
                           "argmax_letter_histogram": dict(zip(X3.LETTERS, hist.tolist())),
                           "mean_entropy_8way_nats": round(float(-(lp.exp() * lp).sum(1).mean()), 4),
                           "smoke_prompt_order": order.tolist()}
    log(f"  output check: { {k: v for k, v in rep['output_check'].items() if k != 'smoke_prompt_order'} }")
    reasons = []
    if not rep["output_check"]["finite"] or diff > LOGIT_TOL:
        reasons.append("output check failed (implementation bug: fix and rerun the smoke test)")
    if peak > PEAK_LIMIT_GIB:
        if args.double_quant:
            reasons.append("does not fit with double quant at batch size 1: round 3b is infeasible on this GPU")
        elif double_quant_allowed()[0]:
            reasons.append("batch-size-1 memory failure reproduced: rerun the smoke test with --double-quant")
        else:
            reasons.append("does not fit at batch size 1: rerun the smoke test (it starts only with "
                           f">= {MIN_FREE_GIB} GiB free); --double-quant only if this reproduces")
    if rep["throughput"]["projected_hours"] > RUNTIME_LIMIT_H:
        reasons.append(f"projected runtime > {RUNTIME_LIMIT_H} h: round 3b is infeasible on this GPU")
    rep["run_key"], rep["tf32_matmul"] = M["run_key"], bool(torch.backends.cuda.matmul.allow_tf32)
    rep["process_peak_commit_gib"], rep["free_commit_gib_at_end"] = round(peak_commit_gib(), 2), round(free_commit_gib(), 1)
    rep["go"], rep["reasons"] = not reasons, reasons
    atomic_write_text(SMOKE_JSON, json.dumps(rep, indent=2))
    log(f"-> {'GO' if rep['go'] else 'NO GO: ' + '; '.join(reasons)}  (saved {SMOKE_JSON})")


# ----------------------------------------------------------------------------- stage: features (GPU)
def stage_features(args):
    assert torch.cuda.is_available(), "feature extraction needs the GPU"
    if FEATURES.exists():
        log(f"{FEATURES} already exists; nothing to do")
        return
    smoke = json.loads(SMOKE_JSON.read_text(encoding="utf-8")) if SMOKE_JSON.exists() else {}
    if not smoke.get("go"):
        raise SystemExit(f"run the smoke test first and get GO ({SMOKE_JSON}: {smoke.get('reasons')})")
    budget = smoke["max_batch_tokens"]
    if args.max_batch_tokens is not None:  # fallback 3: a resume may lower the budget, never raise it above the smoke's
        budget = min(args.max_batch_tokens, budget)
        log(f"max batch tokens {budget} (requested {args.max_batch_tokens}, smoke {smoke['max_batch_tokens']})")
    splits = splits_without_heldout_labels()  # valid/test labels are never read here
    tr = splits["train"]
    sub = diag_subset(train_labels(tr))  # checked before anything is extracted
    r3 = CACHE / "r3_llm.npz"
    if r3.exists():
        with np.load(r3, allow_pickle=False) as z:
            same = np.array_equal(sub, z["diag_idx"])
        if not same:
            raise SystemExit("memorisation subset differs from round 3's; not extracting")
    else:
        log(f"  warning: {r3} not found; memorisation subset not compared with round 3")
    free, _ = wait_for_gpu(args.wait_hours)
    t0 = time.time()
    M = load_llm9b(double_quant=smoke["double_quant"])
    if M["run_key"] != smoke.get("run_key"):
        raise SystemExit(f"configuration differs from the smoke-tested one:\n{M['run_key']}\n{smoke.get('run_key')}")
    prog_path = CACHE / f"r3b_llm9b_progress_{M['key8']}.json"
    prog = json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists() else \
        {"run_key": M["run_key"], "sessions": 0, "seconds": 0.0, "oom_splits": 0, "max_batch_tokens": []}
    assert prog["run_key"] == M["run_key"]
    prog["sessions"] += 1
    prog["max_batch_tokens"] = sorted(set(prog["max_batch_tokens"]) | {budget}, reverse=True)
    base_s, base_oom = prog["seconds"], prog["oom_splits"]

    def save_progress():  # counters are cumulative over all sessions of this configuration
        prog.update(seconds=round(base_s + time.time() - t0, 1), oom_splits=base_oom + M["oom_splits"])
        atomic_write_text(prog_path, json.dumps(prog, indent=1))

    save_progress()
    log(f"LLM: {M['name']}, max batch tokens {budget}, session {prog['sessions']}")
    torch.cuda.reset_peak_memory_stats()
    try:
        res = {k: llm9b_scores(M, build_prompts(M["tok"], df["tags"].tolist()), k, budget, save_progress)
               for k, df in splits.items()}
        res["diag_title"] = llm9b_scores(M, build_prompts(M["tok"], tr["tags"].iloc[sub].tolist(),
                                                          tr["title"].iloc[sub].tolist()), "diag_title", budget,
                                         save_progress)
    except torch.cuda.OutOfMemoryError as e:
        msg = str(e)  # a single prompt does not fit: record it (gates fallback 2) and stop; progress is cached
    else:
        msg = None
    if msg is not None:
        save_progress()
        log_memory_failure({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": "features",
                            "double_quant": smoke["double_quant"], "free_gib_at_start": round(free, 3),
                            "max_batch_tokens": budget, "error": msg, "gpu_free_now": gpu_free_gib()})
        raise SystemExit(f"stopped: {msg}. Resume later with --max-batch-tokens {max(1, budget // 2)} "
                         f"(pre-registered fallback 3); progress is in {CACHE}")
    save_progress()
    res["diag_idx"] = sub
    res["model_name"] = np.array(M["name"])
    res["run_info"] = np.array(json.dumps({**{k: v for k, v in prog.items() if k != "run_key"},
                                           "run_key": json.loads(M["run_key"]), "letter_ids": M["letter_ids"],
                                           "double_quant": smoke["double_quant"],
                                           "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                                           "peak_reserved_gib_last_session": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
                                           "process_peak_commit_gib_last_session": round(peak_commit_gib(), 2)}))
    atomic_savez(FEATURES, **res)
    log(f"saved {FEATURES}: {json.loads(str(res['run_info']))}")


# ----------------------------------------------------------------------------- stages: select / final
def control_groups(arg: str | None) -> tuple[tuple[str, ...], bool]:
    """C3 from round 3's results file; --control-groups must agree with it (or stands in, provisionally)."""
    r3 = None
    if R3_RESULTS_JSON.exists():
        sel = json.loads(R3_RESULTS_JSON.read_text(encoding="utf-8"))["summary"]["selected"]
        r3 = tuple(sel.split("+")[1:])  # "S*" -> (), "S*+qemb+km" -> ("qemb", "km")
    if arg is None:
        if r3 is None:
            raise SystemExit("round 3 has not finished: pass --control-groups for a provisional run")
        return r3, True
    cg = tuple(g for g in X3.GROUPS if g in arg.split(","))
    assert set(arg.split(",")) - {""} == set(cg), f"unknown control groups in {arg!r}; choose from {X3.GROUPS}"
    if r3 is not None and cg != r3:
        raise SystemExit(f"--control-groups {cg} disagrees with round 3's selection {r3}")
    return cg, r3 is not None


def song_arrays() -> dict[str, dict]:
    for p in (CACHE / "r3_llm.npz", CACHE / "r3_qemb.npz", FEATURES):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    def load(p):
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    return {"llm": load(CACHE / "r3_llm.npz"), "qemb": load(CACHE / "r3_qemb.npz"), GROUP: load(FEATURES)}


def add_llm9b_features(feats: dict, arr: dict[str, np.ndarray]) -> None:
    """Same handling as round 3's llm group: raw for XGB, standardised (fit on the pool only) for the MLP."""
    sc = StandardScaler().fit(arr["pool"])
    for k in feats:
        feats[k][f"{GROUP}_raw"], feats[k][f"{GROUP}_std"] = arr[k], sc.transform(arr[k]).astype(np.float32)


def check_kmeans_loss(losses: dict, groups: tuple[str, ...]) -> None:
    """If C3 uses km/em, the rebuilt cluster features must be round 3's (train pool k-means loss, relative 1e-4)."""
    used = [g for g in ("km", "em") if g in groups]
    if not used:
        return
    if R3_RESULTS_JSON.exists():
        ref, src = json.loads(R3_RESULTS_JSON.read_text(encoding="utf-8"))["diagnostics"]["kmeans_loss(km, em)"], "results"
    else:
        ref, src = R3_KMEANS_LOSS_LOG, "log"
    for g in used:
        rel = abs(losses[g] - float(ref[g])) / abs(float(ref[g]))
        log(f"  k-means loss {g}: rebuilt {losses[g]:.6f}, round 3 ({src}) {float(ref[g]):.6f}, relative diff {rel:.2e}")
        if rel > 1e-4:
            raise SystemExit(f"rebuilt {g} features differ from round 3 (relative k-means loss diff {rel:.2e})")


def train_feats(splits: dict, song: dict, groups: tuple[str, ...]) -> dict:
    feats = E.prepare(splits["train"], {"valid": splits["valid"], "test": splits["test"]}, "train")
    pick = lambda a: {"pool": a["train"], "valid": a["valid"], "test": a["test"]}
    losses = X3.add_round3_features(feats, {"llm": pick(song["llm"]), "qemb": pick(song["qemb"])})
    check_kmeans_loss(losses, groups)
    add_llm9b_features(feats, pick(song[GROUP]))
    return feats


def refuse_if_other_jobs(stage: str) -> None:
    jobs = other_jobs_running()
    if jobs:  # pre-registered operational rule: shared cache names, last writer wins
        raise SystemExit(f"`{stage}` must not run while explore3/explore4 jobs run:\n" + "\n".join(jobs))


def stage_select(args):
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    if "held_out" in rep or FINAL_MARKER.exists():
        raise SystemExit("the round-3b held-out report has started or exists; the selection is frozen")
    refuse_if_other_jobs("select")
    c3, confirmed = control_groups(args.control_groups)
    cand = c3 + (GROUP,)
    name = lambda g: "S*" + "".join(f"+{x}" for x in g)
    log(f"round 3b selection: control C3 = {name(c3)}{'' if confirmed else ' (PROVISIONAL: round 3 not finished)'}")
    song = song_arrays()
    splits = splits_without_heldout_labels()  # valid/test labels are never read before `final`
    y = train_labels(splits["train"])
    l9, l4, d = song[GROUP], song["llm"], song[GROUP]["diag_idx"]
    acc = lambda p, yy: (round(accuracy_score(yy, p.argmax(1)), 4), round(T.balanced_acc(yy, p), 4))
    diag = {"llm9b_model": str(l9["model_name"]), "llm9b_run_info": json.loads(str(l9["run_info"])),
            "zero_shot_train_tags_only(acc, bal_acc)": {"9B": acc(l9["train"], y), "4B": acc(l4["train"], y)},
            "memorisation_subset_tags_only": {"9B": acc(l9["train"][d], y[d]), "4B": acc(l4["train"][d], y[d])},
            "memorisation_subset_tags_plus_title": {"9B": acc(l9["diag_title"], y[d]), "4B": acc(l4["diag_title"], y[d])},
            "argmax_agreement_9B_vs_4B_train": round(float((l9["train"].argmax(1) == l4["train"].argmax(1)).mean()), 4),
            "argmax_letter_histogram_train_9B": dict(zip(X3.LETTERS, np.bincount(l9["train"].argmax(1), minlength=8).tolist()))}
    for m in ("9B", "4B"):
        diag[f"memorisation_gap_acc_pt_{m}"] = round(100 * (diag["memorisation_subset_tags_plus_title"][m][0]
                                                            - diag["memorisation_subset_tags_only"][m][0]), 2)
    log(f"diagnostics: {diag}")

    feats = train_feats(splits, song, c3)
    run = X3.Runner3("train", feats, y, ("valid", "test"))
    scores = {name(c3): X3.repeated_scores(run, c3, y), name(cand): X3.repeated_scores(run, cand, y)}
    passes = bool(E.beats(scores[name(cand)], scores[name(c3)]))
    for k_, v in scores.items():
        log(f"  {k_}: {np.round(v, 4).tolist()} mean={np.mean(v):.4f}")
    log(f"  {name(cand)} passes the repeated-CV rule: {passes} "
        f"(better in {int((np.array(scores[name(cand)]) > np.array(scores[name(c3)])).sum())}/5)")
    if c3:  # diagnostic only: the like-for-like comparison with round 3's +llm (4B)
        scores["S*"], scores[f"S*+{GROUP}"] = X3.repeated_scores(run, (), y), X3.repeated_scores(run, (GROUP,), y)
        log(f"  diagnostic S*+{GROUP}: mean {np.mean(scores[f'S*+{GROUP}']):.4f} vs S* {np.mean(scores['S*']):.4f}")
    log("leave-cluster-out (reported always; a gate only if the CV rule passed)")
    run.free_gpu()
    cid = KMeans(10, n_init=10, random_state=0).fit_predict(feats["pool"]["num"][:, :E.N_AUDIO_META])
    loco = {name(c3): X3.loco_score(feats, y, c3, cid), name(cand): X3.loco_score(feats, y, cand, cid)}
    log(f"  LOCO balanced acc: {loco}")
    selected = cand if passes and loco[name(cand)] >= loco[name(c3)] else c3
    log(f"-> round-3b selection: {name(selected)}{'' if confirmed else '  (provisional)'}")
    report = {"control_groups": list(c3), "control_confirmed": confirmed, "candidate_groups": list(cand),
              "diagnostics": diag, "repeated_cv": scores, "passes_cv": passes, "loco": loco,
              "selected": name(selected), "selected_groups": list(selected)}
    atomic_write_text(RESULTS_JSON, json.dumps(report, indent=2, default=str))
    log(f"saved {RESULTS_JSON}")


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    return {"ref_only_correct": n01, "new_only_correct": n10,
            "p_value": round(float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue), 4) if n01 + n10 else 1.0}


def stage_final(args):
    rep = json.loads(RESULTS_JSON.read_text(encoding="utf-8")) if RESULTS_JSON.exists() else {}
    if "selected" not in rep or not rep["control_confirmed"]:
        raise SystemExit("run `select` with round 3's confirmed C3 first")
    if not R3_RESULTS_JSON.exists() or "held_out" not in json.loads(R3_RESULTS_JSON.read_text(encoding="utf-8")):
        raise SystemExit("round 3's held-out report comes first")
    c3, cand, sel = tuple(rep["control_groups"]), tuple(rep["candidate_groups"]), tuple(rep["selected_groups"])
    c3_now, _ = control_groups(None)
    if c3 != c3_now:
        raise SystemExit(f"select used C3 = {c3} but {R3_RESULTS_JSON} now says {c3_now}; rerun select")
    needs_refit = sel != c3  # pre-registered: train+valid refit only when round 3b changes the model
    if "held_out" in rep and (not needs_refit or "train_valid_refit" in rep["summary"]):
        raise SystemExit("the round-3b held-out report is complete (pre-registered: once)")
    if "held_out" not in rep and FINAL_MARKER.exists():
        raise SystemExit(f"{FINAL_MARKER} exists but no held-out results were saved: a previous `final` stopped "
                         f"while scoring; the held-out splits are not scored again automatically (inspect by hand)")
    refuse_if_other_jobs("final")
    name = lambda g: "S*" + "".join(f"+{x}" for x in g)
    song = song_arrays()
    splits = {k: T.load_split(k) for k in ("train", "valid", "test")}  # held-out labels: from here on only
    le = LabelEncoder().fit(splits["train"]["genre"])
    y = {k: le.transform(v["genre"]) for k, v in splits.items()}

    if "held_out" not in rep:
        with open(FINAL_MARKER, "x", encoding="utf-8") as fh:  # exclusive: a second scoring run cannot start
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S %z"))
        log(f"round 3b final report (held-out, once): selected {name(sel)}")
        run = X3.Runner3("train", train_feats(splits, song, c3), y["train"], ("valid", "test"))
        res, preds = {}, {}
        for g in (c3, cand):
            p = E.fit_stack(run, g, X3.EXTRA)
            preds[g] = p["test"].argmax(1)
            res[name(g)] = {"valid_acc": round(accuracy_score(y["valid"], p["valid"].argmax(1)), 4),
                            "test_acc": round(accuracy_score(y["test"], preds[g]), 4),
                            "test_macro_f1": round(f1_score(y["test"], preds[g], average="macro"), 4),
                            "test_ci95": E.ci95(preds[g] == y["test"]), "selected": g == sel}
            log(f"  {name(g):<24s} valid {res[name(g)]['valid_acc']:.4f}  test {res[name(g)]['test_acc']:.4f}"
                f"{'   <- selected' if g == sel else ''}")
        v1 = pd.read_csv(OUT / "test_predictions_train.csv")
        correct = preds[sel] == y["test"]
        rep["held_out"] = res
        rep["summary"] = {"selected": name(sel),
                          "mcnemar_vs_v1": mcnemar((v1["genre"] == v1["predicted"]).to_numpy(), correct),
                          "mcnemar_cand_vs_C3": mcnemar(preds[c3] == y["test"], preds[cand] == y["test"])}
        atomic_write_text(RESULTS_JSON, json.dumps(rep, indent=2, default=str))  # saved before the refit
        log(f"  {rep['summary']}  (saved {RESULTS_JSON})")
        run.free_gpu()
    else:
        log("held-out scores already saved; finishing only the train+valid refit")
    if needs_refit:
        log("train+valid refit of the selected model -> test")
        pool = pd.concat([splits["train"], splits["valid"]], ignore_index=True)
        feats_tv = E.prepare(pool, {"test": splits["test"]}, "tv")
        tv = lambda a: {"pool": np.vstack([a["train"], a["valid"]]), "test": a["test"]}
        X3.add_round3_features(feats_tv, {"llm": tv(song["llm"]), "qemb": tv(song["qemb"])})
        add_llm9b_features(feats_tv, tv(song[GROUP]))
        p = E.fit_stack(X3.Runner3("tv", feats_tv, le.transform(pool["genre"]), ("test",)), sel, X3.EXTRA)
        rep["summary"]["train_valid_refit"] = {"test_acc": round(accuracy_score(y["test"], p["test"].argmax(1)), 4),
                                               "test_ci95": E.ci95(p["test"].argmax(1) == y["test"])}
        atomic_write_text(RESULTS_JSON, json.dumps(rep, indent=2, default=str))
        log(f"  {rep['summary']['train_valid_refit']}  (saved {RESULTS_JSON})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dryrun", "smoke", "features", "select", "final"])
    ap.add_argument("--control-groups", default=None,
                    help="C3's round-3 groups, comma-separated (empty string = S*); must match explore3_results.json")
    ap.add_argument("--max-batch-tokens", type=int, default=None,
                    help=f"smoke: starting token budget (default {MAX_BATCH_TOKENS}); features: lower budget for a "
                         f"resume after a single-prompt OOM (fallback 3), capped at the smoke test's value")
    ap.add_argument("--double-quant", action="store_true", help="smoke: pre-registered memory fallback")
    ap.add_argument("--wait-hours", type=float, default=0.0, help="wait this long for enough free GPU memory")
    ap.add_argument("--dry-layers", type=int, default=4, help="dryrun: decoder layers loaded on the CPU")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if DEV == "cuda":  # pre-registered: as in round 3's main (affects the fp32 matmuls of the pure-torch delta rule)
        torch.backends.cuda.matmul.allow_tf32 = True
    {"dryrun": stage_dryrun, "smoke": stage_smoke, "features": stage_features, "select": stage_select,
     "final": stage_final}[args.stage](args)


if __name__ == "__main__":
    main()
