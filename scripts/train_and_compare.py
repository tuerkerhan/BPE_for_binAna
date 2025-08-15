#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, math, time, argparse, contextlib, random, re, datetime, csv
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, average_precision_score
from tqdm import tqdm

# ----------------------------
# Tee logger to file
# ----------------------------
class _Tee:
    def __init__(self, stream, logfile_path):
        self._stream = stream
        os.makedirs(os.path.dirname(logfile_path), exist_ok=True)
        self._log = open(logfile_path, "a", encoding="utf-8")
    def write(self, s):
        self._stream.write(s)
        self._log.write(s)
        self._log.flush()
    def flush(self):
        self._stream.flush()
        self._log.flush()

def _start_tee_logging(out_dir: str, run_name: Optional[str]):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = run_name or f"run_{ts}"
    log_dir = os.path.join(out_dir, "logs")
    log_path = os.path.join(log_dir, f"{name}.log")
    sys.stdout = _Tee(sys.__stdout__, log_path)
    sys.stderr = _Tee(sys.__stderr__, log_path)
    print(f"[log] writing console to: {log_path}")
    return log_path

# ----------------------------
# Utils
# ----------------------------
def set_seed(s=1337):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def device_from_arg(arg: str):
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)

def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_jsonl_offsets(path):
    offs = []
    with open(path, "rb") as f:
        pos = 0
        for line in f:
            offs.append(pos)
            pos += len(line)
    return offs

def read_jsonl_record(path, offset):
    with open(path, "rb") as f:
        f.seek(offset)
        line = f.readline().decode("utf-8").strip()
        return json.loads(line)

# ----------------------------
# Dataset
# ----------------------------
class PairJsonlDataset(Dataset):
    def __init__(self, jsonl_path: str, pad_id: int, max_tokens_per_func: int = 512, limit: int = 0):
        self.path = jsonl_path
        offs = read_jsonl_offsets(jsonl_path)
        if limit and len(offs) > limit:
            offs = offs[:limit]
        self.offsets = offs
        self.pad_id = pad_id
        self.max_tokens = max_tokens_per_func

    def __len__(self): return len(self.offsets)

    def _pad_trunc(self, ids: List[int]) -> torch.Tensor:
        x = ids[: self.max_tokens]
        if len(x) < self.max_tokens:
            x = x + [self.pad_id] * (self.max_tokens - len(x))
        return torch.tensor(x, dtype=torch.long)

    def __getitem__(self, idx):
        rec = read_jsonl_record(self.path, self.offsets[idx])
        sim = rec.get("similarity", -1)
        if isinstance(sim, str):
            sim = int(sim)
        y = 1 if sim > 0 else 0

        f1 = rec.get("func1_ids") or []
        f2 = rec.get("func2_ids") or []
        x1 = self._pad_trunc(f1)
        x2 = self._pad_trunc(f2)
        return x1, x2, torch.tensor(y, dtype=torch.long)

# ----------------------------
# Models
# ----------------------------
class FuncEncoderMean(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, pad_id: int, proj_dim: Optional[int] = None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.proj = nn.Linear(emb_dim, proj_dim) if proj_dim is not None else None
        self.pad_id = pad_id

    def forward(self, x):  # x: [B, T]
        e = self.emb(x)     # [B, T, E]
        mask = (x != self.pad_id).unsqueeze(-1)
        e = e * mask
        m = e.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return self.proj(m) if self.proj is not None else m

class FuncEncoderTransformer(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, pad_id: int,
                 n_layers: int = 2, n_heads: int = 4, ff_dim: int = 256, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        enc_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=n_heads,
                                               dim_feedforward=ff_dim, dropout=dropout,
                                               batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.pad_id = pad_id
        self.pool = "mean"

    def forward(self, x):  # [B, T]
        e = self.emb(x)
        src_key_padding_mask = (x == self.pad_id)
        h = self.enc(e, src_key_padding_mask=src_key_padding_mask)
        if self.pool == "mean":
            mask = (~src_key_padding_mask).unsqueeze(-1).float()
            h = (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)
        else:
            h = h[:, 0]
        return h

class PairClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, emb_dim: int, hidden: int = 256):
        super().__init__()
        self.encoder = encoder
        in_dim = emb_dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1)
        )

    def forward(self, x1, x2):
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        feats = torch.cat([z1, z2, torch.abs(z1 - z2), z1 * z2], dim=1)
        return self.mlp(feats).squeeze(1)  # [B]

# ----------------------------
# Metrics helpers (AUC fix)
# ----------------------------
def logits_to_posscore(logits: torch.Tensor) -> np.ndarray:
    if logits.dim() == 2 and logits.size(-1) == 1:
        logits = logits.view(-1)
    probs = torch.sigmoid(logits.float())
    return probs.detach().cpu().numpy()

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    y_pred = (y_score >= 0.5).astype(int)
    out = {"acc": float(accuracy_score(y_true, y_pred))}
    try:   out["auc"] = float(roc_auc_score(y_true, y_score))
    except Exception: out["auc"] = float("nan")
    try:   out["ap"]  = float(average_precision_score(y_true, y_score))
    except Exception: out["ap"] = float("nan")
    try:   out["f1"]  = float(f1_score(y_true, y_pred))
    except Exception: out["f1"] = float("nan")
    if not math.isnan(out["auc"]) and out["auc"] < 0.5:
        out["auc_inverted"] = 1.0 - out["auc"]
    return out

# ----------------------------
# Train/Eval
# ----------------------------
@dataclass
class TrainCfg:
    epochs: int = 6
    batch_size: int = 64
    eval_batch: int = 128
    emb_dim: int = 128
    hidden: int = 256
    tf_layers: int = 2
    tf_heads: int = 4
    tf_ff: int = 256
    lr: float = 1e-3
    amp: bool = True
    save_every: int = 1
    save_final: bool = True
    export_ts: bool = True
    max_tokens: int = 512
    num_workers: int = 0
    limit_train: int = 0
    limit_val: int = 0
    limit_test: int = 0

def run_epoch(model, loader, optimizer, device, scaler, use_amp, tag="[train]"):
    model.train()
    losses = []
    bce = nn.BCEWithLogitsLoss()
    amp_ctx = (torch.amp.autocast('cuda') if use_amp else contextlib.nullcontext())
    for x1, x2, y in tqdm(loader, total=len(loader), desc=f"{tag} steps", leave=False):
        x1 = x1.to(device); x2 = x2.to(device); y = y.float().to(device)
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            logits = model(x1, x2)
            loss = bce(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward(); optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0

@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()
    amp_ctx = (torch.amp.autocast('cuda') if use_amp else contextlib.nullcontext())
    all_labels, all_scores = [], []
    for x1, x2, y in tqdm(loader, total=len(loader), desc="[eval]", leave=False):
        x1 = x1.to(device); x2 = x2.to(device)
        with amp_ctx:
            logits = model(x1, x2)
        scores = logits_to_posscore(logits)
        all_scores.append(scores)
        all_labels.append(y.numpy().astype(int))
    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)
    return compute_metrics(y_true, y_score)

# ----------------------------
# Variant discovery & IO
# ----------------------------
def discover_variants(base_dir: str, pattern: str) -> List[str]:
    out = []
    r = re.compile(rf"^{re.escape(pattern)}.*_m(\d+)$")
    for name in os.listdir(base_dir):
        p = os.path.join(base_dir, name)
        if not os.path.isdir(p) or not name.startswith(pattern):
            continue
        m = r.match(name)
        key = int(m.group(1)) if m else 10**9
        out.append((key, p))
    out.sort(key=lambda x: x[0])
    return [p for _, p in out]

def resolve_variants(variants_str: str, base_dir: str = "") -> List[str]:
    paths = []
    for raw in [v.strip().strip('"').strip("'") for v in variants_str.split(",") if v.strip()]:
        if os.path.isdir(raw):
            paths.append(os.path.normpath(raw))
        elif base_dir:
            cand = os.path.join(base_dir, raw)
            if os.path.isdir(cand):
                paths.append(os.path.normpath(cand))
            else:
                print(f"[warn] not a dir: {raw} (also not under base-dir)")
        else:
            print(f"[warn] not a dir (and no base-dir to resolve): {raw}")
    return paths

def build_model(model_name: str, tok: dict, cfg: TrainCfg):
    vocab_size = int(tok["vocab_size"])
    pad_id = int(tok["vocab"].get("<PAD>", 0))
    if model_name == "mlp":
        enc = FuncEncoderMean(vocab_size, cfg.emb_dim, pad_id, proj_dim=None)
        mdl = PairClassifier(enc, emb_dim=cfg.emb_dim, hidden=cfg.hidden)
    elif model_name == "transformer":
        enc = FuncEncoderTransformer(vocab_size, cfg.emb_dim, pad_id,
                                     n_layers=cfg.tf_layers, n_heads=cfg.tf_heads, ff_dim=cfg.tf_ff)
        mdl = PairClassifier(enc, emb_dim=cfg.emb_dim, hidden=cfg.hidden)
    else:
        raise ValueError(f"unknown model {model_name}")
    return mdl, pad_id, vocab_size

def load_splits(variant_dir: str, pad_id: int, cfg: TrainCfg):
    tr = os.path.join(variant_dir, "train_encoded.jsonl")
    va = os.path.join(variant_dir, "val_encoded.jsonl")
    te = os.path.join(variant_dir, "test_encoded.jsonl")
    ds_tr = PairJsonlDataset(tr, pad_id, cfg.max_tokens, limit=cfg.limit_train)
    ds_va = PairJsonlDataset(va, pad_id, cfg.max_tokens, limit=cfg.limit_val)
    ds_te = PairJsonlDataset(te, pad_id, cfg.max_tokens, limit=cfg.limit_test)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=cfg.eval_batch, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=cfg.eval_batch, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    return dl_tr, dl_va, dl_te

def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_ckpt(path, model, optimizer, epoch):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt": optimizer.state_dict()}, path)

def export_torchscript(path, model, pad_id, max_tokens, device):
    model.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        scripted = torch.jit.script(model)
        torch.jit.save(scripted, path)
        print(f"[ts] scripted saved -> {path}")
        return
    except Exception as e:
        print(f"[ts] script failed, fallback to trace: {e}")
    ex = torch.full((1, max_tokens), pad_id, dtype=torch.long, device=device)
    traced = torch.jit.trace(model, (ex, ex), strict=False)
    torch.jit.save(traced, path)
    print(f"[ts] traced saved -> {path}")

def run_variant(variant_dir: str, models: List[str], out_dir: str, cfg: TrainCfg, device,
                global_results: List[Dict]):
    tok_path = os.path.join(variant_dir, "tokenizer.json")
    if not os.path.isfile(tok_path):
        print(f"[skip] tokenizer.json missing in {variant_dir}")
        return
    tok = read_json(tok_path)
    variant_name = os.path.basename(variant_dir)

    merges_len = len(tok.get("merges", [])) if tok.get("unit") == "lexeme_bpe" else 0
    unit = tok.get("unit"); labeling = tok.get("labeling")
    vocab_size = int(tok.get("vocab_size", 0))

    for model_name in models:
        print(f"\n=== Variant: {variant_name} | model: {model_name} ===")
        model, pad_id, _ = build_model(model_name, tok, cfg)
        model.to(device)
        dl_tr, dl_va, dl_te = load_splits(variant_dir, pad_id, cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

        use_amp = (cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None

        history = []
        best_val_auc = -1.0
        best_epoch = 0

        for ep in range(1, cfg.epochs + 1):
            loss = run_epoch(model, dl_tr, optimizer, device, scaler, use_amp, tag=f"[{model_name}] epoch {ep}/{cfg.epochs}")
            val_metrics = evaluate(model, dl_va, device, use_amp)
            print(f"[{model_name}] epoch {ep}/{cfg.epochs}: loss={loss:.4f}")
            print(f"[{variant_name}][{model_name}] val: {val_metrics}")

            history.append({"epoch": ep, "loss": loss, **val_metrics})
            if not math.isnan(val_metrics.get("auc", float("nan"))) and val_metrics["auc"] > best_val_auc:
                best_val_auc = val_metrics["auc"]; best_epoch = ep

            if cfg.save_every and (ep % cfg.save_every == 0):
                ck = os.path.join(out_dir, variant_name, model_name, f"epoch_{ep}.pt")
                save_ckpt(ck, model, optimizer, ep)

        test_metrics = evaluate(model, dl_te, device, use_amp)
        print(f"[{variant_name}][{model_name}] test: {test_metrics}")

        # save metrics & info
        mdl_dir = os.path.join(out_dir, variant_name, model_name)
        os.makedirs(mdl_dir, exist_ok=True)
        save_json(os.path.join(mdl_dir, "metrics_val.json"), history[-1] if history else {})
        save_json(os.path.join(mdl_dir, "metrics_test.json"), test_metrics)
        save_json(os.path.join(mdl_dir, "train_history.json"), history)

        model_card = {
            "variant": variant_name,
            "model": model_name,
            "tokenizer": {"unit": unit, "labeling": labeling, "merges": merges_len, "vocab_size": vocab_size},
            "train_cfg": {
                "epochs": cfg.epochs, "batch_size": cfg.batch_size, "eval_batch": cfg.eval_batch,
                "emb_dim": cfg.emb_dim, "hidden": cfg.hidden, "tf_layers": cfg.tf_layers,
                "tf_heads": cfg.tf_heads, "tf_ff": cfg.tf_ff, "lr": cfg.lr,
                "max_tokens_per_func": cfg.max_tokens, "amp": cfg.amp,
                "limit_train": cfg.limit_train, "limit_val": cfg.limit_val, "limit_test": cfg.limit_test
            },
            "device": str(device),
            "best_val": {"epoch": best_epoch, "auc": best_val_auc},
            "final_val": history[-1] if history else {},
            "test": test_metrics,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds")
        }
        save_json(os.path.join(mdl_dir, "model_card.json"), model_card)
        save_json(os.path.join(mdl_dir, "model_config.json"), {
            "pad_id": int(tok["vocab"].get("<PAD>", 0)),
            "vocab_size": vocab_size
        })

        if cfg.save_final:
            ck = os.path.join(mdl_dir, "final.pt")
            save_ckpt(ck, model, optimizer, cfg.epochs)
        if cfg.export_ts:
            ts = os.path.join(mdl_dir, "model.torchscript.pt")
            export_torchscript(ts, model, int(tok["vocab"].get("<PAD>", 0)), cfg.max_tokens, device)

        global_results.append({
            "variant": variant_name, "model": model_name, "merges": merges_len,
            "vocab_size": vocab_size, "epochs": cfg.epochs,
            "test_acc": test_metrics.get("acc"), "test_auc": test_metrics.get("auc"),
            "test_ap": test_metrics.get("ap"), "test_f1": test_metrics.get("f1"),
            "best_val_auc": best_val_auc
        })

# ----------------------------
# Global comparison report
# ----------------------------
def write_global_report(out_dir: str, results: List[Dict]):
    if not results:
        return
    # JSON
    save_json(os.path.join(out_dir, "report_summary.json"), results)
    # CSV
    csv_path = os.path.join(out_dir, "report_summary.csv")
    cols = ["variant","model","merges","vocab_size","epochs","test_acc","test_auc","test_ap","test_f1","best_val_auc"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results: w.writerow({k: r.get(k) for k in cols})
    # Markdown
    md_path = os.path.join(out_dir, "report_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"]*len(cols)) + "|\n")
        for r in results:
            f.write("| " + " | ".join(str(r.get(k)) for k in cols) + " |\n")
    print(f"[report] written: {csv_path}, {md_path}")

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser("Train & Compare (MLP/Transformer) on encoded pair datasets")
    ap.add_argument("--variants-auto", action="store_true",
                    help="Auto-discover variants under base-dir (subdirs starting with pattern).")
    ap.add_argument("--base-dir", default="", help="Base dir that contains variant folders (optional if --variants are absolute paths).")
    ap.add_argument("--pattern", default="lexbpe_", help="Prefix for auto discovery")
    ap.add_argument("--variants", default="", help="Comma-separated variant dirs (absolute or relative to base-dir).")
    ap.add_argument("--models", default="mlp,transformer")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--emb-dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-heads", type=int, default=4)
    ap.add_argument("--tf-ff", type=int, default=256)
    ap.add_argument("--max-tokens-per-func", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--save-final", action="store_true")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--export-torchscript", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0, help="Limit training set size (0=no limit)")
    ap.add_argument("--limit-val", type=int, default=0, help="Limit val set size (0=no limit)")
    ap.add_argument("--limit-test", type=int, default=0, help="Limit test set size (0=no limit)")
    ap.add_argument("--run-name", default="", help="Name prefix for log file (optional)")
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    _start_tee_logging(args.out_dir, args.run_name or None)

    set_seed(1337)
    device = device_from_arg(args.device)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cfg = TrainCfg(
        epochs=args.epochs, batch_size=args.batch_size, eval_batch=args.eval_batch_size,
        emb_dim=args.emb_dim, hidden=args.hidden, tf_layers=args.tf_layers,
        tf_heads=args.tf_heads, tf_ff=args.tf_ff, lr=args.lr, amp=args.amp,
        save_every=args.save_every, save_final=args.save_final,
        export_ts=args.export_torchscript, max_tokens=args.max_tokens_per_func,
        num_workers=args.num_workers, limit_train=args.limit_train,
        limit_val=args.limit_val, limit_test=args.limit_test
    )

    variant_dirs: List[str] = []
    if args.variants.strip():
        variant_dirs = resolve_variants(args.variants, args.base_dir)
        if not variant_dirs:
            print("No valid variants resolved from --variants."); return
    elif args.variants_auto:
        if not args.base_dir:
            print("--variants-auto requires --base-dir."); return
        variant_dirs = discover_variants(args.base_dir, args.pattern)
        if not variant_dirs:
            print("No variants found under base-dir."); return
    else:
        print("Provide either --variants (paths) or --variants-auto with --base-dir."); return

    global_results: List[Dict] = []
    for vdir in variant_dirs:
        run_variant(vdir, models, args.out_dir, cfg, device, global_results)

    write_global_report(args.out_dir, global_results)
    print("[done] all variants processed.")

if __name__ == "__main__":
    main()
