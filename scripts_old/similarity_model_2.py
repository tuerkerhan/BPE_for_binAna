#!/usr/bin/env python3
# similarity_model_2.py — fair compare edition
# Changes vs original:
#  - FIX: Embedding vocab size now derives from max token id in data (not #functions)
#  - Sampling: weighted by C(n,2) per-cluster (+shuffle) to avoid bias
#  - Features: concat [e1, e2, |e1-e2|, e1*e2] for a stronger signal
#  - Extra logging for reproducibility

import json
import argparse
import random
import sys
import logging
from collections import defaultdict
from typing import List, Tuple, Dict
from math import floor

from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

# -----------------------------------------------------------------------------
# Logging setup
# -----------------------------------------------------------------------------
log = logging.getLogger("sim")
log.setLevel(logging.INFO)
_formatter = logging.Formatter("[%(asctime)s] %(message)s", "%Y-%m-%d %H:%M:%S")

# -----------------------------------------------------------------------------
# CLI parser
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Binary similarity training with global pair budget (fair compare edition)")
    p.add_argument("--input", default="pairwise.jsonl", help="Path to JSON or JSONL dataset")
    p.add_argument("--total-pairs", type=int, default=0, help="Global pair budget (0 = use all)")
    p.add_argument("--train-ratio", type=float, default=0.8, help="Fraction for training split")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Fraction for validation split")
    p.add_argument("--test-ratio", type=float, default=0.1, help="Fraction for test split")
    p.add_argument("--max-pos-per-cluster", type=int, default=0, help="If total-pairs=0, per-cluster cap (0 = unlimited)")
    p.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=64, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    p.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay for AdamW optimizer")
    p.add_argument("--lr-scheduler", choices=["none", "step", "cosine"], default="none", help="Type of LR scheduler")
    p.add_argument("--step-size", type=int, default=5, help="StepLR step size")
    p.add_argument("--gamma", type=float, default=0.1, help="StepLR decay factor")
    p.add_argument("--sampling", choices=["equal", "weighted"], default="weighted", help="Positive budget allocation across clusters")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p

# -----------------------------------------------------------------------------
# Data sampling utilities
# -----------------------------------------------------------------------------

def _nC2(n: int) -> int:
    return n * (n - 1) // 2


def sample_pos_in_cluster(cluster: List[Tuple[int, ...]], cap: int):
    """Enumerate all intra-cluster pairs, sample up to cap if cap>0."""
    if len(cluster) < 2:
        return []
    pairs = [(cluster[i], cluster[j]) for i in range(len(cluster)) for j in range(i + 1, len(cluster))]
    if cap > 0 and cap < len(pairs):
        return random.sample(pairs, cap)
    return pairs


def build_dataset_dynamic_equal(clusters: List[List[Tuple[int, ...]]], pos_budget: int, func_props: Dict[Tuple[int, ...], Dict]) -> List[dict]:
    """Original equal distribution across clusters (baseline)."""
    if pos_budget <= 0:
        return []
    avail = [cl for cl in clusters if len(cl) >= 2]
    if not avail:
        return []

    random.shuffle(avail)  # break any ordering bias

    base, extra = divmod(pos_budget, len(avail))
    positives = []
    for idx, cl in enumerate(avail):
        cap = base + (1 if idx < extra else 0)
        positives.extend(sample_pos_in_cluster(cl, cap))
    random.shuffle(positives)

    # negatives from different clusters
    f2c = {fn: ci for ci, cl in enumerate(clusters) for fn in cl}
    nodes = list(f2c.keys())
    negatives = set()
    while len(negatives) < len(positives):
        a, b = random.sample(nodes, 2)
        if f2c[a] != f2c[b]:
            negatives.add(tuple(sorted((a, b))))
    negatives = list(negatives)

    recs = []
    for (a, b) in positives:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 1.0})
    for (a, b) in negatives[: len(positives)]:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 0.0})
    random.shuffle(recs)
    return recs


def build_dataset_dynamic_weighted(clusters: List[List[Tuple[int, ...]]], pos_budget: int, func_props: Dict[Tuple[int, ...], Dict]) -> List[dict]:
    """Distribute pos_budget proportionally to each cluster's potential positives (nC2)."""
    if pos_budget <= 0:
        return []
    avail = [cl for cl in clusters if len(cl) >= 2]
    if not avail:
        return []

    random.shuffle(avail)  # break ordering bias

    weights = [_nC2(len(cl)) for cl in avail]
    total_w = sum(weights)
    if total_w == 0:
        return []

    # First pass: integer allocation by floor, collect fractional parts
    alloc = []
    fracs = []
    for i, w in enumerate(weights):
        exact = pos_budget * (w / total_w)
        ai = int(exact)
        alloc.append(ai)
        fracs.append((exact - ai, i))

    # Distribute remainder to highest fractional clusters
    remaining = pos_budget - sum(alloc)
    if remaining > 0:
        fracs.sort(reverse=True)
        for k in range(min(remaining, len(fracs))):
            alloc[fracs[k][1]] += 1

    positives = []
    remaining_capacity = []  # track how many more we *could* take per cluster

    for i, cl in enumerate(avail):
        cap = alloc[i]
        # nothing allocated -> skip
        if cap <= 0:
            remaining_capacity.append(0)
            continue
        # sample up to cap
        pos_pairs = sample_pos_in_cluster(cl, cap)
        positives.extend(pos_pairs)
        # compute remaining capacity after sampling
        total_pairs = _nC2(len(cl))
        remaining_capacity.append(max(0, total_pairs - len(pos_pairs)))

    # If underfilled due to small clusters or rounding, top up from clusters with capacity
    need = pos_budget - len(positives)
    if need > 0:
        # Simple round-robin over clusters with remaining capacity
        idxs = [i for i, cap in enumerate(remaining_capacity) if cap > 0]
        round_robin = 0
        while need > 0 and idxs:
            i = idxs[round_robin % len(idxs)]
            cl = avail[i]
            # sample one more unique positive from this cluster by drawing cap=1 repeatedly
            extra = sample_pos_in_cluster(cl, 1)
            if extra:
                positives.extend(extra)
                remaining_capacity[i] -= 1
                need -= 1
                if remaining_capacity[i] == 0:
                    idxs.remove(i)
            else:
                idxs.remove(i)
            round_robin += 1

    random.shuffle(positives)

    # negatives from different clusters
    f2c = {fn: ci for ci, cl in enumerate(clusters) for fn in cl}
    nodes = list(f2c.keys())
    negatives = set()
    while len(negatives) < len(positives):
        a, b = random.sample(nodes, 2)
        if f2c[a] != f2c[b]:
            negatives.add(tuple(sorted((a, b))))
    negatives = list(negatives)

    recs = []
    for (a, b) in positives:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 1.0})
    for (a, b) in negatives[: len(positives)]:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 0.0})
    random.shuffle(recs)
    return recs


def build_dataset_manual(clusters: List[List[Tuple[int, ...]]], cap: int, func_props: Dict[Tuple[int, ...], Dict]) -> List[dict]:
    """Sample up to cap positives per cluster; then equal negatives."""
    positives = []
    for cl in tqdm(clusters, desc="Sampling positives (manual)", unit="cluster"):
        positives.extend(sample_pos_in_cluster(cl, cap))

    f2c = {fn: ci for ci, cl in enumerate(clusters) for fn in cl}
    nodes = list(f2c.keys())
    negatives = set()
    while len(negatives) < len(positives):
        a, b = random.sample(nodes, 2)
        if f2c[a] != f2c[b]:
            negatives.add(tuple(sorted((a, b))))
    negatives = list(negatives)

    recs = []
    for (a, b) in positives:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 1.0})
    for (a, b) in negatives[: len(positives)]:
        pa, pb = func_props[a], func_props[b]
        recs.append({"func1_ids": list(a), "func1_len": pa["len"], "func2_ids": list(b), "func2_len": pb["len"], "similarity": 0.0})
    random.shuffle(recs)
    return recs

# -----------------------------------------------------------------------------
# Dataset & collate
# -----------------------------------------------------------------------------

class PairSet(Dataset):
    def __init__(self, recs: List[dict]):
        self.recs = recs
    def __len__(self):
        return len(self.recs)
    def __getitem__(self, idx):
        r = self.recs[idx]
        return (
            torch.tensor(r["func1_ids"], dtype=torch.long),
            torch.tensor(r["func1_len"], dtype=torch.long),
            torch.tensor(r["func2_ids"], dtype=torch.long),
            torch.tensor(r["func2_len"], dtype=torch.long),
            torch.tensor(r["similarity"], dtype=torch.float),
        )


def pad_collate(batch):
    f1, l1, f2, l2, y = zip(*batch)
    return (
        nn.utils.rnn.pad_sequence(f1, batch_first=True),
        torch.stack(l1),
        nn.utils.rnn.pad_sequence(f2, batch_first=True),
        torch.stack(l2),
        torch.stack(y),
    )

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = build_parser().parse_args()

    # Seeds
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Setup logging
    fh = logging.FileHandler("train.log", encoding="utf-8")
    fh.setFormatter(_formatter)
    log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(_formatter)
    log.addHandler(sh)

    # -------------------------------------------------------------------------
    # Load dataset (JSON or JSONL)
    # -------------------------------------------------------------------------
    log.info("Loading dataset '%s' ...", args.input)
    try:
        with open(args.input, "r", encoding="utf-8") as f:
            try:
                container = json.load(f)
                data = (container.get("pairs") or container.get("data") if isinstance(container, dict) else container)
                if not isinstance(data, list):
                    raise ValueError
            except Exception:
                f.seek(0)
                data = []
                for line in f:
                    s = line.strip()
                    if not s or s.startswith(("#", "//")):
                        continue
                    data.append(json.loads(s))
    except FileNotFoundError:
        log.error("Input file not found: %s", args.input)
        sys.exit(1)
    log.info(f"Loaded {len(data):,} pairs")

    # -------------------------------------------------------------------------
    # Build clusters and compute vocab size (max token id + 1)
    # -------------------------------------------------------------------------
    func_props: Dict[Tuple[int, ...], Dict] = {}
    graph: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = defaultdict(list)
    max_token_id = 0

    for rec in data:
        a_list = rec["func1_ids"]
        b_list = rec["func2_ids"]
        # track max token id
        if a_list:
            max_token_id = max(max_token_id, max(a_list))
        if b_list:
            max_token_id = max(max_token_id, max(b_list))

        a, b = tuple(a_list), tuple(b_list)
        func_props.setdefault(a, {"len": rec["func1_len"]})
        func_props.setdefault(b, {"len": rec["func2_len"]})
        if rec.get("similarity", 0.0) == 1.0:
            graph[a].append(b)
            graph[b].append(a)

    visited = set()
    clusters: List[List[Tuple[int, ...]]] = []

    def dfs(node, bucket):
        visited.add(node)
        bucket.append(node)
        for nb in graph.get(node, []):
            if nb not in visited:
                dfs(nb, bucket)

    for fn in func_props.keys():
        if fn not in visited:
            bucket: List[Tuple[int, ...]] = []
            dfs(fn, bucket)
            clusters.append(bucket)

    log.info(f"Detected {len(clusters):,} clusters")

    # Compute vocab size
    vocab_size = max(0, max_token_id) + 1  # ensure index 0 exists for PAD
    log.info(f"Vocab size (from token IDs): {vocab_size}")

    # -------------------------------------------------------------------------
    # Split clusters
    # -------------------------------------------------------------------------
    tv = 1.0 - args.test_ratio
    train_val, test_clusters = train_test_split(clusters, test_size=args.test_ratio, random_state=args.seed)
    if args.val_ratio == 0:
        train_clusters, val_clusters = train_val, []
    else:
        train_clusters, val_clusters = train_test_split(train_val, test_size=args.val_ratio / tv, random_state=args.seed)
    log.info("Cluster counts -> train: %d, val: %d, test: %d", len(train_clusters), len(val_clusters), len(test_clusters))

    # -------------------------------------------------------------------------
    # Build datasets
    # -------------------------------------------------------------------------
    if args.total_pairs > 0:
        tr_cap = int(args.total_pairs * args.train_ratio)
        val_cap = int(args.total_pairs * args.val_ratio)
        ts_cap = args.total_pairs - tr_cap - val_cap
        log.info("Sampling dynamic datasets (%s) ...", args.sampling)
        builder = build_dataset_dynamic_weighted if args.sampling == "weighted" else build_dataset_dynamic_equal
        train_ds = builder(train_clusters, tr_cap // 2, func_props)
        val_ds = builder(val_clusters, val_cap // 2, func_props)
        test_ds = builder(test_clusters, ts_cap // 2, func_props)
    else:
        log.info("Sampling manual datasets ...")
        train_ds = build_dataset_manual(train_clusters, args.max_pos_per_cluster, func_props)
        val_ds = build_dataset_manual(val_clusters, args.max_pos_per_cluster, func_props)
        test_ds = build_dataset_manual(test_clusters, args.max_pos_per_cluster, func_props)

    # -------------------------------------------------------------------------
    # Trim to exact budgets
    # -------------------------------------------------------------------------
    def trim(ds: List[dict], cap: int) -> List[dict]:
        return random.sample(ds, cap) if cap and len(ds) > cap else ds

    if args.total_pairs > 0:
        train_ds = trim(train_ds, tr_cap)
        val_ds = trim(val_ds, val_cap)
        test_ds = trim(test_ds, ts_cap)

    log.info(f"Final pair counts -> train: {len(train_ds):,}, val: {len(val_ds):,}, test: {len(test_ds):,}")

    # -------------------------------------------------------------------------
    # DataLoaders
    # -------------------------------------------------------------------------
    train_loader = DataLoader(PairSet(train_ds), batch_size=args.batch_size, shuffle=True, collate_fn=pad_collate)
    val_loader = DataLoader(PairSet(val_ds), batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate) if val_ds else None
    test_loader = DataLoader(PairSet(test_ds), batch_size=args.batch_size, shuffle=False, collate_fn=pad_collate) if test_ds else None

    # -------------------------------------------------------------------------
    # Model & optimizer
    # -------------------------------------------------------------------------
    class SiameseMLP(nn.Module):
        def __init__(self, vocab_size: int, emb_dim: int = 64, hidden: int = 128):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
            self.mlp = nn.Sequential(
                nn.Linear(emb_dim * 4, hidden),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, 1),
            )

        def forward(self, f1, l1, f2, l2):
            # mean pooling by true lengths
            e1 = self.emb(f1).sum(1) / l1.unsqueeze(1).float()
            e2 = self.emb(f2).sum(1) / l2.unsqueeze(1).float()
            diff = torch.abs(e1 - e2)
            prod = e1 * e2
            feats = torch.cat([e1, e2, diff, prod], dim=1)
            return self.mlp(feats).squeeze(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SiameseMLP(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # LR scheduler
    if args.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = None

    criterion = nn.BCEWithLogitsLoss()

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for f1, l1, f2, l2, y in tqdm(train_loader, desc=f"Epoch {epoch} train", unit="batch"):
            f1, l1, f2, l2, y = [t.to(device) for t in (f1, l1, f2, l2, y)]
            optimizer.zero_grad()
            logits = model(f1, l1, f2, l2)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train = total_loss / max(1, len(train_loader))
        log.info(f"Epoch {epoch}/{args.epochs} train loss: {avg_train:.4f}")

        if scheduler:
            scheduler.step()

        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for f1, l1, f2, l2, y in tqdm(val_loader, desc=f"Epoch {epoch} val", unit="batch"):
                    f1, l1, f2, l2, y = [t.to(device) for t in (f1, l1, f2, l2, y)]
                    val_loss += criterion(model(f1, l1, f2, l2), y).item()
            avg_val = val_loss / max(1, len(val_loader))
            log.info(f"Epoch {epoch}/{args.epochs} val   loss: {avg_val:.4f}")

    # -------------------------------------------------------------------------
    # Testing & Metrics
    # -------------------------------------------------------------------------
    if test_loader:
        model.eval()
        test_loss = 0.0
        all_labels, all_preds, all_probs = [], [], []
        with torch.no_grad():
            for f1, l1, f2, l2, y in tqdm(test_loader, desc="Testing", unit="batch"):
                f1, l1, f2, l2, y = [t.to(device) for t in (f1, l1, f2, l2, y)]
                logits = model(f1, l1, f2, l2)
                test_loss += criterion(logits, y).item()
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                all_labels.extend(y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        test_loss /= max(1, len(test_loader))
        acc = accuracy_score(all_labels, all_preds)
        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec = recall_score(all_labels, all_preds, zero_division=0)
        f1m = f1_score(all_labels, all_preds, zero_division=0)
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except ValueError:
            auc = float("nan")

        log.info(
            f"Test loss: {test_loss:.4f} | "
            f"Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | "
            f"F1: {f1m:.4f} | ROC-AUC: {auc:.4f}"
        )


if __name__ == "__main__":
    main()
