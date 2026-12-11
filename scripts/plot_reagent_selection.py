#!/usr/bin/env python
"""Confusion matrices for reagent selection on the evaluation split.

The gap shown to both models is the child properties minus the parent
properties, the same target the planner is trained to recover. The rule-based
choice is the first gap-ranked reagent that matches the parent. The planner
choice is its top family, then the top reagent inside that family.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROP_COLS = ("density", "det_velocity", "det_pressure", "hf_solid")


def reagent_codes(ids: list[str]) -> dict[str, int]:
    return {rid: i for i, rid in enumerate(sorted(set(ids)))}


def rule_selected(smiles: str, parent: dict, target: dict, applicable: set[str]) -> str | None:
    from backend.app.services.reagents import rank_reagents_for_gap

    ranked = rank_reagents_for_gap(parent, target)
    if applicable:
        for rid in ranked:
            if rid in applicable:
                return rid
    return ranked[0] if ranked else None


def planner_selected(
    bundle,
    smiles: str,
    gap: list[float],
    groups: set[str],
    reactions: set[str],
    graphs: dict,
) -> str | None:
    import torch

    from ml.models.architectures import mol_to_graph

    if smiles not in graphs:
        graphs[smiles] = mol_to_graph(smiles)
    graph = graphs[smiles]
    if graph is None or bundle._model is None:
        return None
    x, edge = graph
    if x.numel() == 0:
        return None
    model = bundle._model
    gap_t = torch.tensor([gap], dtype=torch.float32)
    with torch.no_grad():
        z, _, atom_emb = model.encode(x.unsqueeze(0), gap_t, edge)
        if not getattr(model, "has_family_head", True):
            reag_logits = model.forward_reagent(z, gap=gap_t, atom_emb=atom_emb).squeeze(0).clone()
            for i, rid in enumerate(bundle.reagent_names):
                if reactions and rid not in reactions:
                    reag_logits[i] = -1e9
            if not bool((reag_logits > -1e8).any()):
                return None
            return bundle.reagent_names[int(reag_logits.argmax())]
        fam_logits = model.forward_family(z, gap_t).squeeze(0).clone()
        if groups:
            for i, name in enumerate(bundle.family_names):
                if name not in groups:
                    fam_logits[i] = -1e9
            if not bool((fam_logits > -1e8).any()):
                fam_logits = model.forward_family(z, gap_t).squeeze(0)
        if not bool((fam_logits > -1e8).any()):
            return None
        fam_i = int(fam_logits.argmax())
        allowed = set(bundle.family_to_reagent_ids.get(bundle.family_names[fam_i], []))
        reag_logits = model.forward_reagent(
            z, family_idx=torch.tensor([fam_i]), gap=gap_t, atom_emb=atom_emb
        ).squeeze(0).clone()
        for i, rid in enumerate(bundle.reagent_names):
            if rid not in allowed or (reactions and rid not in reactions):
                reag_logits[i] = -1e9
        if reactions and not bool((reag_logits > -1e8).any()):
            reag_logits = model.forward_reagent(
                z, family_idx=torch.tensor([fam_i]), gap=gap_t, atom_emb=atom_emb
            ).squeeze(0).clone()
            for i, rid in enumerate(bundle.reagent_names):
                if rid not in allowed:
                    reag_logits[i] = -1e9
        if not bool((reag_logits > -1e8).any()):
            return None
        return bundle.reagent_names[int(reag_logits.argmax())]


def plot_confusion(
    true_idx, pred_idx, n_classes: int, out_dir: Path, stem: str, title: str,
    labels: list[str] | None = None,
    family_of: dict[str, str] | None = None,
    family_order: list[str] | None = None,
) -> None:
    """Rows are the true reagent, columns the selected reagent.

    Reagents are grouped by family. Each row is drawn in its true family's
    color, and the shade is that row's percentage.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    counts = np.zeros((n_classes, n_classes), dtype=float)
    for truth, pred in zip(true_idx, pred_idx):
        counts[int(truth), int(pred)] += 1

    names = labels if labels is not None and len(labels) == n_classes else [str(i) for i in range(n_classes)]
    family_of = family_of or {}
    family_order = list(family_order or [])
    rank = {fam: i for i, fam in enumerate(family_order)}

    def _sort_key(i: int) -> tuple[int, str]:
        fam = family_of.get(names[i], "")
        return (rank.get(fam, len(rank)), names[i])

    perm = sorted(range(n_classes), key=_sort_key)
    counts = counts[np.ix_(perm, perm)]
    names = [names[i] for i in perm]
    row_sum = counts.sum(axis=1, keepdims=True)
    fraction = np.divide(counts, row_sum, out=np.zeros_like(counts), where=row_sum > 0)
    row_family = [family_of.get(name, "other") for name in names]

    present = []
    for fam in row_family:
        if fam not in present:
            present.append(fam)
    palette = plt.get_cmap("tab20")
    fam_color = {
        fam: np.array(palette(i % palette.N)[:3])
        for i, fam in enumerate(family_order + [f for f in present if f not in rank])
    }

    rgb = np.ones((n_classes, n_classes, 3))
    for i, fam in enumerate(row_family):
        shade = fraction[i, :, None]
        rgb[i] = (1.0 - shade) + shade * fam_color.get(fam, np.array([0.45, 0.45, 0.45]))

    side = max(8.0, n_classes * 0.22)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(side + 3.4, side))
    ax.imshow(rgb, origin="upper", aspect="equal", interpolation="nearest")
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(names, rotation=90, ha="center", fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    for tick, fam in zip(ax.get_xticklabels(), row_family):
        tick.set_color(fam_color.get(fam, (0.2, 0.2, 0.2)))
    for tick, fam in zip(ax.get_yticklabels(), row_family):
        tick.set_color(fam_color.get(fam, (0.2, 0.2, 0.2)))
    ax.tick_params(axis="both", length=2, pad=1)
    for i in range(1, n_classes):
        if row_family[i] != row_family[i - 1]:
            ax.axhline(i - 0.5, color="0.15", lw=0.7)
            ax.axvline(i - 0.5, color="0.15", lw=0.7)
    ax.set_xlabel("Selected reagent")
    ax.set_ylabel("True reagent")
    ax.set_title(title)
    ax.legend(
        [Patch(facecolor=fam_color[fam], edgecolor="none", label=fam) for fam in present],
        present,
        title="True family\n(darker = higher %)",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=8,
        title_fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.svg")
    plt.close(fig)
    with (out_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["true_reagent", "selected_reagent", "true_family", "count", "row_fraction"])
        for i, true_name in enumerate(names):
            for j, selected_name in enumerate(names):
                if counts[i, j] == 0:
                    continue
                w.writerow([true_name, selected_name, row_family[i], int(counts[i, j]), f"{fraction[i, j]:.6g}"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "modification_pairs.csv")
    ap.add_argument("--checkpoint-dir", type=Path, default=ROOT / "ml" / "checkpoints")
    ap.add_argument("--split", default="test")
    ap.add_argument("--split-mode", choices=("csv", "random_parent"), default="csv",
                    help="csv uses the scaffold column. random_parent is the reagent-stratified parent split.")
    ap.add_argument("--split-fractions", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs" / "figures")
    args = ap.parse_args(argv)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    import pandas as pd

    from backend.app.services.modification import LearnedPlannerBundle
    from backend.app.services.reaction_primitives import matching_group_ids, matching_reaction_ids
    from backend.app.services.reagents import REAGENTS
    from backend.app.services.reaction_primitives import list_planner_vocab
    from ml.planner_gap import planner_input_from_parent_target

    if not args.data.exists():
        print(f"missing {args.data}")
        return 1
    bundle = LearnedPlannerBundle(args.checkpoint_dir)
    if not bundle.available:
        print(bundle.unavailable_reason)
        return 1

    usecols = ["split", "parent_smiles", "reagent_id", "reaction_family"]
    usecols += [f"parent_{k}" for k in PROP_COLS] + [f"child_{k}" for k in PROP_COLS]
    df = pd.read_csv(args.data, usecols=usecols)
    if args.split_mode != "csv":
        from ml.training.pair_cache import assign_split

        fractions = tuple(float(part) for part in args.split_fractions.split(","))
        names = pd.Series(["train", "val", "test"])
        df = df.copy()
        df["split"] = names.iloc[assign_split(df, args.split_mode, fractions, args.seed)].to_numpy()
    df = df[df["split"] == args.split]
    if args.limit:
        df = df.head(args.limit)
    if df.empty:
        print(f"no rows in split {args.split}")
        return 1

    codes = reagent_codes(
        [r.reagent_id for r in REAGENTS] + list(bundle.reagent_names) + df["reagent_id"].astype(str).tolist()
    )
    code_path = args.out_dir / "reagent_index.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with code_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "reagent_id"])
        for rid, idx in sorted(codes.items(), key=lambda kv: kv[1]):
            w.writerow([idx, rid])

    match_cache: dict[str, tuple[set[str], set[str]]] = {}
    graphs: dict = {}

    def applicability(smiles: str) -> tuple[set[str], set[str]]:
        hit = match_cache.get(smiles)
        if hit is None:
            hit = (set(matching_group_ids(smiles)), set(matching_reaction_ids(smiles)))
            match_cache[smiles] = hit
        return hit

    rows = []
    n = len(df)
    for i, rec in enumerate(df.itertuples(index=False), start=1):
        smiles = str(rec.parent_smiles)
        parent = {k: float(getattr(rec, f"parent_{k}")) for k in PROP_COLS}
        target = {k: float(getattr(rec, f"child_{k}")) for k in PROP_COLS}
        groups, reactions = applicability(smiles)
        rule = rule_selected(smiles, parent, target, reactions)
        planner = planner_selected(
            bundle, smiles, planner_input_from_parent_target(parent, target), groups, reactions, graphs
        )
        truth = str(rec.reagent_id)
        if rule is None or planner is None or truth not in codes or rule not in codes or planner not in codes:
            continue
        rows.append((codes[rule], codes[planner], codes[truth], rule, planner, truth))
        if i % 1000 == 0 or i == n:
            print(f"  {i}/{n} kept={len(rows)}", flush=True)

    if not rows:
        print("no comparable rows")
        return 1

    rule_idx = [r[0] for r in rows]
    planner_idx = [r[1] for r in rows]
    true_idx = [r[2] for r in rows]
    n_classes = max(codes.values()) + 1
    names = [""] * n_classes
    for rid, idx in codes.items():
        names[idx] = rid
    family_order, vocab_rows = list_planner_vocab()
    family_of = {row["reagent_id"]: row["family_id"] for row in vocab_rows}
    plot_confusion(
        true_idx, planner_idx, n_classes, args.out_dir,
        "reagent_confusion_planner", "Planner reagent confusion (evaluation set)",
        labels=names, family_of=family_of, family_order=family_order,
    )
    plot_confusion(
        true_idx, rule_idx, n_classes, args.out_dir,
        "reagent_confusion_rule_based", "Rule-based reagent confusion (evaluation set)",
        labels=names, family_of=family_of, family_order=family_order,
    )
    both = sum(a == b == c for a, b, c in zip(rule_idx, planner_idx, true_idx))
    from backend.app.services.reagents import REAGENTS_BY_ID

    def _same_direction(a: str, b: str) -> bool:
        ra, rb = REAGENTS_BY_ID.get(a), REAGENTS_BY_ID.get(b)
        return ra is not None and rb is not None and ra.signs() == rb.signs()

    planner_dir = sum(_same_direction(p, t) for _ri, _pi, _ti, _r, p, t in rows)
    rule_dir = sum(_same_direction(r, t) for _ri, _pi, _ti, r, _p, t in rows)
    print(
        f"n={len(rows)} planner_correct={sum(a == c for a, c in zip(planner_idx, true_idx)) / len(rows):.3f} "
        f"rule_correct={sum(a == c for a, c in zip(rule_idx, true_idx)) / len(rows):.3f} "
        f"both_correct={both / len(rows):.3f} "
        f"planner_direction={planner_dir / len(rows):.3f} rule_direction={rule_dir / len(rows):.3f}"
    )
    print(f"wrote {code_path}")
    for name in (
        "reagent_confusion_planner",
        "reagent_confusion_rule_based",
    ):
        print(f"wrote {args.out_dir / (name + '.svg')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
