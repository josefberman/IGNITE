"""Append licensed open reaction dumps to ``unified_pairs.csv``.

Each line is kept only when one reactant component, run through one IGNITE
reagent SMARTS, sanitizes to one recorded product component. A pair already
present as the same parent, child, and reagent is skipped. Property columns
are XGBoost predictions. Existing rows and their scaffold splits are left
as they are. A new scaffold is assigned with the same 70/15/15 seed as the
original table.

Sources, all CC-BY-4.0:

* USPTO 2017–2025, van der Lingen, 10.5281/zenodo.23263003
* Chemical Reaction Database, 1.44M, 10.5281/zenodo.18109268
* Journal reactions with a DOI, 2006–2026, 10.5281/zenodo.22848999

The document id is a patent number or a DOI. The Chemical Reaction Database
lines carry neither, so they are added only when the same pair was not already
taken from a line that has one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdmolops import AllProbeBitsMatch, PatternFingerprint

from backend.app.domain.models import PROPERTY_KEYS
from backend.app.services.chemistry import edit_distance_proxy
from backend.app.services.safety import estimate_safety
from ml.data_gen.generate_pairs import scaffold_of
from ml.data_gen.uspto_pairs import _components, compile_templates, match_reaction

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "extra"
PAIRS = ROOT / "data" / "processed" / "unified_pairs.csv"
META = ROOT / "data" / "processed" / "unified_pairs_meta.json"

SOURCES = (
    {
        "name": "uspto_2017_2025",
        "license": "CC-BY-4.0",
        "doi": "10.5281/zenodo.23263003",
        "path": RAW / "reactionSmiles_USPTO_2017-2025.txt",
        "kind": "patent",
    },
    {
        "name": "academic_doi_2006_2026",
        "license": "CC-BY-4.0",
        "doi": "10.5281/zenodo.22848999",
        "path": RAW / "academic_13k.txt",
        "kind": "doi",
    },
    {
        "name": "vanderlingen_crd_1_44m",
        "license": "CC-BY-4.0",
        "doi": "10.5281/zenodo.18109268",
        "path": RAW / "reactionSmilesFigShare2025.txt",
        "kind": "bare",
    },
)


def _year_from_patent(patent: str) -> str:
    digits = ""
    for ch in patent:
        if ch.isdigit():
            digits += ch
            if len(digits) == 4 and digits.startswith(("19", "20")):
                return digits
        elif digits:
            digits = ""
    return ""


def _iter_lines(spec: dict):
    with spec["path"].open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if ">" not in line:
                continue
            if spec["kind"] == "bare":
                yield line, "", "", spec["name"]
                continue
            doc, _, rxn = line.partition("|")
            if ">" not in rxn:
                continue
            year = _year_from_patent(doc) if spec["kind"] == "patent" else ""
            yield rxn, doc, year, spec["name"]


_BANK: list[tuple[dict, object]] = []


def _init_fast() -> None:
    """Compile the reagent SMARTS once per worker and screen products by pattern fingerprint."""
    global _BANK
    RDLogger.DisableLog("rdApp.*")
    _BANK = [(tmpl, PatternFingerprint(tmpl["product_q"])) for tmpl in compile_templates()]


def _fast_match(reaction_smiles: str) -> list[dict]:
    """Same hits as ``match_reaction``, with a fingerprint screen before each SMARTS test."""
    if not _BANK:
        return match_reaction(reaction_smiles)
    parts = reaction_smiles.split(">")
    if len(parts) == 3:
        reactant_s, product_s = parts[0], parts[2]
    elif len(parts) == 2:
        reactant_s, product_s = parts[0], parts[1]
    else:
        return []
    products = _components(product_s)
    reactants = _components(reactant_s)
    if not products or not reactants:
        return []
    product_mols = [(mol, PatternFingerprint(mol)) for _, mol in products]
    product_smiles = {smi for smi, _ in products}
    candidates = []
    for tmpl, qfp in _BANK:
        query = tmpl["product_q"]
        try:
            if any(
                AllProbeBitsMatch(qfp, pfp) and mol.HasSubstructMatch(query)
                for mol, pfp in product_mols
            ):
                candidates.append(tmpl)
        except Exception:
            continue
    if not candidates:
        return []
    from backend.app.services.chemistry import sanitize_reaction_product
    from ml.site_candidates import reacting_atom_indices

    hits = []
    seen: set[tuple[str, str]] = set()
    for parent_smi, parent in reactants:
        for tmpl in candidates:
            try:
                if not parent.HasSubstructMatch(tmpl["reactant_q"]):
                    continue
                outcomes = tmpl["rxn"].RunReactants((parent,))
            except Exception:
                continue
            for pi, outcome in enumerate(outcomes):
                matched = None
                for prod in outcome:
                    prod = sanitize_reaction_product(prod)
                    if prod is None:
                        continue
                    try:
                        child = Chem.MolToSmiles(prod, canonical=True, isomericSmiles=False)
                    except Exception:
                        continue
                    if child in product_smiles and child != parent_smi:
                        matched = child
                        break
                if matched is None:
                    continue
                key = (parent_smi, tmpl["reagent_id"])
                if key in seen:
                    break
                seen.add(key)
                hits.append(
                    {
                        "parent_smiles": parent_smi,
                        "child_smiles": matched,
                        "reaction_family": tmpl["reaction_family"],
                        "reagent_id": tmpl["reagent_id"],
                        "smarts": tmpl["smarts"],
                        "site_atom_indices": json.dumps(reacting_atom_indices(parent, tmpl["rxn"], pi)),
                    }
                )
                break
    return hits


def _match_batch(rows: list[tuple[str, str, str, str]]) -> tuple[int, list[dict]]:
    hits = []
    n = 0
    for rxn, patent, year, source in rows:
        n += 1
        for hit in _fast_match(rxn):
            hit["patent"] = patent
            hit["year"] = year
            hit["source"] = source
            hits.append(hit)
    return n, hits


def collect_hits(workers: int, batch_size: int) -> tuple[list[dict], dict]:
    import multiprocessing as mp

    keys: set[tuple[str, str, str]] = set()
    usecols = ["parent_smiles", "child_smiles", "reagent_id"]
    existing = pd.read_csv(PAIRS, usecols=usecols)
    for row in existing.itertuples(index=False):
        keys.add((row.parent_smiles, row.child_smiles, row.reagent_id))
    print(f"existing pairs {len(keys)}", flush=True)

    hits: list[dict] = []
    stats = {spec["name"]: {"read": 0, "kept": 0} for spec in SOURCES}
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_fast) as pool:
        for spec in SOURCES:
            if not spec["path"].exists():
                raise SystemExit(f"Missing {spec['path']}")
            batch: list[tuple[str, str, str, str]] = []
            jobs = []
            pending = 0
            read = 0

            def drain(wait_one: bool) -> None:
                nonlocal pending
                if not jobs:
                    return
                ready = [jobs.pop(0)] if wait_one else jobs[:]
                if not wait_one:
                    jobs.clear()
                for job in ready:
                    _n, found = job.get()
                    for hit in found:
                        key = (hit["parent_smiles"], hit["child_smiles"], hit["reagent_id"])
                        if key in keys:
                            continue
                        keys.add(key)
                        hits.append(hit)
                        stats[hit["source"]]["kept"] += 1
                pending = len(jobs)

            for record in _iter_lines(spec):
                batch.append(record)
                read += 1
                if len(batch) >= batch_size:
                    jobs.append(pool.apply_async(_match_batch, (batch,)))
                    batch = []
                    pending += 1
                    if pending >= workers * 2:
                        drain(True)
                        if read % 20000 == 0:
                            print(
                                f"  {spec['name']} read {read} new {stats[spec['name']]['kept']}",
                                flush=True,
                            )
            if batch:
                jobs.append(pool.apply_async(_match_batch, (batch,)))
            drain(False)
            stats[spec["name"]]["read"] = read
            print(f"{spec['name']} read {read} new {stats[spec['name']]['kept']}", flush=True)
    return hits, stats


def _predict(smiles: list[str], models_dir: Path, workers: int) -> dict[str, dict]:
    import multiprocessing as mp

    from ml.data_gen.uspto_pairs import _init_predictor, _predict_one

    cache_path = ROOT / "data" / "processed" / "uspto_prop_cache.jsonl"
    predicted: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("props"):
                predicted[rec["smiles"]] = rec["props"]
    todo = [smi for smi in smiles if smi not in predicted]
    print(f"predicting {len(todo)} of {len(smiles)} molecules", flush=True)
    if not todo:
        return predicted
    ctx = mp.get_context("fork")
    pool = ctx.Pool(workers, initializer=_init_predictor, initargs=(str(models_dir),))
    try:
        with cache_path.open("a", encoding="utf-8") as cache:
            done = 0
            for smi, props in pool.imap_unordered(_predict_one, todo, chunksize=16):
                cache.write(json.dumps({"smiles": smi, "props": props}) + "\n")
                if props is not None:
                    predicted[smi] = props
                done += 1
                if done % 2000 == 0 or done == len(todo):
                    print(f"  properties {done}/{len(todo)}", flush=True)
    finally:
        pool.close()
        pool.join()
    return predicted


def _assign_splits(frame: pd.DataFrame, new_rows: list[dict], seed: int) -> None:
    known: dict[str, str] = {}
    for scaffold, split in zip(frame["scaffold"].astype(str), frame["split"].astype(str)):
        known.setdefault(scaffold, split)
    fresh = sorted({row["scaffold"] for row in new_rows if row["scaffold"] not in known})
    import random

    rng = random.Random(seed)
    rng.shuffle(fresh)
    n = len(fresh)
    train_n = int(0.7 * n)
    val_n = int(0.85 * n)
    for i, scaffold in enumerate(fresh):
        if i < train_n:
            known[scaffold] = "train"
        elif i < val_n:
            known[scaffold] = "val"
        else:
            known[scaffold] = "test"
    for row in new_rows:
        row["split"] = known[row["scaffold"]]


def append_pairs(hits: list[dict], models_dir: Path, workers: int, seed: int) -> dict:
    smiles = sorted({h["parent_smiles"] for h in hits} | {h["child_smiles"] for h in hits})
    predicted = _predict(smiles, models_dir, workers)
    rows = []
    dropped = 0
    safety_cache: dict[str, tuple[float, float]] = {}
    for hit in hits:
        parent = predicted.get(hit["parent_smiles"])
        child = predicted.get(hit["child_smiles"])
        if parent is None or child is None:
            dropped += 1
            continue
        safety = safety_cache.get(hit["child_smiles"])
        if safety is None:
            report = estimate_safety(hit["child_smiles"])
            safety = (report.score, report.sascore)
            safety_cache[hit["child_smiles"]] = safety
        row = {
            "parent_smiles": hit["parent_smiles"],
            "child_smiles": hit["child_smiles"],
            "scaffold": scaffold_of(hit["parent_smiles"]),
            "reaction_family": hit["reaction_family"],
            "reagent_id": hit["reagent_id"],
            "smarts": hit["smarts"],
            "site_atom_indices": hit["site_atom_indices"],
            "edit_distance": edit_distance_proxy(hit["parent_smiles"], hit["child_smiles"]),
            "label_type": "uspto_recorded+xgb_delta",
            "safety_score": safety[0],
            "sascore": safety[1],
            "patent": hit.get("patent", ""),
            "year": hit.get("year", ""),
            "source": hit["source"],
        }
        for key in PROPERTY_KEYS:
            row[f"parent_{key}"] = parent[key]
            row[f"child_{key}"] = child[key]
            row[f"delta_{key}"] = child[key] - parent[key]
        rows.append(row)
    frame = pd.read_csv(PAIRS)
    _assign_splits(frame, rows, seed)
    extra = pd.DataFrame(rows, columns=list(frame.columns))
    extra.to_csv(PAIRS, mode="a", header=False, index=False)
    by_source = extra["source"].value_counts().to_dict() if len(extra) else {}
    by_reagent = extra["reagent_id"].value_counts().to_dict() if len(extra) else {}
    return {
        "n_appended": int(len(extra)),
        "n_dropped_no_property": int(dropped),
        "n_pairs": int(len(frame) + len(extra)),
        "by_source": {k: int(v) for k, v in by_source.items()},
        "by_reagent": {k: int(v) for k, v in by_reagent.items()},
    }


def write_meta(match_stats: dict, gap_stats: dict) -> None:
    meta = json.loads(META.read_text())
    sources = meta.setdefault("sources", {})
    licenses = meta.setdefault("licenses", {})
    for spec in SOURCES:
        name = spec["name"]
        sources[name] = int(gap_stats["by_source"].get(name, 0))
        licenses[name] = spec["license"]
    meta["n_pairs"] = gap_stats["n_pairs"]
    meta["sha256"] = hashlib.sha256(PAIRS.read_bytes()).hexdigest()
    meta["open_reaction_append"] = {
        "match": match_stats,
        "n_appended": gap_stats["n_appended"],
        "n_dropped_no_property": gap_stats["n_dropped_no_property"],
        "dois": {spec["name"]: spec["doi"] for spec in SOURCES},
    }
    META.write_text(json.dumps(meta, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    RDLogger.DisableLog("rdApp.*")
    hits, match_stats = collect_hits(args.workers, args.batch_size)
    print(f"new hits {len(hits)}", flush=True)
    gap_stats = append_pairs(hits, args.models_dir, args.workers, args.seed)
    write_meta(match_stats, gap_stats)
    print(json.dumps({k: v for k, v in gap_stats.items() if k != "by_reagent"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
