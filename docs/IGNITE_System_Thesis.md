# IGNITE: A Computational Framework for Target-Driven Energetic Molecular Design

**Intelligent Generation and Navigation through Iterative Transformations of Energetics**

*This is the only project document that explains the system and reports results. Numbers below are the ones measured in this repository. Where a study has not been run, the section says so and gives the protocol, not a result.*

---

## How this document maps onto a paper

| Paper role | Section |
| --- | --- |
| Need for a path designer on four properties | [§1](#1-need-for-a-reaction-path-designer) |
| Why energetic-materials design is a distinct problem | [§2](#2-why-energetic-materials-design-is-difficult) |
| Beam search as the search framework | [§4](#4-beam-search) |
| Three planners that propose the next reaction and the next molecule | [§6](#6-three-planner-architectures) |
| Databases | [§7](#7-databases) |
| Training | [§8](#8-training) |
| Comparison with the rule-based modifier | [§9](#9-results) |
| Ablation of the family head and the site head | [§10](#10-ablation-protocol-not-yet-run) |
| Methods a paper or supplement still needs (catalog, properties, filters, software) | [§3](#3-task), [§5](#5-reaction-catalog-and-the-rule-based-proposer), [§11](#11-properties-validity-safety-and-novelty), [§12](#12-implementation) |

Claims that are safe to carry into a paper are marked as measured. The family-head and site-head lesion study in §10 has not been implemented.

---

## Abstract

IGNITE designs a short reaction path from a known energetic molecule toward four user-specified properties: crystal density, detonation velocity, detonation pressure, and solid heat of formation. The search is a beam search. At each node a proposer names a reagent and a reaction site; RDKit applies that reagent's SMARTS; an XGBoost model estimates the four properties of the product; invalid and critically hazardous structures are rejected; survivors are ranked by property error and synthetic accessibility.

Two proposers share one catalog of 73 reagents in 12 families. The rule-based proposer ranks reagents by the sign of their design effect and picks a site by a seeded shuffle. The learned proposer is a multitask message-passing network with a reagent head and a site head, in three layouts (§6). Training uses recorded reactions only (§7), and the input target is one the recorded child is closer to than the parent (§8.1). On the parent-grouped test split of the earlier 90-reagent catalog, which still had a family head, architecture 3 has the highest selection score, 2.0484, against 2.0461 and 2.0455 (§9.1). On the current 73-reagent test split, without the true family supplied, the architecture 3 trained on 5 Dec 2026 names the recorded reagent on 85.9% of 9,390 rows, against 1.8% for the sign ranker. Given the recorded reagent, its site head matches on 93.3% of 9,366 rows, against 71.5% for the shuffle (§9.2).

The head ablations in §10 have not been run.

Outputs are computational candidates. They are not experimental validations, hazard assessments, or legal novelty opinions.

---

## 1. Need for a reaction-path designer

An energetic formulation is specified by how the material performs, not by a target structure. The performance quantities used here are four:

| Symbol | Key | Meaning | Units | Accepted range |
| --- | --- | --- | --- | --- |
| ρ | `density` | Crystal / bulk density | g/cm³ | [0.8, 2.5] |
| D | `det_velocity` | Detonation velocity | m/s | [1000, 12000] |
| P | `det_pressure` | Detonation pressure | GPa | [0.1, 60] |
| ΔHf | `hf_solid` | Solid heat of formation | kJ/mol | [−1000, 1200] |

Density, detonation velocity, and detonation pressure are coupled: velocity and pressure rise with density and with the heat released on decomposition. Heat of formation is the chemical contribution to that heat release. A designer who matches one coordinate and ignores the other three has not matched the specification. When the paper is written, cite the performance equations actually used (Kamlet–Jacobs or the equivalent) at this point; this repository does not re-derive them. IGNITE treats the four numbers as the target vector

```text
t = (t_ρ, t_D, t_P, t_ΔHf)
```

and searches for a molecule whose estimated vector is close to t.

A structure generator that emits a SMILES string does not answer the practical question. A bench chemist needs a path: which known molecule to start from, which reaction to run, and at which atom. IGNITE is that path designer. It keeps a library of published energetic molecules, proposes one catalogued reaction at a time, and stops when the property error is inside a threshold or the depth limit is reached. The product of a run is the best molecule, its score, and the sequence of parents that produced it.

The system is a research tool for controlled settings. It does not claim a synthesis recipe, a measured performance, or a statement that a molecule is new.

---

## 2. Why energetic-materials design is difficult

The difficulty is not generic molecular optimization. It comes from the way energetic performance, chemistry, and the available data interact.

**The four targets move together, and often in opposite directions.** Adding a nitro group, an azide, a fluoro substituent, or a hydrocarbon side chain shifts density, oxygen balance, and heat of formation at once. A reagent that raises density can lower the heat of formation. The catalog therefore labels every reagent with a design direction in {−1, 0, +1}⁴, eighty-one possible sign patterns. The current catalog keeps 66 of them (§5.1). Matching the sign of the gap is not the same as choosing the reaction: several reagents share one direction and make different bonds.

**One edit rarely closes the gap.** The residual after a single reaction is still a four-dimensional vector. The search has to commit to a sequence, and an early reaction changes which later reactions are possible. Exhaustive enumeration of sequences is not available: each reagent can match many atoms, and each step multiplies the candidate set.

**The reacting atom matters as much as the reaction.** The same reagent on two atoms of one parent yields two molecules with different properties. Symmetric atoms that give the same product are one site; distinct products are different sites. A proposer that names only the reagent has not named the next molecule.

**Experimental coverage is thin.** Published crystal densities and detonation parameters exist for a small set of known energetics. Most products of a proposed edit have never been measured. IGNITE estimates them with XGBoost models trained on a tabulated set of about 16,000 molecules (`sample_start_molecules.csv`). Those estimates are the labels on every training pair and the scores inside the search. They are not calorimeter or detonation-test values. Out-of-domain products, including unusual cages and high-nitrogen rings, are where the estimator is weakest.

**Reaction corpora are not energetic-materials corpora.** The recorded reactions (§7) are US patents from 1976–2025, a 2023 reaction-SMILES release, the Chemical Reaction Database, journal reactions that carry a DOI, and a small non-patent Open Reaction Database subset. They are dominated by pharmaceutical and process chemistry. An IGNITE reagent is counted only when its SMARTS reproduces a recorded product. Most reactions do not match. Nitro, nitramine, azide, tetrazole, and cage chemistry are a thin slice of those corpora, which is why the merged table has 93,969 matched reactions and 64 hold rows, rather than the millions of raw rows.

**Safety and accessibility constrain the same atoms that improve performance.** Nitration, azidation, and N-oxidation are ordinary energetic edits and are allowed. Peroxides and long nitrogen chains are hard rejects. Synthetic accessibility (SAScore) enters the ranking. A path that reaches the property target through an unacceptable structure is discarded. Motif checks are computational filters, not a laboratory hazard assessment.

**There is no inverse map from (ρ, D, P, ΔHf) to a structure.** The operational answer is search: start from a measured molecule that is already near the target, and apply a short sequence of explicit reactions.

---

## 3. Task

### 3.1 What is optimized

Find a molecule m* reached by a path of catalogued reactions from a seed, minimizing

```text
total = 0.65 · mape_norm + 0.25 · s
```

where `mape_norm = min(MAPE / 100, 1)` and s ∈ [0, 1] is the synthetic-accessibility penalty (lower is better). Lower total is better. The edit-size proxy `|n_atoms(child) − n_atoms(parent)|` is stored on the modification record and is not part of the total (`minimal_edit_penalty` is written as 0).

MAPE across the four properties, with equal weights w_i = 0.25:

```text
MAPE(y, t) = Σ_i  w_i · percentage_error_i

percentage_error_i = |y_i − t_i| / |t_i| × 100    if |t_i| > 1e-10
                     |y_i − t_i| × 100            otherwise
```

A missing property is dropped and the remaining weights are renormalized. If no property is present, MAPE is 100%.

While the best MAPE is still above the user threshold, ranking uses explore weights `0.85 · mape_norm + 0.10 · s`, plus 0.04 if the candidate is an unedited generation-0 seed. That term keeps the beam from sitting on the starting library. After the run, survivors are re-scored with the final weights for display and export.

### 3.2 Constraints

- The molecule must parse, sanitize, be a single component, and contain only H, B, C, N, O, F, P, S, Cl, Br, I.
- Critical motifs (peroxide, long nitrogen chain, an internal score ≥ 0.95) are rejected. An azide is not rejected for being an azide.
- An optional novelty gate rejects exact known identities. It does not change the score of an accepted molecule.
- Safety findings, uncertainty intervals, and novelty evidence are internal. They are absent from the API response, the GUI, and the exports.

### 3.3 What one search step must predict

Given the parent and the gap t − y(parent), the proposer returns:

1. a **reagent** (the reaction), optionally via a **family** (the class that contains it);
2. a **site**, realized as one sanitized product of that reagent's SMARTS.

The reagent is the next reaction. The site is the next molecule. Beam search then estimates properties and decides whether the molecule stays in the beam.

---

## 4. Beam search

Module: `backend/app/services/beam_search.py`.

Beam search is the outer algorithm because the decision is sequential and the objective is only known after the product is estimated. A single greedy step cannot revise an early reagent. A full tree of 73 reagents times their sites, to depth 10, is not enumerable. The beam keeps K partial paths, expands each by at most N valid children, and prunes back to K.

### 4.1 Controls

| Parameter | Symbol | Meaning | Default |
| --- | --- | --- | --- |
| Depth | X | Maximum modification iterations | 10 (GUI) |
| Width | N | Valid expansions attempted per parent per iteration | 5 |
| Top K | K | Survivors retained after each iteration | 3 (GUI), 5 (API model default) |
| MAPE threshold | τ | Stop when the best MAPE is at or below this percent | 1% |
| Seed | — | RNG for the rule-based site shuffle | 42 |
| Literature properties | flag | Use exact tabulated values when the canonical SMILES matches | on |
| Novelty gate | flag | Hard-reject exact known molecules | off |

The server clamps depth ≤ 20, width ≤ 50, and top K ≤ 25.

### 4.2 Seeds

Search starts from `data/seeds/energetic_seed_library.csv` (override with `IGNITE_SEED_CSV`): 77 published neutral energetic molecules, rebuilt by `scripts/build_energetic_seed_library.py`. The original core is TNT, RDX, HMX, CL-20, PETN, TATB, HNS, FOX-7, NTO, LLM-105, TNAZ, nitroglycerin, picric acid, DNAN, TNB, tetryl, DATB, nitroguanidine, EGDN, BTF, ETN, MHN, HNB, ONC, TEX, nitromethane, and 2,4-DNT. Later batches add nitroaromatics, nitrate esters, nitroalkanes, nitramines, heterocycles, and the peroxides TATP and HMTD. Salts and ions are excluded. Each of the four properties carries a value, a source, and a provenance (`literature` or `predicted`). Predicted values come from the XGBoost models and are not indexed as literature.

`sample_start_molecules.csv` (~16,359 rows) is the property-model table. The seed loader refuses it.

Selection (`backend/app/services/seed_selector.py`):

1. Keep seeds with all four properties.
2. Compute MAPE against the target.
3. Prefer seeds with MAPE ≤ max(τ, 25%), so a 1% stop threshold still yields a starting pool.
4. If none qualify, take the lowest-MAPE seeds.
5. Return up to `max_seeds` (at least K).

Seed properties are tagged `dataset`.

### 4.3 Iteration

1. Stop on cancellation.
2. Exploring is true while the best MAPE exceeds τ.
3. Stop if the best MAPE is at or below τ and at least one expansion iteration has finished. On the first iteration a passing seed still receives one modification pass.
4. For each parent, request up to N children from the selected proposer (§5 or §6).
5. Drop a child whose canonical SMILES is already in `seen`. Estimate properties. Apply the safety gate and, if enabled, the novelty gate. Score with explore or final weights.
6. Pool the current beam with the children and re-score.
7. If exploring and K > 1, reserve at least ⌈K/2⌉ slots for generation > 0. Fill the rest by ascending total. Keep K.
8. Update the global best: lower total, then lower MAPE. While exploring, prefer a child within about one MAPE point of the best seed.
9. Emit progress. Strip safety, novelty, and uncertainty before the payload leaves the server.

Termination is the MAPE threshold, depth X, or cancellation. The result is `best`, `top_k`, and the parent lineage of every modified candidate.

A 50-target suite of this loop is summarized in §9.3. It measures the search, not the next-reaction accuracy.

---

## 5. Reaction catalog and the rule-based proposer

Modules: `backend/app/services/reaction_primitives.py`, `backend/app/services/reagents.py`. A unit test keeps the primitive deltas and the rule-based list on the same ids.

### 5.1 Catalog

There are **12 families** and **73 reagents**. Families: nitration, azidation, heterocycle, oxidation, amination, halogenation, dehydrogenation, arylation, reduction, alkylation, aromatization, identity.

Each reagent has:

- one design direction (Δρ, ΔD, ΔP, ΔHf) with each component in {−1, 0, +1};
- three SMARTS spellings of the same transformation;
- an effect word per property (`raise`, `lower`, `neutral`) equal to the sign of that component.

The 73 reagents cover 66 of the 81 directions. A reagent stays in the catalog only when it has at least 8 rows in `unified_pairs.csv`, so the stratified split in §8.3 can place it in train, validation, and test. Seventeen reagents were under that cutoff and were removed, with their 33 rows. The smallest remaining reagent has 11 rows. Heterocycle is one reagent, `nitrile_to_tetrazole`. The zero direction is `hold` (a carbon atom unchanged). A separate identity primitive exists for the strategy-pool construction and is not in the proposer vocabulary.

Some of the 66 directions have more than one reagent, because the reactions differ. Aromatic nitration and aliphatic nitration share a sign pattern. Two removed reagents were not a direction loss: `dehydrogenate_CC` still has the direction of `azide_methyl` (7 rows), and `cyano_CH` still has the direction of `tetrazole_CH` (2 rows). The other fifteen were the only reagent for their direction. Order is (Δρ, ΔD, ΔP, ΔHf).

| Δρ | ΔD | ΔP | ΔHf | Removed reagent | Rows |
| --- | --- | --- | --- | --- | ---: |
| −1 | −1 | −1 | −1 | `nitro_to_methyl_arom` | 3 |
| −1 | −1 | −1 | +1 | `nitramine_to_nitrosamine` | 0 |
| −1 | 0 | −1 | +1 | `methyl_to_H` | 0 |
| −1 | +1 | +1 | −1 | `iodo_to_nitro` | 3 |
| −1 | +1 | +1 | 0 | `chloro_to_nitro` | 7 |
| 0 | 0 | −1 | −1 | `nitramine_to_amine` | 0 |
| 0 | 0 | −1 | +1 | `azide_arom` | 7 |
| 0 | 0 | 0 | −1 | `remove_azide_arom` | 0 |
| 0 | 0 | 0 | +1 | `pyrazole_CH` | 0 |
| 0 | 0 | +1 | +1 | `triazole_CH` | 0 |
| 0 | +1 | −1 | 0 | `isocyanate_CH` | 1 |
| 0 | +1 | +1 | 0 | `methyl_to_nitromethyl` | 2 |
| +1 | 0 | −1 | +1 | `hydrazino_CH` | 1 |
| +1 | 0 | 0 | +1 | `hydroperoxy_CH` | 0 |
| +1 | +1 | 0 | +1 | `trinitromethyl` | 0 |

The learned proposer predicts a reagent, then a site. It does not predict a family. The rule-based proposer never reads the family. Both lists are the same reagent ids.

### 5.2 Rule-based proposer

Given parent properties y and targets t:

1. Score every reagent not yet tried on this parent by how its effect signs agree with the gap, weighted by the size of each gap. Ties break by reagent id (`rank_reagents_for_gap`).
2. Run that reagent's three SMARTS with RDKit `RunReactants`.
3. Sanitize. Drop multi-component products and products identical to the parent.
4. Shuffle the distinct products with the search seed and take the first. That shuffle is the site. The next expansion of the same parent continues at the next reagent.

Accepted children are tagged `planner="rule_based"`. The family field on that record is the reagent id, because no family was chosen.

This proposer is the baseline in §9. It is also a complete search mode: planner mode and rule-based mode are separate runs, selected in the GUI or by `mode` on the API. If the learned checkpoint is missing, planner mode returns an error. It does not switch to the rule-based proposer.

---

## 6. Three planner architectures

Module: `ml/models/architectures.py`, class `MultitaskPlanner`. The three training scripts are `scripts/train_arch1_parallel.py`, `scripts/train_arch2_cascade_fc.py`, and `scripts/train_arch3_cascade.py`.

All three instantiate the same trunk and the same two towers. They differ in whether the site tower sees the reagent, and in whether two dense layers sit on the shared graph vector. None of them has a family head.

### 6.1 Shared trunk

The encoder is residual bond message passing.

- Atom projection, then **3 shared message-passing layers**, hidden size 128, dropout 0.15, 5 bond-type embeddings (single, double, triple, aromatic, other).
- Mean-plus-max readout, FiLM from the signed normalized target−parent gap, and a gap-aware attention over atoms, fused into one graph vector.
- Two towers, each one hidden layer of width 128:
  - **reagent** — which reaction, among reagents whose SMARTS matches the parent;
  - **site** — a logit per atom. At training time the loss is a softmax over the reagent's candidate sites, and every site that yields the labeled child is correct.

The reagent head names the next reaction. The site head, followed by execution of the SMARTS, names the candidate molecules. Online, those candidates are returned even when the predicted MAPE is higher than the parent's, closest first (§6.4).

### 6.2 The three layouts

| | Conditioning | Shared dense layers | Parameters |
| --- | --- | ---: | ---: |
| Architecture 1 | parallel | 2 | 284,751 |
| Architecture 2 | cascade | 2 | 310,479 |
| Architecture 3 | cascade | 0 | 276,943 |

**Parallel (architecture 1).** Each tower reads the shared vector and the gap. The site tower does not receive the reagent. An error in one head is not an input to the next.

**Cascade (architectures 2 and 3).** The reagent tower reads only the shared vector and the gap. It is not given a family. The site tower reads an embedding of the reagent id. Training supplies the true reagent. At search time the site tower receives the reagent the search is placing. Architecture 2 applies two shared dense layers to the graph vector before the fork. Architecture 3 forks from the graph vector directly.

The checkpoints in `output/arch1`, `output/arch2`, and `output/arch3` were trained with a family head. They do not match this layout. The numbers in §9 are those earlier runs.

A fourth layout, with a private message-passing stack on the site branch only, was removed from the project.

### 6.3 What was held fixed

Hidden size 128, 3 shared message-passing layers, one-layer towers, dropout 0.15, the loss in §8, and the unstratified parent-grouped 80/10/10 split reported in §9.1. The comparison is of conditioning and of the shared dense layers, not of width or depth.

### 6.4 Online use

`ModificationMechanism.expand` in planner mode:

1. Encode the parent and the signed normalized gap t − y.
2. Rank the reagents whose SMARTS matches the parent.
3. Take the next three reagents in that order, skipping reagents already tried on this parent. One call does not spend the rest of the list.
4. For each of those reagents, keep the site head's top three products, highest mean site logit first. Architectures 2 and 3 pass that reagent's id into the site tower.
5. Predict each product's four properties. Keep the product whether or not its MAPE is higher than the parent's. Return the lowest MAPE first, up to the beam width.
6. Tag accepted children `planner="learned"` and record the reagent. The family field is the catalog family of that reagent, not a prediction.

The true reagent is not an input at search time. The reagent is one of the three the model ranked highest among those not yet tried, and the site is one of the three it ranked highest for that reagent. The gold reagent in §8 is used only while a training pair is being scored.

---

## 7. Databases

Training and evaluation use recorded reactions only: `data/processed/unified_pairs.csv`, with counts and the checksum in `unified_pairs_meta.json`. A row is a reaction that was published, not a SMARTS application invented for the training file. It is kept when one reactant component, passed through one IGNITE reagent SMARTS, sanitizes to one recorded product component. The site is the reacting-atom list of that match. Columns are parent and child SMILES, family, reagent id, reacting atoms, the four property deltas, plus patent, year, and source.

Filters, applied the same way to every source:

- 6 to 80 heavy atoms;
- the molecule contains carbon;
- stereochemistry is removed, so a stereo mark the SMARTS does not write does not reject a real reaction;
- the SMARTS must reproduce a recorded product;
- the first hit per parent and reagent is kept;
- duplicate (parent, child, reagent) rows collapse to one.

`parent_*`, `child_*`, and `delta_*` are XGBoost predictions. The source reactions do not report the four properties. The original non-hold rows keep a Bemis–Murcko scaffold label at 70/15/15, seed 42 (46,304 / 7,779 / 10,394). Appended rows use the split already stored for that scaffold, or a new 70/15/15 draw with the same seed when the scaffold is new. The column on the full file is 67,554 train / 11,384 validation / 15,095 test. The three architecture runs do not train on that label. They re-split by parent, 80/10/10, seed 42. Hold-out identity rows are added after the scaffold label: 64 parents, child equal to parent, all four deltas 0, reagent `hold`, site label a carbon atom. They are spread across the scaffold label 48 / 9 / 7, and those architecture runs count them inside their own 80/10/10. The splitter in §8.3 now also stratifies by reagent; the runs in §9 predate that change and predate the three sources added below.

| Source | Rows after dedup | License |
| --- | ---: | --- |
| USPTO grants, 1976–Sep 2016 (Lowe, figshare 10.6084/m9.figshare.5104873, file `1976_Sep2016_USPTOgrants_smiles.rsmi`) | 34,258 | CC0-1.0 |
| USPTO applications, 2001–Sep 2016 (same figshare record) | 10,294 | CC0-1.0 |
| van der Lingen reaction SMILES, figshare 22491730 (2023) | 19,861 | CC-BY-4.0 |
| Open Reaction Database, non-patent subset | 64 | CC-BY-SA-4.0 |
| USPTO grants and applications, 2017–2025 (van der Lingen, Zenodo 10.5281/zenodo.23263003) | 24,491 | CC-BY-4.0 |
| Chemical Reaction Database, 1.44M, pairs not already present (van der Lingen, Zenodo 10.5281/zenodo.18109268) | 4,196 | CC-BY-4.0 |
| Journal reactions with a DOI, 2006–2026 (van der Lingen, Zenodo 10.5281/zenodo.22848999) | 805 | CC-BY-4.0 |
| Hold identities | 64 | added so the zero-gap reagent `hold` has rows |
| **Total** | **94,033** | |

Raw reaction counts before the IGNITE filter are much larger (about 1.81 million grant reactions, 1.94 million application reactions, 0.73 million van der Lingen lines, 0.18 million non-patent ORD reactions, 574,377 USPTO lines from 2017–2025, 1,446,478 Chemical Reaction Database lines, and 13,338 DOI lines). The filter is why the table is small. ORD contributes almost nothing because high-throughput coupling screens do not match this catalog. The 1.44 million-line file is mostly the same US patents, so only 4,196 of its pairs are in the table.

Not used, and not a substitute: Pistachio, Reaxys, CAS, the USPTO-50k / USPTO-MIT slices of the same grants, the WIPO extract on figshare 31332892, and CHORISO. Those last two have no license on the deposit.

The table uses the current 12-family, 73-reagent catalog. Seventeen reagents had fewer than 8 rows and were removed, which dropped 33 rows. Every remaining reagent has at least 11 rows. Architectures 1 and 2 were trained on the unstratified parent split of the earlier 64,569-row, 90-reagent file: 51,656 / 6,457 / 6,456. The architecture 3 checkpoint in `output/arch3` was trained on 5 Dec 2026 on the reagent-stratified split of the current file: 75,231 / 9,412 / 9,390 (§8.3).

### 7.1 Property models

`models/{density,det_velocity,det_pressure,hf_solid}.joblib`, each an `XGBRegressor` on a 119-dimensional descriptor (`backend/app/services/descriptors.py`):

1. molecular weight;
2. a zero-point-energy proxy from bond-frequency heuristics;
3. a volumetric heat-capacity stub, fixed at 0, kept so the vector length stays stable;
4. a HOMO–LUMO proxy from the Gasteiger charge span;
5. counts of a fixed SMARTS list;
6. aromatic-ring count, hydrogen-bond acceptor count, hydrogen-bond donor count.

If descriptors fail, the molecule is dropped from expansion. At search time the estimator (`property_estimator.py`) uses, in order, the seed's own tabulated value, an exact canonical-SMILES literature hit when that flag is on, then XGBoost. A nearby molecule does not donate its properties.

---

## 8. Training

Trainer: `ml/training/train_multitask.py`, called from `ml/training/cv_train.py` by the three architecture scripts.

### 8.1 Objective

For each pair the loss is the sum of:

- **reagent** cross-entropy over reagents whose SMARTS matches the parent, with the gold reagent always allowed. The true family is not supplied and does not restrict the classes;
- **site** softmax over the gold reagent's candidate sites. Every site that produces the labeled child is a positive. If no candidate is labeled, the softmax is over all atoms. Architectures 2 and 3 also receive an embedding of that gold reagent. Architecture 1 does not.

Each term has weight 1. There is no family term and no property-delta regression in this loss. The supervised reaction is the recorded one, and it is a reaction that decreases the gap to the target shown as input.

During training that target is the recorded child's properties, or a nearby point, kept only when the child's MAPE to it is lower than the parent's (`sample_gap_reducing_target`). The encoded input is the signed, normalized target − parent, the same encoding inference uses for the user's target. Evaluation uses the recorded child as the target, so the reported top-1 does not depend on the draw.

### 8.2 Epoch selection

These two scores are how a training pair is graded. Top-1 is the only cutoff: the argmax either matches the label or it does not.

```text
score = (site top-1) + (reagent top-1)
```

Early stopping keeps the epoch with the highest validation score. Patience is 7. The test split is scored once, on that epoch. The printed test line reports four numbers and no top-3. Reagent micro-F1 is the reagent top-1, and site micro-F1 is the site top-1. Macro-F1 is the unweighted mean of per-class F1. A reagent class is a reagent id. A site class is the local site number: products of the labeled reagent that share a child are one site, ordered by the lowest reacting-atom index. A class counts if it is a true label or a prediction.

| Name | What is supplied | Definition |
| --- | --- | --- |
| Reagent top-1 | the parent and the gap | The top reagent, among reagents whose SMARTS matches the parent, is the labeled reagent |
| Site top-1 | the true reagent on architectures 2 and 3; nothing further on architecture 1 | The top site, among that reagent's candidate sites, is a site that yields the labeled child |

The reagent score is not given the true family. On architectures 2 and 3 the site score is given the true reagent, which is the same reagent the site loss sees. It measures that head, not the reagent the search would have selected.

At inference those labels do not exist (§6.4). The reagent head is not given the true family, and the site head is not given the true reagent. Search takes the next three reagents in the model's order, then the top three sites of each. A correct site score in this table does not mean the search would have selected that reagent.

### 8.3 Run

| | |
| --- | --- |
| Data | `unified_pairs.csv`, recorded reactions, 12 families, 73 reagents |
| Split | Parent-grouped and reagent-stratified, 80/10/10, seed 42: 75,231 train / 9,412 validation / 9,390 test. Every row of one parent stays in one split. Parents are assigned rarest reagent first, so each reagent's three counts are its share of the 94,033 rows. Every reagent has at least 11 rows, so each has a row in train, validation, and test. The scaffold label stored in the CSV is not used. |
| Optimizer | AdamW, learning rate 2×10⁻⁴, weight decay 10⁻⁴ |
| Batch size | 16 |
| Epochs | 100, patience 7 |
| Applicability masks | on |

---

## 9. Results

### 9.1 The three architectures

Held-out test of the three runs trained on 27 Nov 2026. Architectures 1 and 2 are still `output/arch1/model_card.json` and `output/arch2/model_card.json`. The architecture-3 column is that same run; `output/arch3/model_card.json` was replaced on 5 Dec 2026 by the 73-reagent training reported in §9.2, so these architecture-3 numbers are no longer in that file. Each run used the gap-reducing target in §8.1. The split is the unstratified parent-grouped split, 80% train / 10% validation / 10% test, seed 42, on the 64,569 recorded pairs: 6,456 test pairs, of which 6,441 have a site label. It is not the reagent-stratified split in §8.3, and it uses the 90-reagent catalog. The columns use that run's score, 0.25 × family top-1 + site top-1 given the true reagent + reagent top-1 given the true family. That is not the score in §8.2. Higher is better. The epoch is the one early stopping kept.

| | Epoch | Family top-1 | Reagent top-1, true family | Site top-1, true reagent | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Architecture 1 | 26 | 0.916 | 0.903 | 0.914 | 2.0461 |
| Architecture 2 | 26 | 0.917 | 0.903 | 0.913 | 2.0455 |
| Architecture 3 | 22 | 0.916 | 0.906 | 0.914 | 2.0484 |

Architecture 3 has the highest selection score. Architecture 1 is 0.0023 behind it, and architecture 2 is 0.0029 behind it. Family top-1 is 0.916–0.917 on all three. The reagent gap is the one that moves the score: architecture 3 is 0.906 given the true family, and the other two are 0.903. Site top-1 is 0.914, 0.913, and 0.914. The rule-based comparison in §9.2 uses the later architecture-3 checkpoint, not this one, and it does not supply the true family.

### 9.2 Architecture 3 against the rule-based proposer

`output/arch3/planner.pt`, trained 5 Dec 2026. The split is the reagent-stratified parent split of the 94,033-row, 73-reagent file (§8.3): 9,390 test rows. Early stopping kept epoch 26. On that split the model card reports family top-1 0.927, reagent top-1 given the true family 0.918, site top-1 given the true reagent 0.932, and selection score 2.0823. The comparison below does not supply the true family. A row is kept when both methods return a decision. Figures: `docs/figures/reagent_confusion_planner.svg`, `docs/figures/reagent_confusion_rule_based.svg`, `docs/figures/site_confusion_planner.svg`, `docs/figures/site_confusion_rule_based.svg`.

| Decision | Rows | Architecture 3 | Rule-based |
| --- | ---: | ---: | ---: |
| Reagent | 9,390 | 0.859 | 0.018 |
| Site, given the recorded reagent | 9,366 | 0.933 | 0.715 |
| Gap direction | 9,390 | 0.861 | 0.255 |

Micro-F1 is the accuracy in that table. On the same rows, rule-based macro-F1 is 0.019 for the reagent and 0.192 for the site. Macro-F1 is the unweighted mean of per-class F1. A reagent class is a reagent id (73 classes appear). A site class is the local site number (18 classes appear).

**Reagent.** Architecture 3 takes its top family, then its top reagent inside that family, among reagents whose SMARTS matches the parent. The true family is not supplied. The rule-based proposer takes the first gap-ranked reagent that matches the parent. The label is the reagent that produced the recorded child. The sign table has 66 directions, and several reagents share one, so a ranker that sees only signs cannot identify which of those reagents was used. The learned head names the recorded reagent on 85.9% of rows. The 0.918 reagent top-1 in the model card is higher because that score is given the true family.

**Site.** Both methods are given the recorded reagent, so the comparison is the site decision alone. A site is one distinct product; symmetric atoms that give the same product count as one site, numbered within that parent by the lowest reacting-atom index. Architecture 3 picks the candidate with the highest mean site-head score. The rule-based proposer picks the first product of a seeded shuffle. The head matches the recorded product on 93.3% of rows. The shuffle matches on 71.5%, which is what a shuffle does when many reagents have only one or two products. Twenty-four test rows had no candidate whose product was the recorded child and are absent from this count.

**Gap direction.** Same reagent choices as the reagent row. A choice is correct when its design signs (Δρ, ΔD, ΔP, ΔHf) equal the recorded reagent's design signs. The reagent id may differ. Architecture 3 matches the direction on 86.1% of rows, 0.2 points above its exact-reagent accuracy, so when it names the right direction it almost always names the recorded reagent. The rule-based ranker matches the direction on 25.5% of rows. That is the task it is built for, and it is much higher than its 1.8% exact-reagent accuracy: it often points the same way as the recorded reaction and still names a different reagent.

This is a next-reaction and next-product comparison. It is not a claim about the beam-search score in §9.3.

### 9.3 Search trajectories

`docs/figures/benchmark_s50_d20_w5_k3/` plots, over 50 targets, the mean best-path score and the mean normalized MAPE against generation. The same script writes the mean SA score as `best_path_sascore_vs_generation`. The beam is width 5, depth 20, top K 3. Lower is better. A run that ends early keeps its final value at later generations (carry-forward), and each mode is extended only to the longest path observed for that mode.

| Mode | Last generation reported | Mean score ± s.d. | Mean MAPE/100 ± s.d. |
| --- | ---: | ---: | ---: |
| Learned planner | 19 | 0.055 ± 0.065 | 0.052 ± 0.090 |
| Rule-based | 14 | 0.055 ± 0.047 | 0.049 ± 0.063 |

On this suite the two modes finish at the same mean ranking score. The rule-based paths are shorter, and the standard deviation of the planner's final score is larger. The figure CSV does not record which checkpoint was loaded. Do not cite these curves as an architecture-3 result until that checkpoint is identified. Next-reaction accuracy (§9.2) and closed-loop score (§9.3) are different measurements; the first favors architecture 3 by a wide margin, and the second, on this 50-target suite, does not.

### 9.4 What a paper can and cannot claim from the present numbers

Can claim, with the dataset named:

- On the unstratified parent-grouped test split of the earlier 64,569-row, 90-reagent file (§9.1), after training with the gap-reducing target, architecture 3 scores 2.0484, architecture 1 scores 2.0461, and architecture 2 scores 2.0455. Those heads are graded with the true family and the true reagent supplied. These scores are not measurements on the 94,033-row, 73-reagent file in §7.
- On the reagent-stratified test split of the 94,033-row, 73-reagent file, the 5 Dec 2026 architecture 3 names the reagent on 85.9% of 9,390 rows and the gap direction on 86.1%, against 1.8% and 25.5% for the sign ranker. The true family is not supplied. Given the recorded reagent, its site head matches on 93.3% of 9,366 rows, against 71.5% for the shuffle.

Cannot claim yet:

- that architecture 3 improves the beam-search score over the rule-based proposer;
- any result from the ablations in §10.

---

## 10. Ablation protocol (not yet run)

No family-head ablation and no site-head ablation has been trained or evaluated. The protocol below was written for the family-head layout. The architectures in §6 no longer have a family head, so A0–A2 are not runs of the current model. Do not fill the tables until the runs exist.

The question is whether each auxiliary head earns its place inside architecture 3, which is the selected model. The trunk, the optimizer, the split, and the reagent loss stay fixed. Only the lesion changes.

### 10.1 Family head

The family head was a coarse label over the twelve classes, and a correct reagent already determines the family. The current architectures do not have that head: the reagent tower reads the shared vector and the gap (§6). The table is the comparison that was specified while the head was still in the model. It has not been run.

Three runs, same architecture-3 trunk:

| Run | Family loss | What the reagent tower reads |
| --- | --- | --- |
| A0, reference | on | family hidden state (architecture 3 as published) |
| A1, lesion | off | shared vector and gap only; no family tower |
| A2, auxiliary | on | shared vector and gap only; family is trained but not fed forward |

A1 asks whether family supervision is necessary. A2 asks whether the benefit, if any, is the cascade connection rather than the extra gradient.

Report, on the same test split: reagent top-1, all-three accuracy (site still required; family counted correct only for A0 and A2), selection score, and parameter count. Then run the beam-search suite of §9.3 with each checkpoint and report final mean score and mean MAPE. The search suite is required, because §9.3 already shows that a large reagent-accuracy gap need not appear as a score gap.

### 10.2 Site head

The site head is the step from "which reaction" to "which molecule." The offline comparison in §9.2 shows 0.933 against 0.715 for a shuffle when both methods are handed the recorded reagent. Search uses that head to name each reagent's top three products and returns them lowest predicted MAPE first, including products farther from the target than the parent (§6.4). A lesion has to say whether that site choice is what improves the beam.

Three runs. The reagent tower is architecture 3 in every case. The site policy changes.

| Run | Site head | How the product is chosen |
| --- | --- | --- |
| B0, reference | trained; architectures 2 and 3 embed the reagent id | site head names the top three products of each of the top three reagents; they are kept even if farther from the target than the parent, lowest MAPE first (§6.4) |
| B1, lesion | not trained; its loss weight is 0 | seeded shuffle of the chosen reagent's products, as in §5.2 |
| B2, estimator site | not trained | rank the chosen reagent's products by alignment of the XGBoost delta with the gap, with no site head |

Report site top-1 given the gold reagent, site top-1 given the model's own reagent, and the beam-search final score and MAPE. B1 versus B0 is the shuffle lesion. B2 versus B0 asks whether the property models alone, which the search already trusts for ranking, are enough to pick the atom.

### 10.3 Controls

- Same seed, recorded-reaction split, and epoch-selection rule as §8. For A1 and B1 the selection score drops the missing term; write the modified formula into the model card.
- Train the reference and every lesion on `unified_pairs.csv`. Report them on that test split.
- One seed is not a variance estimate. If the paper reports a difference of a few thousandths in beam score, repeat the training seed. A lesion smaller than the reagent gap in §9.2 should be described as small.

### 10.4 Status

| Study | Status |
| --- | --- |
| Architecture comparison on the recorded test split, §9.1 | measured, gap-reducing target, 27 Nov 2026 |
| Reagent and site comparison with the rule-based proposer, §9.2 | measured, architecture 3 of 5 Dec 2026, reagent-stratified test split |
| Search trajectories, §9.3 | measured, checkpoint not recorded in the figure |
| Family-head lesion A1, A2 | not run |
| Site-head lesion B1, B2 | not run |

---

## 11. Properties, validity, safety, and novelty

### 11.1 Validity

`backend/app/services/chemistry.py`. A candidate is rejected for: SMILES parse failure (`parse_failed`), sanitize or valency failure (`sanitize_failed`), more than one fragment (`multi_component`), an element outside H, B, C, N, O, F, P, S, Cl, Br, I (`disallowed_element_*`), or a canonical SMILES equal to the parent (`unchanged`). The beam's `seen` set is canonical SMILES.

Reaction products additionally pass `sanitize_reaction_product` (kekulization, extra hydrogen on ring nitrogen, shedding of excess hydrogen, drop of a second N-oxide).

### 11.2 Safety

`backend/app/services/safety.py`. Findings stay inside the process. They feed the hard gate and the accessibility term.

SAScore uses RDKit Contrib `SA_Score` or `BRSAScore` when installed, otherwise a heuristic on rings, rotatable bonds, size, heteroatoms, and motif strings (about 1–10), mapped smoothly into [0, 1]. Motifs scanned: peroxide, long nitrogen chain, azide, diazo, nitro together with peroxide.

```text
safety_score = min(1, f(SA) + min(0.4, 0.1 · (motif count)))
```

Hard reject: peroxide, `invalid`, `long_n_chain`, or `safety.score ≥ 0.95`. The soft score is the accessibility penalty s in §3.1. It is not a separate safety term in the published total.

### 11.3 Novelty gate

`molecule_identity.py`, `novelty.py`. Providers run only when `novelty_as_gate` is set. Resolution is canonical SMILES, InChIKey, PubChem CID, IUPAC name and synonyms, the seed table, OpenAlex, and configured patent providers. Exact identity only. There is no analogue or fingerprint neighbour test.

| Condition | Status | Gate |
| --- | --- | --- |
| Exact seed or a confirmed database hit | `known` | reject |
| A provider is missing or the search is incomplete | `incomplete_search` | keep |
| Checked providers return no exact hit | `no_match_found` | keep |

A missing API key does not establish that a molecule is new. It only fails to reject it.

### 11.4 Uncertainty

`uncertainty.py`. Source tags (`dataset`, `literature`, `xgboost`) are kept internally. Confidence intervals are not computed for the client and do not appear in progress, results, or exports.

---

## 12. Implementation

### 12.1 Stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Pydantic, port 8080 |
| Jobs | SQLite, background threads |
| Chemistry | RDKit |
| Property models | XGBoost, joblib |
| Planner | PyTorch, optional |
| Frontend | React, TypeScript, Vite, port 5173, proxying `/api` |
| Containers | Docker Compose under `infra/` |

Port 8000 is avoided because it collides with the HPLIP web UI on some Linux machines.

### 12.2 API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/health` | Liveness |
| GET | `/api/v1/models` | Model metadata, including whether the learned planner loaded |
| POST | `/api/v1/search` | Start a beam search (`mode` is `planner` or `rule_based`) |
| GET | `/api/v1/search/{id}/progress` | Poll |
| GET | `/api/v1/search/{id}/events` | Server-sent progress |
| GET | `/api/v1/search/{id}` | Final result |
| POST | `/api/v1/search/{id}/cancel` | Cancel |
| GET | `/api/v1/search/{id}/export.csv` | CSV |
| GET | `/api/v1/search/{id}/export.sdf` | SDF |
| GET | `/api/v1/molecule/depict?smiles=&size=` | RDKit 2D PNG |

Out-of-range targets return HTTP 422.

### 12.3 Interface

`frontend/src/App.tsx`. Target form with units; depth, width, top K, MAPE threshold, literature toggle, novelty toggle, and the modifier (learned or rule-based). Live progress shows iteration, beam size, generated and rejected counts, and the best MAPE and score. A scoring panel states `total = 0.65 × mape_norm + 0.25 × sascore`. Candidate cards show the 2D structure, SMILES, InChIKey, the four properties with their source, and the score components. The lineage is a chain of structures. CSV export omits safety, novelty, and uncertainty.

---

## 13. Limitations and dual-use

1. **Estimator error.** The four properties of proposed molecules are XGBoost predictions except where a seed or an exact literature hit exists. The training pairs use those same predictions as deltas.
2. **Recorded reactions only.** Training pairs are published reactions that an IGNITE SMARTS reproduces. The four property deltas on those rows are still XGBoost predictions. The source reactions do not report them.
3. **Search versus next-reaction.** Reagent accuracy and beam score did not move together on the 50-target suite, and that suite's checkpoint is not identified in the figure.
4. **Corpus bias.** Matched reactions are whatever the SMARTS happened to reproduce in USPTO, the 2023 reaction-SMILES release, the Chemical Reaction Database, the DOI journal file, and the non-patent ORD subset. Energetic-specific reactions are a small fraction of those corpora.
5. **Novelty.** An incomplete provider search is not evidence of novelty.
6. **Safety.** Motif lists and SAScore are not a hazard assessment and not a permit to synthesize.
7. **Dual-use.** The software proposes modifications to energetic molecules. It is a research instrument for controlled use. It is not a production recipe generator.
8. **Ablations.** §10 is a protocol. It is not a result.

---

## 14. Glossary

| Term | Meaning |
| --- | --- |
| MAPE | Mean absolute percentage error against the four targets |
| Gap | Target minus the parent's estimated properties, or child minus parent in a training pair |
| Direction | The sign pattern of a reagent's design effect, in {−1, 0, +1}⁴. Eighty-one patterns exist; the catalog contains 66 |
| Family | One of 12 reaction classes. Predicted by the learned proposer only |
| Reagent | One catalogued transformation, with three SMARTS spellings |
| Site | One distinct product of a reagent on a parent |
| Beam depth X | Maximum number of modification iterations |
| Beam width N | Expansions requested per parent per iteration |
| Top K | Survivors kept after each iteration |
| Explore mode | Reweighting used while the best MAPE is above the threshold, including a penalty on unedited seeds |
| Hold | An identity training row: child equals parent, gap is zero, reagent is `hold` |
| Architecture 3 | Cascade family → reagent → site, 3 shared message-passing layers, no shared dense layers. The selected learned proposer |

---

## 15. Repository map

| Resource | Path |
| --- | --- |
| High-level diagram | `docs/architecture/IGNITE_High_Level_Architecture.png` |
| Modification diagram | `docs/architecture/IGNITE_Modification_Architecture.png` |
| Beam search | `backend/app/services/beam_search.py` |
| Ranking | `backend/app/services/scoring.py` |
| Rule-based proposer | `backend/app/services/reagents.py` |
| SMARTS catalog | `backend/app/services/reaction_primitives.py` |
| Learned expansion | `backend/app/services/modification.py` |
| Planner model | `ml/models/architectures.py` |
| Training | `ml/training/train_multitask.py`, `ml/training/cv_train.py` |
| Architecture scripts | `scripts/train_arch1_parallel.py`, `scripts/train_arch2_cascade_fc.py`, `scripts/train_arch3_cascade.py` |
| Recorded pairs | `ml/data_gen/uspto_pairs.py`, `ml/data_gen/ingest_open_reactions.py`, `data/processed/unified_pairs.csv` |
| Architecture-3 confusion figures | `docs/figures/reagent_confusion_*.svg`, `docs/figures/site_confusion_*.svg` |
| Search-trajectory figures | `docs/figures/benchmark_s50_d20_w5_k3/` |
| Seeds | `data/seeds/energetic_seed_library.csv` |
| Property models | `models/*.joblib` |
| License | `LICENCE.md`, `docs/LICENSING.md` |

---

*Paper source. Ranking is 0.65 MAPE + 0.25 accessibility; edit size is recorded and unweighted. The training table is recorded reactions only. The family-head and site-head ablations are specified in §10 and have not been run.*
