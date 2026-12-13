# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 Ercüment Yılmaz

"""Recalculate the paper's numerical results from stored predictions in the adjacent SQLite database.

The default run uses only the Python standard library. `--intervals` runs a separate replay of the
archived bootstrap intervals and needs NumPy. Nothing is trained, refitted or re-split.
"""
import argparse
import csv
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import correlation, fmean, median, stdev

DATABASE = Path(__file__).resolve().with_name("benchmark.sqlite")
DESIGNS = {
    "S0": "S0_R_record", "S1": "S1_R_pair", "S4b": "S4b_I2_double_exact_fullret",
    "S5-50": "S5_C1e_protein_sequence_identity_50",
    "S6-85": "S6_C1f_peptide_indel_similarity_85", "S8": "S8_T_2019",
}
MODELS = {"XGBoost": "XGBoost_CPU", "B1": "B1_endpoint_mean",
          "B4": "B4_length_endpoint_linear", "B2": "B2_protein_mean",
          "B3": "B3_peptide_entity_mean"}
# Table 2a rows: display name -> (unit family, stored model name)
TABLE_2A = {"B0": ("core", "B0_global_mean"), "B1": ("core", "B1_endpoint_mean"),
            "B4": ("core", "B4_length_endpoint_linear"), "Ridge": ("core", "Ridge"),
            "M1": ("core", "M1_embedding_MLP"), "M2": ("core", "M2_chemistry_fusion_MLP"),
            "LightGBM": ("core", "LightGBM_CPU"), "CatBoost": ("replicate", "CatBoost_CPU_Plain"),
            "XGBoost": ("core", "XGBoost_CPU"), "Ensemble": ("core", "cross_representation_blend")}
SEEDS = (20260823, 20260824, 20260825)
PRIMARY_SEED = SEEDS[0]
COUNTS = Counter()


def check(value, expected, label, tolerance=1e-10, record_level=False):
    """Compare a recalculated value with its stored source; record_level marks per-record identity checks."""
    if not math.isclose(value, float(expected), rel_tol=0.0, abs_tol=tolerance):
        raise ValueError(f"{label}: calculated {value}, expected {expected}")
    COUNTS["record" if record_level else "result"] += 1


def stored_tolerance(text):
    """Half a unit in the last stored decimal place (values stored at reduced precision)."""
    digits = len(text.split(".")[1]) if "." in text else 0
    return max(0.5 * 10 ** -digits, 1e-12) + 1e-15


def display(value):
    text = f"{value:.3f}"
    return "0.000" if text == "-0.000" else text.replace("-", "\u2212")


def ranks(values):
    result = [0.0] * len(values)
    offset = 0
    for _, ties in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        indices = list(ties)
        rank = offset + (len(indices) + 1) / 2
        for i in indices:
            result[i] = rank
        offset += len(indices)
    return result


def rho(y, p):
    return correlation(ranks(y), ranks(p))


_cache = {}


def load(db, technique, run, model, family="core", seed=PRIMARY_SEED):
    key = (family, technique, run, model, seed)
    if key not in _cache:
        rows = db.execute("""
            SELECT p.record_id,p.target,p.prediction FROM units u
            JOIN predictions p USING(unit_id)
            WHERE (family,technique,run,model,seed)=(?,?,?,?,?)""", key)
        _cache[key] = {i: (float(y), float(p) if p else None) for i, y, p in rows}
        if not _cache[key]:
            raise ValueError(f"No stored predictions for {key}")
    return _cache[key]


def held_out(db, technique, run=0):
    return {r[0] for r in db.execute(
        "SELECT record_id FROM assignments WHERE technique=? AND run=? AND split='test'", (technique, run))}


def aggregate(ids, values, keys):
    grouped = defaultdict(list)
    for i in ids:
        grouped[keys[i]].append(values[i])
    return {k: (median(y for y, _ in pairs), fmean(p for _, p in pairs))
            for k, pairs in grouped.items()}


def mse(groups):
    return fmean((y - p) ** 2 for y, p in groups.values())


def verify_support(pred, held, targets):
    if pred.keys() != held:
        raise ValueError("Prediction IDs differ from the frozen test assignment")
    for i, (y, _) in pred.items():
        check(y, targets[i], f"Target for record {i}", 1e-12, record_level=True)


def skill(db, ctx, technique, run, pred):
    """B1-relative squared-error skill on the full held-out fold of one assignment."""
    keys, targets = ctx
    held = held_out(db, technique, run)
    verify_support(pred, held, targets)
    base = load(db, technique, run, MODELS["B1"])
    return 1 - mse(aggregate(held, pred, keys)) / mse(aggregate(held, base, keys))


# ---------------------------------------------------------------- 1-2. Table 2b, Tables S9 and S11, matched support, tree constraint
def primary(db, keys, targets):
    proteins = dict(db.execute("SELECT CAST(record_id AS integer),protein_id FROM benchmark"))
    prior = dict(db.execute("SELECT record_id,split FROM assignments WHERE technique=? AND run=0",
                            (DESIGNS["S1"],)))
    print("Table 2b   Groups   XGB RMSE    B1 RMSE    B4 RMSE    XGB rho")
    for design, technique in DESIGNS.items():
        held = {r[0] for r in db.execute("SELECT record_id FROM assignments WHERE technique=? AND run=0 AND split='test'", (technique,))}
        values = {name: load(db, technique, 0, model) for name, model in MODELS.items()}
        for pred in values.values():
            verify_support(pred, held, targets)
        expected = db.execute("SELECT * FROM published_development_overlap WHERE regime=?", (design,)).fetchone()
        counts = Counter(prior[i] for i in held)
        for split, col in [("train", "selection_train"), ("val", "selection_val"), ("test", "selection_test")]:
            check(counts[split], expected[col], f"Table S9 {design} {split} overlap")
        errors = {}
        for name in ("XGBoost", "B1", "B4"):
            g = aggregate(held, values[name], keys)
            y, p = zip(*g.values())
            err, rank = math.sqrt(mse(g)), rho(y, p)
            ref = db.execute("SELECT * FROM published_performance WHERE regime=? AND model=?", (design, name)).fetchone()
            for v, col in [(len(g), "n"), (err, "rmse"), (rank, "rho")]:
                check(v, ref[col], f"Table 2b {design} {name} {col}")
            errors[name] = err
            if name == "XGBoost":
                pooled = rank
                by_protein = defaultdict(dict)
                for i in held:
                    by_protein[proteins[i]][keys[i]] = g[keys[i]]
                within = []
                for groups in by_protein.values():
                    obs, est = zip(*groups.values())
                    if len(groups) >= 10 and len(set(obs)) > 1 and len(set(est)) > 1:
                        within.append(rho(obs, est))
                wr = db.execute("SELECT * FROM published_within_target WHERE regime=?", (design,)).fetchone()
                if len(within) < 3:
                    raise ValueError(f"Table S11 {design}: fewer than three qualifying proteins")
                check(len(within), wr["targets"], f"Table S11 {design} qualifying proteins")
                check(median(within), wr["median"], f"Table S11 {design} median within-protein rho")
        print(f"{design:<8} {len(g):>7} {errors['XGBoost']:>10.3f} {errors['B1']:>10.3f} {errors['B4']:>10.3f} {pooled:>10.3f}")
        for name in ("B2", "B3"):
            ids = {i for i in held if values[name][i][1] is not None}
            ref = db.execute("SELECT * FROM published_coverage WHERE regime=? AND baseline=?", (design, name)).fetchone()
            groups = aggregate(ids, values[name], keys)
            check(len(ids), ref["covered_records"], f"{design} {name} covered records")
            check(len(groups), ref["covered_groups"], f"{design} {name} covered groups")
            if len(groups) < 30:
                if ref["model_skill"] or ref["baseline_skill"]:
                    raise ValueError(f"{design} {name}: a score is stored for fewer than 30 covered groups, where it should be suppressed")
                continue
            denominator = mse(aggregate(ids, values["B1"], keys))
            scores = [1 - mse(aggregate(ids, values[k], keys)) / denominator for k in ("XGBoost", name)]
            check(scores[0], ref["model_skill"], f"{design} {name}-covered XGBoost skill")
            check(scores[1], ref["baseline_skill"], f"{design} {name}-covered {name} skill")
            if (design, name) == ("S5-50", "B3"):
                print(f"  B3-covered subset: {len(groups)}/{len(g)} groups, B3 skill {scores[1]:.3f}, XGBoost {scores[0]:.3f}")


def tree_contrasts(db, keys, targets):
    for design in ("S1", "S5-50"):
        technique = DESIGNS[design]
        deltas = []
        for run in range(5):
            baseline = load(db, technique, run, MODELS["B1"])
            held = {r[0] for r in db.execute("SELECT record_id FROM assignments WHERE technique=? AND run=? AND split='test'", (technique, run))}
            verify_support(baseline, held, targets)
            den = mse(aggregate(held, baseline, keys))
            ref = db.execute("SELECT * FROM published_interaction WHERE technique=? AND CAST(run AS integer)=?", (technique, run)).fetchone()
            scores = {}
            for model in ("full", "additive"):
                losses = []
                for seed in SEEDS:
                    pred = load(db, technique, run, model, "tree_constraint", seed)
                    verify_support(pred, held, targets)
                    losses.append(mse(aggregate(held, pred, keys)))
                scores[model] = 1 - fmean(losses) / den
                check(scores[model], ref[f"{model}_skill"], f"{design} run{run:02d} {model} XGBoost skill", 5e-7)
            delta = scores["full"] - scores["additive"]
            check(delta, ref["delta_full_minus_additive"], f"{design} run{run:02d} full minus additive skill", 5e-7)
            deltas.append(delta)
        print(f"{design} mean full minus additive skill across five assignments: {fmean(deltas):+.6f}")


# ---------------------------------------------------------------- 3. Table 2a (all ten rows)
def table_2a(db, ctx):
    shown = {r["Model"]: r for r in db.execute('SELECT * FROM "Table_2A"')}
    point = {}
    print("\nTable 2a   " + "".join(f"{d:>8}" for d in DESIGNS))
    for name, (family, model) in TABLE_2A.items():
        cells = []
        for design, technique in DESIGNS.items():
            s = skill(db, ctx, technique, 0, load(db, technique, 0, model, family, PRIMARY_SEED))
            ref = db.execute("SELECT skill FROM published_anchors WHERE regime=? AND model=?", (design, name)).fetchone()
            check(s, ref[0], f"Table 2a {design} {name}")
            if display(s) != shown[name][design]:
                raise ValueError(f"Table 2a {design} {name}: rounded value {display(s)} differs from displayed {shown[name][design]}")
            point[(design, name)] = s
            cells.append(display(s))
        print(f"{name:<10} " + "".join(f"{c:>8}" for c in cells))
    return point


# ---------------------------------------------------------------- 4. three training seeds, ensemble, ranking
def three_seeds(db, ctx, point):
    weights = {m: float(w) for m, w in db.execute("SELECT model, weight FROM ensemble_weights")}
    out = {}
    for design, technique in DESIGNS.items():
        per_seed = defaultdict(dict)
        for name, model in [("XGBoost", "XGBoost_CPU"), ("LightGBM", "LightGBM_CPU"),
                            ("M1", "M1_embedding_MLP"), ("M2", "M2_chemistry_fusion_MLP")]:
            for seed in SEEDS:
                family = "core" if seed == PRIMARY_SEED else "replicate"
                per_seed[name][seed] = load(db, technique, 0, model, family, seed)
        for seed in SEEDS:
            per_seed["CatBoost"][seed] = load(db, technique, 0, "CatBoost_CPU_Plain", "replicate", seed)
        ridge = load(db, technique, 0, "Ridge")
        for seed in SEEDS:
            x, m2 = per_seed["XGBoost"][seed], per_seed["M2"][seed]
            per_seed["Ensemble"][seed] = {i: (y, weights["XGBoost_CPU"] * x[i][1] + weights["M2_chemistry_fusion_MLP"] * m2[i][1]
                                              + weights["Ridge"] * ridge[i][1]) for i, (y, _) in x.items()}
        stored_blend = load(db, technique, 0, "cross_representation_blend")
        gap = max(abs(per_seed["Ensemble"][PRIMARY_SEED][i][1] - stored_blend[i][1]) for i in stored_blend)
        check(gap, 0.0, f"Ensemble {design} largest difference from the stored blend predictions", 1e-12)
        for name, preds in per_seed.items():
            scores = [skill(db, ctx, technique, 0, preds[s]) for s in SEEDS]
            mean3, sd3 = fmean(scores), stdev(scores)
            ref = db.execute("SELECT mean3, sd3 FROM published_anchors WHERE regime=? AND model=?", (design, name)).fetchone()
            check(mean3, ref["mean3"], f"Three-seed {design} {name} mean", stored_tolerance(ref["mean3"]))
            check(sd3, ref["sd3"], f"Three-seed {design} {name} SD", stored_tolerance(ref["sd3"]))
            out[(design, name)] = (mean3, sd3, scores)
    fitted = ["Ridge", "M1", "M2", "LightGBM", "CatBoost", "XGBoost", "Ensemble"]
    for r in db.execute("SELECT * FROM published_ranking"):
        if r["scope"] == "skill":
            board = sorted(((point[(r["regime"], m)], m) for m in fitted), reverse=True)
        else:
            board = sorted(((out[(r["regime"], m)][0], m) for m in fitted if (r["regime"], m) in out), reverse=True)
        (s1, m1), (s2, m2) = board[:2]
        if (m1, m2) != (r["first"], r["second"]):
            raise ValueError(f"Table S12 {r['regime']} {r['scope']}: leading predictors {m1}/{m2} differ from stored {r['first']}/{r['second']}")
        label = f"Table S12 {r['regime']} {r['scope']}"
        check(s1, r["first_score"], f"{label} first score", stored_tolerance(r["first_score"]))
        check(s2, r["second_score"], f"{label} second score", stored_tolerance(r["second_score"]))
        check(s1 - s2, r["margin"], f"{label} margin", stored_tolerance(r["first_score"]) + stored_tolerance(r["second_score"]))
    b4 = point[("S8", "B4")]
    below = [m for m in ("XGBoost", "LightGBM", "M1", "M2", "CatBoost", "Ensemble") if out[("S8", m)][0] < b4]
    print(f"\nS8 three-seed means: Ensemble {out[('S8', 'Ensemble')][0]:.3f}, M2 {out[('S8', 'M2')][0]:.3f}; "
          f"{len(below)} of 6 replicated predictors below B4 ({b4:.3f})")
    print("XGBoost seed SD:  " + ", ".join(f"{d} {out[(d, 'XGBoost')][1]:.3f}" for d in DESIGNS))
    return out


# ---------------------------------------------------------------- 5. assignments, thresholds, secondary designs
def repetitions(db, ctx):
    split_models = {"B0": "B0_global_mean", "B4": "B4_length_endpoint_linear", "Ridge": "Ridge",
                    "M1": "M1_embedding_MLP", "M2": "M2_chemistry_fusion_MLP", "LightGBM": "LightGBM_CPU",
                    "XGBoost": "XGBoost_CPU", "Ensemble": "cross_representation_blend"}
    sd = {}
    for design, technique in DESIGNS.items():
        if design == "S8":
            continue
        for name, model in split_models.items():
            scores = [skill(db, ctx, technique, run, load(db, technique, run, model)) for run in range(5)]
            ref = db.execute("SELECT * FROM published_anchors WHERE regime=? AND model=?", (design, name)).fetchone()
            for v, col in [(fmean(scores), "splitmean"), (stdev(scores), "splitsd"), (min(scores), "splitmin"), (max(scores), "splitmax")]:
                check(v, ref[col], f"Five-assignment {design} {name} {col}")
            sd[(design, name)] = (fmean(scores), stdev(scores), min(scores), max(scores))
        sd[(design, "B1")] = (0.0, 0.0, 0.0, 0.0)
    print("XGBoost split SD: " + ", ".join(f"{d} {sd[(d, 'XGBoost')][1]:.3f}" for d in DESIGNS if d != "S8"))
    series = defaultdict(list)
    for r in db.execute("SELECT * FROM published_threshold"):
        technique, run = r["technique"], int(r["run"])
        pred = load(db, technique, run, "XGBoost_CPU")
        keys = ctx[0]
        s = skill(db, ctx, technique, run, pred)
        check(s, r["b1_relative_skill_pair_mse"], f"{technique} run{run:02d} XGBoost skill")
        check(len(aggregate(held_out(db, technique, run), pred, keys)), r["b1_skill_pair_n"], f"{technique} run{run:02d} groups")
        series[technique.rsplit("_", 1)[1]].append(s)
    print("S6 threshold mean XGBoost skill: " + ", ".join(f"0.{t} {fmean(v):.3f}" for t, v in sorted(series.items(), reverse=True)))
    group_counts = {}
    for r in db.execute('SELECT * FROM "Table_S2" WHERE technique IN (?,?)', ("S8_T_2019", "S9_X_patent")):
        family, model = ("replicate", r["model_id"]) if r["model_id"] == "CatBoost_CPU_Plain" else ("core", r["model_id"])
        pred = load(db, r["technique"], 0, model, family)
        label = f"Table S2 {r['technique']} {r['model_id']}"
        check(skill(db, ctx, r["technique"], 0, pred), r["run00_primary_seed_point"], label)
        group_counts[r["technique"]] = len(aggregate(held_out(db, r["technique"]), pred, ctx[0]))
        check(group_counts[r["technique"]], r["run00_pair_endpoint_n"], f"{label} groups")
    s9 = {r["model_id"]: float(r["run00_primary_seed_point"]) for r in db.execute('SELECT * FROM "Table_S2" WHERE technique=?', ("S9_X_patent",))}
    print(f"S9 patent source ({group_counts['S9_X_patent']:,} groups): B4 {s9['B4_length_endpoint_linear']:.3f}, ensemble {s9['cross_representation_blend']:.3f}, XGBoost {s9['XGBoost_CPU']:.3f}")
    for r in db.execute("SELECT * FROM published_s7_secondary"):
        scores = [skill(db, ctx, r["technique"], run, load(db, r["technique"], run, r["model_id"])) for run in range(5)]
        for v, col in [(fmean(scores), "split_mean"), (stdev(scores), "split_sd"), (min(scores), "split_min"),
                       (max(scores), "split_max"), (scores[0], "run00_primary_seed_skill")]:
            check(v, r[col], f"{r['technique']} {r['model_id']} {col}")
    return sd


# ---------------------------------------------------------------- 5b. machine-readable Tables S1 and S3
NAME = {m: n for n, (_, m) in TABLE_2A.items()}
NAME.update({"B2_protein_mean": "B2", "B3_peptide_entity_mean": "B3"})


def supplementary_tables(db, ctx, point, seeds, splits):
    label = {v: k for k, v in DESIGNS.items()}
    label["S9_X_patent"] = "S9"
    for r in db.execute('SELECT * FROM "Table_S1"'):
        design, name = label[r["technique"]], NAME[r["model_id"]]
        family = "replicate" if name == "CatBoost" else "core"
        s = point.get((design, name))
        if s is None:
            s = skill(db, ctx, r["technique"], 0, load(db, r["technique"], 0, r["model_id"], family))
        check(s, r["run00_primary_seed_point"], f"Table S1 {design} {name} point", stored_tolerance(r["run00_primary_seed_point"]))
        if r["five_split_mean"]:
            for v, col in zip(splits[(design, name)], ("five_split_mean", "five_split_sd_ddof1", "five_split_min", "five_split_max")):
                check(v, r[col], f"Table S1 {design} {name} {col}", stored_tolerance(r[col]))
        if r["three_seed_mean"]:
            check(seeds[(design, name)][0], r["three_seed_mean"], f"Table S1 {design} {name} three-seed mean", stored_tolerance(r["three_seed_mean"]))
            check(seeds[(design, name)][1], r["three_seed_sd_ddof1"], f"Table S1 {design} {name} three-seed SD", stored_tolerance(r["three_seed_sd_ddof1"]))
    keys, targets = ctx
    below_b3 = []
    for r in db.execute('SELECT * FROM "Table_S3"'):
        technique, name = r["technique"], NAME[r["model_id"]]
        held = held_out(db, technique)
        reference = load(db, technique, 0, r["baseline_model_id"])
        covered = {i for i in held if reference[i][1] is not None}
        family = "replicate" if name == "CatBoost" else "core"
        pred = load(db, technique, 0, r["model_id"], family)
        groups = aggregate(covered, reference, keys)
        label = f"Table S3 {r['ledger_row_id']}"
        check(len(covered), r["n_covered_records"], f"{label} covered records", 0)
        check(len(groups), r["n_covered_pairs"], f"{label} covered groups", 0)
        if r["suppressed"] == "True" or not r["model_b1_skill"]:
            if len(groups) >= 30 and all(pred[i][1] is not None for i in covered):
                raise ValueError(f"{label}: no score is stored although {len(groups)} covered groups have predictions")
            continue
        base = mse(aggregate(covered, load(db, technique, 0, MODELS["B1"]), keys))
        m, b = mse(aggregate(covered, pred, keys)), mse(groups)
        check(1 - m / base, r["model_b1_skill"], f"{label} model skill")
        check(1 - b / base, r["baseline_b1_skill"], f"{label} reference skill")
        check(math.sqrt(m), r["model_rmse"], f"{label} model RMSE")
        check(math.sqrt(b), r["baseline_rmse"], f"{label} reference RMSE")
        if (technique, r["baseline_model_id"]) == (DESIGNS["S5-50"], "B3_peptide_entity_mean") and name in (
                "Ridge", "M1", "M2", "LightGBM", "CatBoost", "XGBoost", "Ensemble"):
            below_b3.append((name, 1 - m / base < 1 - b / base, 1 - m / base))
    cat = next(s for n, _, s in below_b3 if n == "CatBoost")
    lgb = next(s for n, _, s in below_b3 if n == "LightGBM")
    print(f"S5-50 B3-covered groups: {sum(f for _, f, _ in below_b3)}/{len(below_b3)} fitted predictors below B3 "
          f"(CatBoost {cat:.3f}, LightGBM {lgb:.3f})")


# ---------------------------------------------------------------- 6. inherited (fixed) versus early-stopped budgets
def capacity(db, ctx):
    rows = list(db.execute("SELECT * FROM published_stopping"))
    for r in rows:
        technique, model = r["technique"], r["model_id"]
        early = skill(db, ctx, technique, 0, load(db, technique, 0, model))
        fixed = skill(db, ctx, technique, 0, load(db, technique, 0, model, "fixed_capacity"))
        label = f"Capacity {technique} {model}"
        check(early, r["earlystop_skill"], f"{label} early-stopped skill")
        check(fixed, r["hardfrozen_skill"], f"{label} fixed-budget skill")
        check(early - fixed, r["skill_earlystop_minus_hardfrozen"], f"{label} difference")
    s4b = {r["model_id"]: r for r in rows if r["technique"] == DESIGNS["S4b"]}
    m1, m2 = s4b["M1_embedding_MLP"], s4b["M2_chemistry_fusion_MLP"]
    print(f"\nCapacity, S4b: M1 {float(m1['hardfrozen_skill']):+.4f} fixed -> {float(m1['earlystop_skill']):+.4f} early; "
          f"M2 {float(m2['hardfrozen_skill']):+.4f} -> {float(m2['earlystop_skill']):+.4f} ({len(rows)} comparisons)")


# ---------------------------------------------------------------- 7. mixing of full and additive M2 predictions
def mixing(db, ctx):
    keys, targets = ctx
    files = {(r["context"], r["seed"]): r for r in db.execute("SELECT * FROM mixing_files")}
    columns = files[("S1", PRIMARY_SEED)]["columns"].split(",")
    data = {}
    for (context, seed), f in files.items():
        rows = list(db.execute("SELECT * FROM mixing_predictions WHERE file_id=?", (f["file_id"],)))
        held = held_out(db, f["technique"], 0)
        if {r["record_id"] for r in rows} != held:
            raise ValueError("Mixing predictions differ from the frozen test assignment")
        core_b1 = load(db, f["technique"], 0, MODELS["B1"])
        for r in rows:
            where = f"record {r['record_id']} in mixing file {f['file_id']}"
            check(float(r["target"]), targets[r["record_id"]], f"Target for {where}", 1e-12, record_level=True)
            check(float(r["B1"]), core_b1[r["record_id"]][1], f"B1 prediction for {where}", 1e-12, record_level=True)
        data[(context, seed)] = {c: {r["record_id"]: (float(r["target"]), float(r[c])) for r in rows} for c in columns if c != "target"}
    cache = {}

    def mix_skill(context, seed, column, endpoint):
        key = (context, seed, column, endpoint)
        if key not in cache:
            table = data[(context, seed)]
            ids = [i for i in table["B1"] if endpoint == "ALL" or keys[i][1] == endpoint]
            cache[key] = 1 - mse(aggregate(ids, table[column], keys)) / mse(aggregate(ids, table["B1"], keys))
        return cache[key]

    def name(model, l2):
        if model in ("half_blend", "global_oof_constant", "endpoint_constant", "full", "additive"):
            return model
        return f"{model}__L2_{format(float(l2), 'g').replace('.', 'p')}"

    rows = list(db.execute("SELECT * FROM published_mixing"))
    generic = defaultdict(list)  # Table S5: generic gate versus the three simpler controls
    for r in rows:
        diffs = [mix_skill(r["label"], s, name(r["first"], r["l2"]), r["endpoint"])
                 - mix_skill(r["label"], s, name(r["second"], r["l2"]), r["endpoint"]) for s in SEEDS]
        for v, col in zip(diffs + [fmean(diffs), stdev(diffs)],
                          ["pilot_seed20260823", "confirm_seed20260824", "confirm_seed20260825", "three_seed_mean", "three_seed_sample_sd"]):
            check(v, r[col], f"Mixing {r['ledger_row_id']} {col}")
        check(sum(d > 0 for d in diffs), r["positive_count"], f"Mixing {r['ledger_row_id']} positive seeds")
        check(sum(d < 0 for d in diffs), r["negative_count"], f"Mixing {r['ledger_row_id']} negative seeds")
        if r["first"] == "generic" and r["second"] in ("half_blend", "global_oof_constant", "endpoint_constant"):
            generic[(r["label"], r["endpoint"])].append(diffs)
    for t in db.execute('SELECT * FROM "Table_S5"'):
        cells = generic[(t["Context"], t["Endpoint"].replace("pooled ", ""))]
        means = [fmean(d) for d in cells]
        label = f"Table S5 {t['Context']} {t['Endpoint']}"
        check(len(cells), 12, f"{label} contrast count", 0)
        check(sum(m > 0 for m in means), t["Positive mean"], f"{label} positive means", 0)
        check(sum(all(v > 0 for v in d) for d in cells), t["Positive in all seeds"], f"{label} positive in all seeds", 0)
        for v, col in [(max(means), "Largest mean"), (min(means), "Smallest mean")]:
            text = t[col].replace("\u2212", "-")
            check(v, text, f"{label} {col.lower()}", stored_tolerance(text))
    pooled = {c: generic[(c, "ALL")] for c in ("S1", "S5-50")}
    p2 = {(r["label"], r["model"]): r for r in db.execute("SELECT * FROM published_p2_summary")}
    for context, technique in (("S1", DESIGNS["S1"]), ("S5-50", DESIGNS["S5-50"])):
        for label, column in (("M2_full", "full"), ("M2_additive", "additive"), ("M2_half_blend", "half_blend")):
            scores = [mix_skill(context, s, column, "ALL") for s in SEEDS]
            check(fmean(scores), p2[(context, label)]["skill_mean"], f"Archived three-seed summary {context} {label} mean")
            check(stdev(scores), p2[(context, label)]["skill_seed_sd"], f"Archived three-seed summary {context} {label} SD")
        additive = [skill(db, ctx, technique, 0, load(db, technique, 0, "additive", "tree_constraint", s)) for s in SEEDS]
        check(fmean(additive), p2[(context, "XGBoost_additive")]["skill_mean"], f"Archived three-seed summary {context} XGBoost_additive mean")
        full = [skill(db, ctx, technique, 0, load(db, technique, 0, "full", "tree_constraint", s)) for s in SEEDS]
        # The archived summary's XGBoost (full) row agrees with the distributed full-model files only to about 1e-9.
        check(fmean(full), p2[(context, "XGBoost")]["skill_mean"], f"Archived three-seed summary {context} XGBoost full mean", 5e-9)
        nets = [mix_skill(context, s, "full", "ALL") - mix_skill(context, s, "additive", "ALL") for s in SEEDS]
        half = [mix_skill(context, s, "half_blend", "ALL") - mix_skill(context, s, "full", "ALL") for s in SEEDS]
        gate = pooled[context]
        print(f"{context}: M2 full minus additive {fmean(nets):+.3f} ({sum(v > 0 for v in nets)}/{len(SEEDS)} seeds), "
              f"half blend minus full {fmean(half):+.3f} ({sum(v > 0 for v in half)}/{len(SEEDS)}); generic gate vs controls, pooled: "
              f"{sum(fmean(d) > 0 for d in gate)}/{len(gate)} positive means, largest {max(fmean(d) for d in gate):+.5f}")
    expected_cells = {(design, comparator, l2)
                      for design in ("S1", "S5-50")
                      for comparator in ("half_blend", "global_oof_constant")
                      for l2 in ("0", "0.01", "0.1", "1")}
    post_hoc = list(db.execute('SELECT * FROM "Table_S5B" ORDER BY row_id'))
    observed_cells = {(r["design"], r["comparator"], r["l2"]) for r in post_hoc}
    if len(post_hoc) != len(expected_cells) or observed_cells != expected_cells:
        raise ValueError("Table S5B must contain each design, comparator and L2 penalty once")
    wins = defaultdict(int)
    for r in post_hoc:
        d, comparator, l2 = r["design"], r["comparator"], r["l2"]
        if r["analysis_stage"] != "post_hoc_outside_declared_grid":
            raise ValueError(f"Table S5B {r['row_id']}: missing post hoc designation")
        diffs = [mix_skill(d, s, name("support", l2), "ALL")
                 - mix_skill(d, s, comparator, "ALL") for s in SEEDS]
        label = f"Table S5B {r['row_id']} ({d}, {comparator}, L2={l2})"
        for s, delta in zip(SEEDS, diffs, strict=True):
            check(delta, r[f"seed_{s}"], f"{label}, seed {s}")
        mean = fmean(diffs)
        check(mean, r["mean_delta"], f"{label}, mean difference")
        check(sum(delta > 0 for delta in diffs), r["positive_seeds"], f"{label}, positive seeds", 0)
        wins[(d, comparator)] += int(mean > 0)
        print(f"{label}: mean difference {mean:+.8f}")
    for d in ("S1", "S5-50"):
        print(f"Table S5B {d}: positive means, equal-weight {wins[(d, 'half_blend')]}/4, "
              f"global fixed weight {wins[(d, 'global_oof_constant')]}/4")

    print(f"Mixing summaries reproduced: {len(rows)} (no gate or weight was refitted)")
    return mix_skill


# ---------------------------------------------------------------- 7b. Tables S4 and S6 (display cells)
def macro_skill(db, ctx, technique, pred):
    """Unweighted mean of endpoint-specific skills (equation S2); each endpoint needs at least 30 groups."""
    keys, targets = ctx
    held = held_out(db, technique)
    verify_support(pred, held, targets)
    base = load(db, technique, 0, MODELS["B1"])
    values = []
    for endpoint in ("KD", "IC50", "KI"):
        ids = [i for i in held if keys[i][1] == endpoint]
        g, b = aggregate(ids, pred, keys), aggregate(ids, base, keys)
        if len(g) < 30:
            return None
        values.append(1 - sum((y - p) ** 2 for y, p in g.values()) / sum((y - p) ** 2 for y, p in b.values()))
    return fmean(values)


def context_tables(db, ctx, seeds, mix_skill):
    def parse(cell):
        mean, sd = cell.replace("\u2212", "-").split(" \u00b1 ")
        return mean, sd

    def compare(value, cell, label):
        check(value, cell, label, stored_tolerance(cell))

    rows = {}
    for context in ("S1", "S5-50"):
        technique = DESIGNS[context]
        tree = {m: [skill(db, ctx, technique, 0, load(db, technique, 0, m, "tree_constraint", s)) for s in SEEDS] for m in ("full", "additive")}
        m2 = {m: [mix_skill(context, s, m, "ALL") for s in SEEDS] for m in ("full", "additive", "half_blend")}
        rows[context] = {"XGBoost full": tree["full"], "XGBoost additive": tree["additive"], "M2 full": m2["full"],
                         "M2 additive": m2["additive"], "M2 half blend": m2["half_blend"], "Ensemble": seeds[(context, "Ensemble")][2]}
        additive_point = load(db, technique, 0, "additive", "tree_constraint")
        blend = load(db, technique, 0, "cross_representation_blend")
        for r in db.execute('SELECT * FROM "Table_S6" WHERE Context=?', (context,)):
            if r["Reference"] == "XGBoost additive":
                scores, pred = tree["additive"], additive_point
            else:
                scores, pred = seeds[(context, "Ensemble")][2], blend
            mean, sd = parse(r["Earlier three-seed mean ± SD"])
            label = f"Table S6 {context} {r['Reference']}"
            compare(fmean(scores), mean, f"{label} three-seed mean")
            compare(stdev(scores), sd, f"{label} three-seed SD")
            compare(skill(db, ctx, technique, 0, pred), r["Primary point"].replace("\u2212", "-"), f"{label} primary point")
            compare(macro_skill(db, ctx, technique, pred), r["Endpoint macro"].replace("\u2212", "-"), f"{label} endpoint macro")
    p2 = {(r["label"], r["model"]): r for r in db.execute("SELECT * FROM published_p2_summary")}
    for r in db.execute('SELECT * FROM "Table_S4"'):
        for context, column in (("S1", "S1 mean ± seed SD"), ("S5-50", "S5-50 mean ± seed SD")):
            mean, sd = parse(r[column])
            if r["Model"] in ("Random Forest", "ExtraTrees"):
                # The RF/ET prediction files are unavailable; the displayed values are checked against the archived summary.
                ref = p2[(context, "RF" if r["Model"] == "Random Forest" else "ET")]
                compare(float(ref["skill_mean"]), mean, f"Table S4 {r['Model']} {context} archived summary mean")
                compare(float(ref["skill_seed_sd"]), sd, f"Table S4 {r['Model']} {context} archived summary SD")
                continue
            scores = rows[context][r["Model"]]
            compare(fmean(scores), mean, f"Table S4 {r['Model']} {context} mean")
            compare(stdev(scores), sd, f"Table S4 {r['Model']} {context} SD")
    print("Tables S4 and S6: recalculated cells match; RF/ET rows agree with the archived summary (predictions unavailable)")


# ---------------------------------------------------------------- 8. archived bootstrap intervals (NumPy)
def intervals(db, ctx):
    try:
        import numpy as np
    except ImportError:
        sys.exit("--intervals needs NumPy (pip install numpy). The default run needs only Python.")
    keys, targets = ctx

    def sorted_losses(technique, run, pred, base):
        held = held_out(db, technique, run)
        verify_support(pred, held, targets)
        g, b = aggregate(held, pred, keys), aggregate(held, base, keys)
        order = sorted(g)
        return order, np.array([(g[k][0] - g[k][1]) ** 2 for k in order]), np.array([(b[k][0] - b[k][1]) ** 2 for k in order])

    stored = list(db.execute("SELECT * FROM published_bootstrap"))
    resamples = ", ".join(f"{n:,}" for n in sorted({int(r["n_resamples"]) for r in stored}))
    print(f"\nPrimary XGBoost conditional 95% intervals (replay of {resamples} paired group resamples)")
    for r in stored:
        technique = r["technique"]
        _, m, d = sorted_losses(technique, 0, load(db, technique, 0, "XGBoost_CPU"), load(db, technique, 0, MODELS["B1"]))
        check(len(m), r["n_groups"], f"Interval {technique} group count")
        rng = np.random.default_rng(int(r["seed"]))
        draws, skipped = [], 0
        for _ in range(int(r["n_resamples"])):
            ix = rng.integers(0, len(m), len(m))
            den = d[ix].mean()
            if den <= 0:
                skipped += 1
                continue
            draws.append(1 - m[ix].mean() / den)
        check(skipped, r["n_degenerate_resamples_skipped"], f"Interval {technique} skipped resamples")
        lo, hi = np.percentile(draws, [2.5, 97.5])
        check(lo, r["ci_low"], f"Interval {technique} low", 5e-11)
        check(hi, r["ci_high"], f"Interval {technique} high", 5e-11)
        design = next(k for k, v in DESIGNS.items() if v == technique)
        anchor = db.execute("SELECT ci_lo, ci_hi FROM published_anchors WHERE regime=? AND model='XGBoost'", (design,)).fetchone()
        check(lo, anchor[0], f"Interval {technique} low (published_anchors)", 5e-11)
        check(hi, anchor[1], f"Interval {technique} high (published_anchors)", 5e-11)
        full = db.execute('SELECT ci_low, ci_high FROM "Table_S1" WHERE technique=? AND model_id=?', (technique, "XGBoost_CPU")).fetchone()
        check(lo, full[0], f"Interval {technique} low (Table S1, full precision)", 1e-15)
        check(hi, full[1], f"Interval {technique} high (Table S1, full precision)", 1e-15)
        print(f"  {design:<6} [{lo:.3f}, {hi:.3f}]")
    proteins = dict(db.execute("SELECT CAST(record_id AS integer), protein_id FROM benchmark"))
    group_protein = {keys[i]: proteins[i] for i in keys}
    print("Full minus additive XGBoost, exact-protein cluster intervals (replay)")
    cluster_intervals = 0
    for index, design in enumerate(("S1", "S5-50")):
        technique = DESIGNS[design]
        for run in range(5):
            base = load(db, technique, run, MODELS["B1"])
            losses = {}
            for model in ("full", "additive"):
                per_seed = [sorted_losses(technique, run, load(db, technique, run, model, "tree_constraint", s), base) for s in SEEDS]
                order, d = per_seed[0][0], per_seed[0][2]
                losses[model] = np.mean([p[1] for p in per_seed], axis=0)
            cluster, inverse = np.unique(np.array([group_protein[k] for k in order]), return_inverse=True)
            totals = np.zeros((len(cluster), 3))
            np.add.at(totals, inverse, np.column_stack((d, losses["full"], losses["additive"])))
            rng = np.random.Generator(np.random.PCG64(20260910 + index * 10000 + run))
            draws = []
            for _ in range(50):
                sums = rng.multinomial(len(cluster), np.full(len(cluster), 1 / len(cluster)), size=200) @ totals
                draws.extend((sums[:, 2] - sums[:, 1]) / sums[:, 0])
            lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
            ref = db.execute("SELECT ci_low, ci_high FROM published_interaction WHERE technique=? AND CAST(run AS integer)=?", (technique, run)).fetchone()
            check(lo, ref[0], f"Cluster interval {design} run{run:02d} low", 1e-12)
            check(hi, ref[1], f"Cluster interval {design} run{run:02d} high", 1e-12)
            cluster_intervals += 1
            print(f"  {design}/run{run:02d} [{lo:+.4f}, {hi:+.4f}]  clusters {len(cluster)}")
    print(f"PASS: {len(stored)} primary and {cluster_intervals} cluster intervals match the archived bounds "
          "(draws regenerated from the archived seeds; the original draws were not archived).")


def run(args, parser):
    with sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        if args.list:
            print("\n".join(names))
            return
        if args.export:
            if args.export not in names:
                parser.error(f"unknown table {args.export!r}; use --list to see the table names")
            rows = db.execute('SELECT * FROM "' + args.export.replace('"', '""') + '"')
            writer = csv.writer(sys.stdout)
            writer.writerow([c[0] for c in rows.description])
            writer.writerows(rows)
            return
        keys, targets = {}, {}
        for i, pair, endpoint, y in db.execute("SELECT record_id,chem_pair_id,endpoint,target FROM benchmark"):
            keys[int(i)] = (pair, endpoint)
            targets[int(i)] = float(y)
        check(len(keys), 20357, "Benchmark size")
        ctx = (keys, targets)
        if args.intervals:
            intervals(db, ctx)
            return
        primary(db, keys, targets)
        tree_contrasts(db, keys, targets)
        point = table_2a(db, ctx)
        seeds = three_seeds(db, ctx, point)
        splits = repetitions(db, ctx)
        supplementary_tables(db, ctx, point, seeds, splits)
        capacity(db, ctx)
        mix_skill = mixing(db, ctx)
        context_tables(db, ctx, seeds, mix_skill)
        print(f"PASS: {COUNTS['result']} result comparisons with stored sources; "
              f"{COUNTS['record']} record-level target and identity checks. "
              "Run with --intervals (NumPy) for the bootstrap bounds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List the database tables")
    parser.add_argument("--export", metavar="TABLE", help="Write a named table to standard output as CSV")
    parser.add_argument("--intervals", action="store_true", help="Replay the archived bootstrap intervals instead of the default checks (needs NumPy)")
    args = parser.parse_args()
    if not DATABASE.is_file():
        sys.exit(f"{DATABASE.name} was not found next to {Path(__file__).name}. Unzip all three files into the same folder.")
    try:
        run(args, parser)
    except ValueError as error:
        sys.exit(f"FAIL: {error}\nA stored value was not reproduced. Re-extract the three files from the original ZIP and run again.")


if __name__ == "__main__":
    main()
