"""Allow-list conversion from authorized local 20261224 organizer exports."""

from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
from .storage import digest, write, manifest
from . import _frozen as raw


def pseudonyms(x, seed):
    unique, idx = np.unique(x, return_inverse=True)
    return np.random.default_rng(seed).permutation(len(unique))[idx.ravel()].astype("int32")


def stamp(root, name):
    (root / "version.json").write_text(
        json.dumps({"version": "0.2.0rc1", "component": name}, indent=2), encoding="utf8"
    )
    manifest(root)


def build(source, output, component="core", *, reconstruction=None):
    if component not in ("core", "urban", "local", "uk", "australia", "cases"):
        raise ValueError(component)
    if not __debug__:
        raise RuntimeError("Assertions required")
    if component == "urban" and not reconstruction:
        raise ValueError("pass a verified E reconstruction directory")
    path = Path(source).resolve(strict=True)
    dest = Path(output).resolve()
    if dest.is_relative_to(path):
        raise ValueError("use a new path outside the source")
    dest.mkdir(parents=True, exist_ok=False)
    raw.ROOT = path
    core = component == "core"
    local = component == "local"

    def put(name, **kw):
        write(dest, name, **kw)

    def table(k):
        return pd.DataFrame(raw.table(k))

    base = "private_eval/"
    if core:
        for hz, n in [(10000, "10k"), (1000000, "1m")]:
            x = np.load(raw.file("inputs/Q1/current" + n + ".npy"), allow_pickle=False)
            put("q1_" + n, current=x)
        t = table(base + "Q1/index.csv")
        pred = table(base + "Q1/baselines/cal_predictions.csv")
        lookup = {(r.unit, r.cycle): int(float(r.platt_default)) for r in pred.itertuples()}
        put(
            "q1_truth",
            unit=pseudonyms(t.unit, 903),
            y=t.y.astype(int),
            state=t.state,
            alarm=[lookup.get((r.unit, r.cycle), -1) for r in t.itertuples()],
        )
        q = table(base + "Q1/folds.csv")
        put(
            "q1_splits",
            fold=q.fold.astype(int),
            role=q.role,
            position=q.position.astype(int),
            row=q.row.astype(int),
        )
    if core or component == "uk":
        a = table(base + "Q2/manifest.csv")
        s = table(base + "Q2/groups.csv")
        mask = (a.split == "UK_DALE").to_numpy()
        if core:
            mask = np.ones(len(a), dtype=bool)
        row = np.flatnonzero(mask)
        x, week, _ = raw.appliance()
        # Codes are used only for within-household aggregation and folds.
        group = pseudonyms(a.h.astype(int), 1319)
        put("q2_inputs", row=row, watts=x[row], week_seconds=week[row])
        mix = np.full(len(a), np.nan)
        mix[a.split != "source"] = table(base + "Q2/baselines/scores.csv").Mix.astype(float)
        flags = {
            k: (s[k].to_numpy() == "True")[row]
            for k in ["orig", "extra_all", "new", "new_pair", "orig_new", "no16"]
        }
        put(
            "q2_truth",
            row=row,
            h=group[row],
            y=a.y.to_numpy(int)[row],
            split=a.split.to_numpy()[row],
            dev_fold=s.dev_fold.to_numpy(int)[row],
            Mix=mix[row],
            **flags,
        )
        link = table(base + "Q6/appliance/join.csv")
        ref = table(base + "Q6/appliance/index.csv")
        m = table(base + "Q6/appliance/mix.csv")
        r = link.row.to_numpy(int)
        idx = np.flatnonzero(mask[r])
        assert (a.y.to_numpy()[r] == ref.y.to_numpy()).all() and (
            a.h.to_numpy()[r] == ref.h.to_numpy()
        ).all()
        put(
            "q6a_truth",
            uid=idx,
            row=r[idx],
            main=link.main.to_numpy()[idx] == "True",
            long_ok=ref.long_ok.to_numpy(int)[idx],
            **{k: m[k].to_numpy(float)[idx] for k in ("gain", "p0", "p1")},
        )
        put("q6a_later", uid=idx, watts=raw.npz("on_request/Q6/appliance/suffix.npz")["x"][idx])
    if core or local or component == "australia":
        areas = ["DE", "PTgrid", "PTnew"] if core else ["fit", "tune", "confirm"]
        for k, r in enumerate(areas):
            v, t = raw.pv(r)
            home, y, ref = raw.pvref(r)
            put("q3_" + r, x=v["x"], slot=t["slot"])
            put("day_" + r, net=v["seq"])
            if r == "DE":
                fold = t["fold"]
            elif r == "PTgrid":
                fold = np.searchsorted(np.unique(home), home) % 2
            else:
                fold = np.full(len(home), -1)
            codes = pseudonyms(home, 381 + k) + 1000 * k
            kw = {}
            if r == "DE":
                kw.update(lower=ref["lower"], charging=ref["charging"])
                opt = raw.npz("on_request/Q6/DE/optional.npz")
                put("q6_de_query", fine=opt["fine"], plug=opt["plug"])
                pred = np.load(raw.file(base + "Q3/DE/baselines/lgb_fine.npy"))
            elif r == "confirm":
                pred = raw.npz(base + "Q3/baselines/fixed_predictions.npz")["Tload32"]
            elif r == "PTgrid":
                pred = raw.npz(base + "Q3/baselines/PTgrid_here.npz")["TCN_here"]
            elif r == "PTnew":
                pred = raw.npz(base + "Q3/baselines/PTnew_pred.npz")["TCN"]
            else:
                pred = None
            if pred is not None:
                kw.update(reference=pred)
            put("q3_truth_" + r, h=codes, fold=fold, target=y, **kw)
            if r == "tune":
                ref = raw.npz(base + "Q3/AU/tune_pairs.npz")
            for name in ["close", "visible", "scaled", "charge", "pv"]:
                if name in ref and ref[name].ndim == 2:
                    first, last = ref[name]
                    put("pairs_" + r + "_" + name, hi=first, lo=last)
        scores = raw.table("metadata/freeze/清单/Q6_光伏评分核对.csv")
        for view in ["DE", "DE_query", "PT_local", "PT_transfer"] if core else ["AU"]:
            for lag in [1, 2] if view == "DE_query" else [3]:
                ev = raw.pv_events(view, lag)[2]
                keys = [
                    r["mode"] + "_" + r["method"]
                    for r in scores
                    if r["view"].split("/")[-1] == view and int(r["late"]) == lag
                ]
                put("q6p_" + view + str(lag), **{k: ev[k] for k in ["p0", "p1"] + keys})
    if core or local or component in ("urban", "cases"):
        static = dest / "networks"
        static.mkdir()

        def copy(file, name):
            shutil.copyfile(raw.file(file), static / name)

        urban = component == "urban"
        lines = "AB" if core else ("E" if urban else "CD")
        zones = table("inputs/Q4/zones_" + ("ABE" if core or urban else "CD") + ".csv")
        zones[zones.grid.isin(list(lines))].to_csv(static / "zones.csv", index=False)
        for line in lines:
            copy("inputs/Q4/" + line + "/network.json", "Q4_" + line + ".json")
            if line == "E":
                folder = Path(reconstruction)
                old = table(base + "Q4/E/q4_pred.csv")
                expected = json.loads(Path(__file__).with_name("E-hashes.json").read_text())
                if any(digest(folder / f) != sha for f, sha in expected.items()):
                    raise ValueError("unknown reconstruction version")
            for split in ["fit", "val", "out"]:
                prefix = "q4_" + split
                if line == "E":
                    v = np.load(folder / (prefix + "_x.npy"))
                    y = pd.read_csv(folder / (prefix + "_key.csv"))
                    if split == "out":
                        assert np.array_equal(
                            old[["id", "label", "block"]].to_numpy(int),
                            y[["id", "label", "block"]].values,
                        )
                else:
                    v = raw.grid(4, line, split)[0]
                    y = table(base + "Q4/" + line + "/" + prefix + "_key.csv")
                put("q4_" + line + "_" + split, re=v.real, im=v.imag)
                more = {}
                if split == "out":
                    if line == "E":
                        more["archived_plus"] = old.plus.to_numpy(int)
                    pred = (
                        old if line == "E" else table(base + f"Q4/{line}/baselines/q4_to{line}.csv")
                    )
                    more["Blend"] = pred.Blend.to_numpy(int)
                put(
                    "q4_truth_" + line + "_" + split,
                    zone=y.label.to_numpy(int),
                    block=y.block.to_numpy(int),
                    **more,
                )
        if core or urban:
            for line in "AB" if core else "EF":
                copy("inputs/Q5/" + line + "_grid.csv", "Q5_" + line + ".csv")
                for split in ["train", "dev", "test", "coil"]:
                    v, rows, _ = raw.grid(5, line, split)
                    obs = pd.DataFrame(rows)
                    ids = obs.id.to_numpy()
                    q = (
                        table(
                            base
                            + "Q5/"
                            + ("answers/" if split in ("test", "coil") else "")
                            + split
                            + ".csv"
                        )
                        .set_index("id")
                        .loc[ids]
                    )
                    put(
                        "q5_" + line + "_" + split,
                        id=ids,
                        re=v.real,
                        im=v.imag,
                        node1=obs.node1.to_numpy(int),
                        f1=obs.f1.to_numpy(float),
                    )
                    kw = {}
                    if split in ("test", "coil"):
                        submit = (
                            table(base + "Q5/baselines/strong_" + split + ".csv")
                            .set_index("id")
                            .loc[ids]
                        )
                        kw = {
                            k: submit[k].to_numpy()
                            for k in ("continue_search", "node_hat", "f_hat")
                        }
                    put(
                        "q5_truth_" + line + "_" + split,
                        id=ids,
                        distinct=q.distinct.to_numpy(int),
                        node2=q.node2.to_numpy(int),
                        f2=q.f2.to_numpy(float),
                        **kw,
                    )
    if core or component == "urban":
        # These are data exports. Solver configurations ship with the reviewed release.
        (dest / "BUILD.txt").write_text(
            "Observation export only. For simulation use the matching release topology tables.",
            encoding="utf8",
        )
    validation_tables(source, dest, component, reconstruction)
    stamp(dest, component)
    return str(dest)


def validation_tables(source, dest, component, reconstruction=None):
    """External checks only. These tables are never read by the model API."""
    raw.ROOT = Path(source).resolve(strict=True)
    dest = Path(dest)
    if component == "australia":
        for tag in ["fit", "tune", "confirm"]:
            r = raw.pv(tag)[1] if tag != "confirm" else raw.npz("private_eval/Q3/AU/reference.npz")
            write(dest, "check_q3_" + tag, pv=r["pv"])
    if component == "core":
        for tag in ["PTgrid", "PTnew"]:
            vals = raw.table("private_eval/Q3/PT/" + tag + "/reference.csv")
            write(dest, "check_q3_" + tag, pv=raw.col(vals, "pv"))
        de = raw.npz("validation/DE/extended.npz")["x"]
        half = np.load(raw.file("private_eval/Q3/DE/baselines/lgb_half.npy"), allow_pickle=False)
        write(dest, "check_q3_DE", extended=de[:, 48:], half=half)
        q = pd.DataFrame(raw.table("private_eval/Q1/评分依据.csv")).astype(float).sort_values("row")
        if not np.array_equal(q.row, np.arange(3250)):
            raise ValueError("bad Q1 reference")
        write(
            dest,
            "check_q1",
            reason=[r["reason"] for r in raw.table("private_eval/Q1/index.csv")],
            **{k: q[k].to_numpy() for k in ("Irms", "cut_A", "Vrms", "active")},
        )
        obs = pd.DataFrame(raw.table("private_eval/Q2/manifest.csv"))
        r = np.arange(len(obs))
        write(dest, "check_q2", row=r, plug=raw.npz("private_eval/Q2/reference.npz")["plug"][r])
        j = pd.DataFrame(raw.table("private_eval/Q6/appliance/join.csv"))
        sel = np.flatnonzero(np.isin(j.row.to_numpy(int), r))
        write(
            dest, "check_q6a", uid=sel, age=raw.npz("private_eval/Q6/appliance/age.npz")["age"][sel]
        )
    for line in "AB" if component == "core" else "E" if component == "urban" else "":
        for split in ("fit", "val", "out"):
            fname = "q4_" + split + "_extra.npy"
            path = (
                Path(reconstruction) / fname
                if line == "E"
                else raw.file("validation/Q4/" + line + "/" + fname)
            )
            x = np.load(path, allow_pickle=False)
            keyname = "q4_" + split + "_key.csv"
            keypath = (
                Path(reconstruction) / keyname
                if line == "E"
                else raw.file("private_eval/Q4/" + line + "/" + keyname)
            )
            t = pd.read_csv(keypath)
            write(
                dest,
                "check_q4_" + line + "_" + split,
                re=x.real,
                im=x.imag,
                **{
                    c: t[c].to_numpy()
                    for c in ("end1", "frac1", "phase", "R1", "contact_A", "ground_A")
                },
            )
