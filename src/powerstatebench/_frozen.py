"""Readers from organizer snapshot 20261224. Use only with a trusted source."""

import csv, json, numpy as np

ROOT = None


def file(k):
    p = ROOT / k
    return p if p.exists() else ROOT / "local_only" / k


def table(k):
    with file(k).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def npz(k):
    with np.load(file(k), allow_pickle=False) as a:
        return {n: a[n] for n in a}


def col(a, k, dtype=float):
    return np.array([v[k] for v in a], dtype=dtype)


def one(x, n, binary=False):
    a = np.asarray(x)
    if a.shape != (n,) or a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(("shape or finite", a.shape, n))
    if binary and not np.isin(a, [0, 1]).all():
        raise ValueError("binary required")
    return a.astype(float)


def macro(v, h, minimum=1):
    g, b, c = np.unique(h, return_inverse=True, return_counts=True)
    if not (c >= minimum).any():
        return None
    return float(
        (np.bincount(b.ravel(), weights=np.asarray(v, dtype=float)) / c)[c >= minimum].mean()
    )


def appliance():
    a = npz("inputs/Q2/inputs.npz")
    return a["watts"], a["week_seconds"], a["seconds"]


def pv(region):
    if region not in ["fit", "tune", "confirm", "DE", "PTgrid", "PTnew"]:
        raise ValueError(region)
    sub = (
        ("PT/" + region if region.startswith("PT") else "DE") + "/inputs"
        if region in ["DE", "PTgrid", "PTnew"]
        else "AU/" + region
    )
    a = npz("inputs/Q3/" + sub + ".npz")
    u = npz("private_eval/Q3/" + sub + "_index.npz")
    if "seq" not in a:
        a["seq"] = np.load(file("inputs/Q3/PT/" + region + "/" + region + "_seq.npy"))
    return a, u


def pvref(r):
    a, u = pv(r)
    if r in ["fit", "tune"]:
        return u["home"], u["gross"], {}
    if r == "confirm":
        z = npz("private_eval/Q3/AU/reference.npz")
        return u["home"], z["gross"], z
    if r == "DE":
        z = npz("private_eval/Q3/DE/reference.npz")
        return u["home"], z["target"], z
    prefix = "private_eval/Q3/PT/" + r + "/"
    z = {}
    for k in ["close", "visible"] if r == "PTgrid" else ["close", "scaled"]:
        v = table(prefix + r + "_" + k + "_pairs.csv")
        z[k] = np.stack([col(v, c, int) for c in ("hi", "lo")])
    return u["home"], col(table(prefix + "reference.csv"), "gross"), z


def grid(q, g, split):
    if q == 4 and g in "ABCD" and len(g) == 1 and split in ["fit", "val", "out"]:
        b = "inputs/Q4/" + g + "/"
        return np.load(file(b + "q4_" + split + "_x.npy"), mmap_mode="r"), json.loads(
            file(b + "network.json").read_text(encoding="utf-8-sig")
        )
    if q == 5 and g in "ABEF" and len(g) == 1 and split in ["train", "dev", "test", "coil"]:
        d = table("inputs/Q5/" + split + ".csv")
        i = [j for j, t in enumerate(d) if t["grid"] == g]
        return (
            np.load(file("inputs/Q5/" + split + ".npy"), mmap_mode="r")[i],
            [d[j] for j in i],
            table("inputs/Q5/" + g + "_grid.csv"),
        )
    raise ValueError("No matching grid inputs. Q4 E has archived scores only.")


def pv_events(view, late=3):
    if view not in ["AU", "DE", "DE_query", "PT_local", "PT_transfer"] or late not in (
        [1, 2] if view == "DE_query" else [3]
    ):
        raise ValueError()
    z = npz("private_eval/Q6/" + view + "/events.npz")
    i = z["late"] == late
    events = {k: v[i] for k, v in z.items()}
    keys = ["PTgrid", "PTnew"] if view.startswith("PT") else ["confirm" if view == "AU" else "DE"]
    ref = [pvref(r) for r in keys]
    h = np.concatenate([v[0] for v in ref])
    y = np.concatenate([v[1] for v in ref])
    ix = events["index"] - (647160 if view in ("AU", "PT_transfer") else 0)
    assert np.array_equal(ix, np.arange(len(y)))
    return h, y, events
