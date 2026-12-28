"""Original metrics, with data access redirected to released tables."""

import numpy as np
from ._frozen import col, one, macro


def score1(repo, pred):
    z = repo.q1_rows()
    p = one(pred, len(z), True)
    y = col(z, "y", int)
    h = col(z, "unit", str)
    s = col(z, "state", str)
    d = {}
    for k, i in [("low", s == "low"), ("high", s == "high"), ("fp", y == 0), ("drop", y == 1)]:
        d[k] = macro(p[i], h[i])
    return dict(n=len(p), **d, BA=(1 - d["fp"] + d["drop"]) / 2, miss=1 - d["drop"])


def score2(repo, pred, threshold):
    a = repo.table("private_eval/Q2/manifest.csv")
    s = repo.table("private_eval/Q2/groups.csv")
    m = col(a, "split", str) != "source"
    z = one(pred, int(m.sum()))
    labels = col(a, "y", int)[m]
    ids = col(a, "h", int)[m]
    if not np.isfinite(threshold):
        raise ValueError("cut")
    out = {}
    for k in ["orig", "extra_all", "new", "new_pair", "orig_new", "no16", "dual", "only_washer"]:
        only = col(a, "split", str)[m] == "only_washer"
        t = only if k == "only_washer" else ~only if k == "dual" else col(s, k, str)[m] == "True"
        h, y, p = ids[t], labels[t], z[t]

        def rate(v):
            i = y == v
            return macro(p[i] >= threshold, h[i]) if i.any() else None

        r, f = rate(1), rate(0)
        v = dict(n=len(y), households=len(set(h)), rec=r, FPR=f)
        if f is not None and r is not None:
            v["BA"] = (r + 1 - f) / 2
            idx = np.argsort(-p, kind="stable")
            _, inv, c = np.unique(2 * h + y, return_inverse=True, return_counts=True)
            w = 1.0 / c[inv.ravel()]
            ix = np.r_[p[idx][:-1] != p[idx][1:], True]

            def curve(cls):
                t = w * (y == cls)
                return t[idx].cumsum()[ix] / t.sum()

            v["FPR90"] = float(curve(0)[np.flatnonzero(curve(1) >= 0.90 - 1e-10)[0]])
        out[k] = v
    return out


def score3(repo, r, pred):
    h, y, ref = repo.pvref(r)
    y = y.astype(float)
    p = one(pred, len(y))
    if r == "DE" and (p < 0).any():
        raise ValueError("negative energy")
    ok = np.isfinite(y)
    e = abs(p - y)
    v = {"n": len(h), "scored": int(ok.sum()), "MAE": macro(e[ok], h[ok])}
    for k in (
        ["close", "visible"]
        if r in ["confirm", "PTgrid"]
        else ["charge", "pv"]
        if r == "DE"
        else ["close", "scaled"]
        if r == "PTnew"
        else []
    ):
        i, j = ref[k]
        g = h[i]
        a = y[i] - y[j]
        b = p[i] - p[j]
        assert np.array_equal(g, h[j]) and ok[i].all() and ok[j].all()
        counts = np.unique(g, return_counts=True)[1]
        c = counts[counts >= 10]

        def stat(t):
            return macro(t, g, 10)

        v[k] = dict(
            raw=len(i),
            pairs=int(c.sum()),
            homes=len(c),
            high=stat(e[i]),
            low=stat(e[j]),
            rank=stat(0.5 + 0.5 * np.sign(a * b)),
            actual=stat(abs(a)),
            estimated=stat(abs(b)),
            directional=stat(np.sign(a) * b),
            delta_MAE=stat(abs(a - b)),
        )
    if r == "confirm":
        v["score"] = 0.5 * v["MAE"] + 0.125 * sum(
            v[k][s] for k in ["close", "visible"] for s in ["high", "low"]
        )
    if r == "DE":
        i = ref["charging"].astype(bool)
        g = ref["lower"][i] - p[i]
        v.update(violation=macro(g > 0.1, h[i], 10), shortfall=macro(np.maximum(0, g), h[i], 10))
    return v


def score4(repo, g, pred):
    if g not in list("ABCDE"):
        raise ValueError("unknown line")
    a = repo.table("private_eval/Q4/" + g + "/q4_out_key.csv")
    y = col(a, "label", int)
    p = one(pred, len(y))
    if not np.isin(p, np.arange(6)).all():
        raise ValueError("zone 0..5")
    return dict(
        n=len(y),
        correct=int(sum(y == p)),
        BA=macro(p == y, y),
        coarse=float(((p >= 3) == (y >= 3)).mean()),
    )


def score5(repo, split, submitted):
    if split not in ("test", "coil"):
        raise ValueError(split)
    d = repo.table("private_eval/Q5/answers/" + split + ".csv")
    sub = {x["id"]: x for x in submitted}
    if len(sub) != len(submitted) or set(sub) != {x["id"] for x in d}:
        raise ValueError("id mismatch")
    out = {}
    for g in repo.q5_lines():
        tree = {x["node"]: x for x in repo.table("inputs/Q5/" + g + "_grid.csv")}

        def trace(n, f):
            x = {}
            f = float(f)
            n = str(n)
            if n not in tree or not 0 <= f <= 1:
                raise ValueError("invalid coordinate")
            visited = set()
            while n in tree:
                if n in visited:
                    raise ValueError("invalid cyclic network")
                visited.add(n)
                x[n] = float(tree[n]["km"]) * f
                n = tree[n]["parent"]
                f = 1
            return x

        a = []
        b = []
        dist = []
        for r in d:
            if r["grid"] != g:
                continue
            u = sub[r["id"]]
            c = float(u["continue_search"])
            if c not in (0, 1):
                raise ValueError("binary decision")
            h = trace(u["node_hat"], u["f_hat"])
            k = trace(r["node2"], r["f2"])
            if r["distinct"] == "1":
                b.append(c == 0)
                dist.append(sum(abs(h.get(t, 0) - k.get(t, 0)) for t in h.keys() | k.keys()))
            else:
                a.append(c)
        bad = np.array(dist) > 0.5
        out[g] = dict(
            extra_trip=np.mean(a),
            miss=np.mean(b),
            over500=np.mean(bad),
            failure=np.mean(bad | b),
            med_km=np.median(dist),
            p90_km=np.percentile(dist, 90),
        )
    out["macro"] = {
        k: float(np.mean([d[k] for d in out.values()])) for k in next(iter(out.values()))
    }
    return out


def score6a(repo, chosen):
    z = repo.table("private_eval/Q6/appliance/join.csv")
    ref = repo.table("private_eval/Q6/appliance/index.csv")
    m = repo.table("private_eval/Q6/appliance/mix.csv")
    ok = col(z, "main", str) == "True"
    ix = col(m, "uid", int)
    y = col(ref, "y", int)
    h = col(ref, "h", int)
    if not np.array_equal(ix, np.arange(len(y))):
        raise ValueError("uid order")
    asked = one(chosen, len(y), True).astype(bool)
    if asked[~ok].any():
        raise ValueError("primary evaluation requires zero outside main")
    early = col(m, "p0") >= 0.5
    late = col(m, "p1") >= 0.5
    output = np.where(asked & (col(ref, "long_ok", int) > 0), late, early)
    g = (early != y).astype(float) - (output != y).astype(float)
    fp = ok & (y == 0)
    fn = ok & (y == 1)
    rate = macro(asked[ok], h[ok])
    fpr = macro(output[fp], h[fp])
    fnr = macro(~output[fn], h[fn])
    return dict(
        n=int(ok.sum()),
        asks=int(asked.sum()),
        rate=rate,
        seconds_added=1080 * rate,
        fix=int(sum(g == 1)),
        harm=int(sum(g == -1)),
        gain_pp=100 * macro(g[ok], h[ok]),
        error=macro(output[ok] != y[ok], h[ok]),
        FPR=fpr,
        FNR=fnr,
        BA=1 - (fpr + fnr) / 2,
    )


def score6p(repo, view, late, chosen):
    h, y, z = repo.pv_events(view, late)
    q = one(chosen, len(y), True).astype(bool)
    e = abs(y - z["p0"])
    d = e - abs(y - z["p1"])
    ok = np.isfinite(y)
    return dict(
        n=len(h),
        scored=int(ok.sum()),
        asks=int(q.sum()),
        rate=macro(q, h),
        gain_Wh=1000 * macro((d * q)[ok], h[ok]),
        MAE_Wh=1000 * macro((e - d * q)[ok], h[ok]),
    )
