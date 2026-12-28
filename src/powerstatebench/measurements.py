"""Compile data from user-supplied authorized inputs. Never fit a model."""

import numpy as np, pandas as pd, json, zipfile, hashlib
from pathlib import Path
from functools import lru_cache
from .storage import digest, write
from .build import pseudonyms, stamp


def matches(payload, metadata):
    if hashlib.sha256(payload).hexdigest() == metadata["sha256"]:
        return True
    if "weather_sha256" not in metadata:
        return False
    record = json.loads(payload)
    record.pop("generationtime_ms", None)
    normalized = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(normalized).hexdigest() == metadata["weather_sha256"]


def require_raw(key, root):
    rows = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf8"))[key]
    for name, m in rows.items():
        path = root / name
        if key == "UK" and not path.exists():
            path = root / m["member"]
        if not path.is_file() or (
            digest(path) != m["sha256"]
            and not ("weather_sha256" in m and matches(path.read_bytes(), m))
        ):
            raise ValueError("missing or wrong source: " + name)


def australian(raw, output):
    from scipy.spatial import cKDTree

    raw = Path(raw)
    out = Path(output)
    require_raw("AU", raw)
    out.mkdir(parents=True, exist_ok=False)
    ids = np.random.default_rng(20261221).permutation(np.arange(1, 301))
    split = pd.DataFrame(
        {"id": ids, "group": np.repeat(["fit", "tune", "confirm", "reserve"], [120, 50, 80, 50])}
    ).set_index("id")
    geo = pd.read_csv(
        zipfile.ZipFile(raw / "AU.zip").open("AU.txt"), header=None, sep="\t", dtype={1: int}
    )
    loc = geo.groupby(1)[[9, 10]].median().rename(columns={9: "lat", 10: "lon"})
    z = zipfile.ZipFile(raw / "solar.zip")

    def year(g, j):
        df = prepared
        assert (
            df.cat.isin(["GC", "GG", "CL"]).all() and not df.duplicated(["id", "cat", "date"]).any()
        )
        dates = pd.date_range(str(2010 + j) + "-07-01", str(2011 + j) + "-06-30")
        assert set(df.date) == set(dates)
        for h, v in df.groupby("id"):
            meta = cells.loc[h]
            cap = meta.cap
            assert np.isfinite(cap) and cap > 0
            # Row fields are aligned by customer and calendar date, category order varies.
            gc, pv, cl = [
                v[v.cat == cat].set_index("date").reindex(dates) for cat in ("GC", "GG", "CL")
            ]
            nc = cl.id.notna().sum()
            valid = np.ones(len(dates), bool)
            info = dict(
                id=h,
                year=j,
                cap=cap,
                CL=nc,
                metaok=(v.cap == cap).all() and (v.postal == meta.postal).all(),
                clok=nc in [0, len(dates)],
            )
            for k, r in zip(["gc", "pv", "cl"], [gc, pv, cl]):
                if k == "cl" and not nc:
                    continue
                val = r.iloc[:, 5:].to_numpy(dtype=float)
                assert val.shape[1] == 48
                bad = (r.quality != "").values | ~np.isfinite(val).all(1) | (val < 0).any(1)
                info[k + "bad"] = bad.sum()
                valid &= ~bad
            load = gc.iloc[:, 5:].to_numpy(dtype=float) + (
                cl.iloc[:, 5:].to_numpy(dtype=float) if nc else 0
            )
            gen = pv.iloc[:, 5:].to_numpy(dtype=float)
            idx = dates + pd.Timedelta(hours=12)
            dst = np.array(
                [int(t.dst().total_seconds() / 3600) for t in idx.tz_localize("Australia/Sydney")]
            )
            change = np.diff(dst, prepend=dst[0]) != 0
            assert change.sum() == 2
            hour = np.arange(48) / 2 + 0.25 - dst[:, None]
            valid &= ~change
            night = (hour < 4.5) | (hour >= 20)
            ng = gen[night & valid[:, None]]
            info.update(
                days=int(valid.sum()),
                night_n=ng.size,
                night_pos=(ng > 0).sum(),
                night_hi=(ng > 0.005).sum(),
                nightmax=ng.max(initial=0),
                max_gen=gen[valid].max(initial=0) * 2 / cap,
                p99=np.quantile(gen[valid], 0.99) * 2 / cap if valid.any() else 0,
                deadg=(gen[valid].max(1) == 0).sum(),
                deadl=(load[valid].max(1) == 0).sum(),
                neg=(load[valid] < 0).sum(),
            )
            # QC only, determined without using model errors.
            yield h, dates, load, gen, valid, hour, info

    @lru_cache(None)
    def weather(c):
        js = json.loads((raw / (c + ".json")).read_bytes())
        df = pd.DataFrame(js["hourly"])
        df.index = pd.to_datetime(df.pop("time"))
        assert (js["latitude"], js["longitude"]) == tuple(map(float, c.split("_"))) and js[
            "utc_offset_seconds"
        ] == 0
        assert (
            df.index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)
        ).all() and not df.isna().any().any()
        return df

    def sun(dates, t, lat, lon):
        # NOAA fractional-year approximation. t = local standard time at interval midpoint
        u = 2 * np.pi / 365 * (dates.dayofyear.values[:, None] - 1 + (t - 12) / 24)
        eq = 229.18 * (
            0.000075
            + 0.001868 * np.cos(u)
            - 0.032077 * np.sin(u)
            - 0.014615 * np.cos(2 * u)
            - 0.040849 * np.sin(2 * u)
        )
        de = (
            0.006918
            - 0.399912 * np.cos(u)
            + 0.070257 * np.sin(u)
            - 0.006758 * np.cos(2 * u)
            + 0.000907 * np.sin(2 * u)
            - 0.002697 * np.cos(3 * u)
            + 0.00148 * np.sin(3 * u)
        )
        la = np.deg2rad(lat)
        ha = np.deg2rad((t - 12) * 15 + (lon - 150) + eq / 4)
        return np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(ha)

    def one(h, d, l, p, v, t, info):
        c = cells.loc[h]
        cap = c.cap
        rad = sun(d, t, c.lat, c.lon)
        valid = v & (l.max(1) > 0) & (p.max(1) > 0)
        # meter QC at household-year level
        strict = (
            info["metaok"]
            and info["clok"]
            and info["days"] >= 330
            and info["deadg"] <= 12
            and info["deadl"] <= 3
            and info["nightmax"] <= 0.015
            and info["max_gen"] <= 1.35
        )
        info.update(
            eligible=strict,
            nightenergy=p[v[:, None] & ((t < 4.5) | (t >= 20))].sum(),
            allenergy=p[v].sum(),
            astro_max=p[v[:, None] & (rad < -0.15)].max(initial=0),
        )
        if not strict:
            return
        base = (d.values[:, None] - np.timedelta64(10, "h")).astype("datetime64[h]")
        times = base + np.ceil(t).astype("timedelta64[h]")
        wx = weather(c.cell)

        def w(offset):
            a = wx.loc[(times + np.timedelta64(offset, "h")).ravel()].values.reshape(*t.shape, 4)
            return a.transpose(2, 0, 1)

        temp, cloud, ghi, diff = w(0)
        n = l - p
        net = np.where(valid[:, None], n, np.nan)
        # day complete, previous 28 days, no gross measurements
        history = np.lib.stride_tricks.sliding_window_view(net, 28, axis=0)[:-1]
        prior = np.lib.stride_tricks.sliding_window_view(valid, 28)[:-1].sum(1)
        rows = np.flatnonzero(valid[28:] & (prior >= 20))
        if not len(rows):
            return
        a, b = np.where(((t >= 9) & (t < 15))[rows + 28])
        r = rows[a] + 28
        assert (b >= 18).all() and (b <= 31).all()

        def f(x):
            return x[r, b]

        hist = history[rows[a], b, :]
        daily = net[r]
        nx = f(net)
        q10, q50, q90 = np.nanpercentile(hist, [10, 50, 90], axis=1)
        timeseries = net[:, 10:34]
        x = dict(
            net=nx,
            cap=np.full(len(r), cap),
            hour=f(t),
            weekday=d.dayofweek.values[r],
            doy=d.dayofyear.values[r],
            lat=c.lat,
            lon=c.lon,
            sun=f(rad),
            temp=f(temp),
            cloud=f(cloud),
            ghi=f(ghi),
            diffuse=f(diff),
            prior_rad=f(w(-1)[2]),
            next_rad=f(w(1)[2]),
            wxpv=f(ghi) * cap / 2000,
            wxload=nx + f(ghi) * cap / 2000,
            median=q50,
            p10=q10,
            p90=q90,
            day_med=np.median(daily, 1),
            bottom=daily.min(1),
            night=np.median(daily[:, 0:9], 1),
            night90=np.percentile(daily[:, 0:9], 90, axis=1),
            eve=np.median(daily[:, 38:45], 1),
            prior_min=np.nanmin(hist, 1),
            prior_floor=np.nanmedian(
                np.lib.stride_tricks.sliding_window_view(timeseries.min(1), 28)[r - 28], 1
            ),
        )
        for k in [1, 2, 3, 6, 12]:
            x["l" + str(k)] = net[r, b - k]
            x["r" + str(k)] = net[r, b + k]
            x["min" + str(k)] = np.min(net[r[:, None], b[:, None] + np.arange(-k, k + 1)], 1)
            x["delta" + str(k)] = nx - (x["l" + str(k)] + x["r" + str(k)]) / 2
        for lag in [1, 7]:
            x["prev" + str(lag)] = np.where(np.isfinite(hist[:, -lag]), hist[:, -lag], q50)
        x = pd.DataFrame(x, dtype="float32")
        assert np.isfinite(x.values).all()
        truth = pd.DataFrame(
            dict(
                id=h,
                date=d.values[r].astype("datetime64[D]"),
                slot=b,
                gross=f(l),
                pv=f(p),
                net=nx,
                cap=cap,
                year=info["year"],
                nightzero=info["night_pos"] == 0,
            )
        )
        # full day is retained for a sequence baseline
        return x, truth, net[r].astype("float32")

    def pairs(x, y, hi=0.45, lo=0.1, bw=0.025, period=60, dh=1, kind="pv", unique=True):
        # coarse candidate search then exact hard limits
        records = []
        for h, v in y.groupby("id"):
            ii = v.index.to_numpy()
            day = v.date.values.astype("datetime64[D]").astype(int)
            net = v.net.to_numpy()
            hour = x.hour.values[ii]
            L = v.pv.values <= lo + 1e-8
            H = v.pv.values >= hi - 1e-8
            if kind == "wx":
                L = x.wxpv.values[ii] <= lo
                H = x.wxpv.values[ii] >= hi
            a = np.flatnonzero(H)
            b = np.flatnonzero(L)
            if not len(a) or not len(b):
                continue
            X = np.c_[net / bw, day / period, hour / dh]
            if kind == "close":
                X = np.c_[X, x.wxpv.values[ii] / 0.08]
            e = cKDTree(X[a]).sparse_distance_matrix(
                cKDTree(X[b]), 1.0000001, p=np.inf, output_type="coo_matrix"
            )
            i = a[e.row]
            j = b[e.col]
            gap = np.abs(day[i] - day[j])
            dn = np.abs(net[i] - net[j])
            dt = np.abs(hour[i] - hour[j])
            cost = dn / bw + gap / period + dt / dh
            used = set()
            for k in np.lexsort((j, i, cost)):
                r, s = i[k], j[k]
                if not gap[k]:
                    continue
                u, w = (day[r], day[s]) if unique else (r, s)
                if u in used or w in used:
                    continue
                used.update([u, w])
                records.append((h, ii[r], ii[s], gap[k], dn[k], dt[k]))
        return pd.DataFrame(records, columns=["id", "hi", "lo", "days", "dn", "dh"])

    for j, g in enumerate(("fit", "tune", "confirm")):
        name = z.namelist()[2 + j]
        d = pd.read_csv(
            z.open(name), skiprows=1, keep_default_na=False, encoding="latin1", low_memory=False
        )
        d.rename(
            columns={
                "Customer": "id",
                "Generator Capacity": "cap",
                "Postcode": "postal",
                "Consumption Category": "cat",
            },
            inplace=True,
        )
        if j == 0:
            meta = d[["id", "cap", "postal"]].drop_duplicates().set_index("id")
            cells = meta.join(loc, on="postal")
            cells["cell"] = [
                "%.2f_%.2f" % (round(a * 4) / 4, round(b * 4) / 4) if np.isfinite(a) else "missing"
                for a, b in zip(cells.lat, cells.lon)
            ]
            # Original CSV round trip keeps the coordinate precision of the study.
            from io import StringIO

            cells = pd.read_csv(StringIO(cells.to_csv()), index_col="id")
        slots = list(d.columns[5:53])
        d.date = pd.to_datetime(d.date, format="%d-%b-%y" if j == 0 else "%d/%m/%Y")
        d["quality"] = d.iloc[:, 53].str.strip() if len(d.columns) > 53 else ""
        prepared = d[d.id.isin(split[split.group == g].index)][
            ["id", "cap", "postal", "date", "cat", "quality"] + slots
        ].copy()
        allx = []
        yy = []
        seq = []
        for args in year(g, j):
            result = one(*args)
            if result is None:
                continue
            x, y, m = result
            allx.append(x)
            yy.append(y)
            seq.append(m[::12])
        x = pd.concat(allx, ignore_index=True)
        y = pd.concat(yy, ignore_index=True)
        if len(y) != [470244, 176916, 276864][j]:
            raise ValueError("quality or source mismatch")
        write(out, "q3_" + g, x=x.to_numpy(), slot=y.slot.to_numpy("int8"))
        write(out, "day_" + g, net=np.concatenate(seq))
        write(
            out,
            "q3_truth_" + g,
            h=pseudonyms(y.id.to_numpy(), 381 + j) + 1000 * j,
            fold=np.full(len(y), -1),
            target=y.gross.to_numpy(),
        )
        if j:
            for tag, kw in [
                ("close", dict(kind="close")),
                ("visible", dict(kind="wx", hi=0.6, lo=0.15)),
            ]:
                p = pairs(x, y, **kw)
                write(out, "pairs_" + g + "_" + tag, hi=p.hi, lo=p.lo)
    stamp(out, "australia")
    return str(out)


def british(raw, output):
    src = Path(raw)
    out = Path(output)
    require_raw("UK", src)
    out.mkdir(parents=True, exist_ok=False)
    grid = np.arange(-960, 1201, 8)
    short = grid <= 120
    one = np.arange(0, 48, 8)
    recs = []
    events = []
    M = []
    P = []
    F = []
    G = []
    specs = [(101, 5, 6), (105, 24, 22)]

    def readuk(h, w, a):
        h -= 100

        def path(c):
            file = src / f"UK{h}_{c}.dat"
            if file.exists():
                return file
            return src / f"house_{h}" / ("mains.dat" if c == 0 else f"channel_{c}.dat")

        with path(0).open("rb") as f:
            start = float(f.readline().split()[0])
            f.seek(-8192, 2)
            end = float(f.read().strip().splitlines()[-1].split()[0])
        u = np.arange(np.ceil(start / 8) * 8, end + 0.01, 8, dtype="int64")
        keep = np.ones(len(u), bool)

        def res(c, bound):
            z = np.full(len(u), -np.inf)
            y = np.zeros(len(u))
            outorder = 0
            last = -np.inf
            for d in pd.read_csv(
                path(c), header=None, usecols=[0, 1], sep=r"\s+", dtype=float, chunksize=900000
            ):
                t, x = d[0].values, d[1].values
                if len(t) < 1:
                    continue
                if t[0] < last or (np.diff(t) < 0).any():
                    idx = t.argsort(kind="stable")
                    t = t[idx]
                    x = x[idx]
                    outorder += 1
                last = t[-1]
                lo, hi = u.searchsorted([t[0], last + bound + 0.1])
                ix = slice(lo, hi)
                k = t.searchsorted(u[ix], side="right") - 1
                j = (k >= 0) & (t[k] >= z[ix])
                z[ix][j] = t[k[j]]
                y[ix][j] = x[k[j]]
            keep[:] &= (u - z >= 0) & (u - z <= bound) & np.isfinite(y)

            return np.nan_to_num(y, nan=0.0).round().astype(np.int32)

        d = dict(Unix=u, Aggregate=res(0, 2), Issues=np.zeros(len(u), np.int8))
        for c in (w, a):
            d["Appliance%d" % c] = res(c, 12)
        return pd.DataFrame(d)[keep].reset_index(drop=True)

    for h, w, a in specs:
        ch = ["Appliance" + str(c) for c in (a, w)]
        d = readuk(h, w, a)
        d = d.sort_values("Unix", kind="stable").drop_duplicates("Unix", keep="last")
        t = d.Unix.values
        m = d.Aggregate.values
        f = d.Issues.values

        def ix(st, offset, t=t):
            return np.maximum(0, t.searchsorted(st[:, None] + offset, side="right") - 1)

        def sustained(series, rising, base, t=t, ix=ix):
            k = ix(t[rising], one)
            return rising[
                (((series[k] - base[:, None]) >= 900).sum(1) >= 5)
                & ((t[rising, None] + one - t[k]).max(1) <= 16)
            ]

        r = np.flatnonzero(np.diff(m) >= 900) + 1
        r = sustained(m, r, np.median(m[ix(t[r], np.arange(-48, 0, 8))], 1))
        # non-paralyzable lockout. trigger decision never uses submeter
        a = []
        for j in r:
            if not a or t[j] - t[a[-1]] >= 120:
                a.append(j)
        ts = t[a]
        q = [d[c].values for c in ch]
        for y, p in enumerate(q):
            if h < 100 and y == 0:
                continue
            starts = np.flatnonzero((p[1:] >= 1200) & (p[:-1] < 1200)) + 1
            hot = ix(t[starts], one)
            ok = ((p[hot] >= 1200).sum(1) >= 5) & ((t[starts, None] + one - t[hot]).max(1) <= 16)
            high = t[p >= 1200]
            prev = high.searchsorted(t[starts]) - 1
            quiet = (prev < 0) | (t[starts] - high[prev] >= 5400)
            for j in starts[ok & quiet]:
                b = t[j]
                item = dict(
                    h=h, y=y, sub=b, channel=ch[y], id=f"H{h:02d}-{b}-{ch[y]}", reason="keep"
                )
                recs.append(item)
                v = ts[(ts >= b - 24) & (ts <= b + 24)]
                if not len(v):
                    item["reason"] = "no_trigger"
                    continue
                u = v[0]
                item["trigger"] = u
                if (q[1 - y][t.searchsorted(u - 48) : t.searchsorted(u + 49)] >= 1200).any():
                    item["reason"] = "both_high"
                    continue
                k = ix(np.array([u]), grid)[0]
                age = u + grid - t[k]
                if age[short].max() > 16 or age[short].min() < 0:
                    item["reason"] = "gap"
                    continue
                if p[ix(np.array([b]), np.arange(-48, 0, 8))].max() >= 1200:
                    item["reason"] = "not_quiet"
                    continue
                item.update(
                    lag=int(b - u),
                    long_ok=int(age.max() <= 16),
                    suspect=f[k[short]].mean(),
                    high_flag=f[k[(grid >= 24) & short]].mean(),
                )
                events.append(item)
                M.append(m[k])
                P.append(p[k])
                F.append(f[k])
                G.append(np.minimum(age, 255))
        del d, t, m, p, q, f
    tab = pd.DataFrame(events)
    assert not tab.duplicated(["h", "trigger"]).any() and tab.id.is_unique
    if len(tab) != 1706:
        raise ValueError("UK trigger count changed")
    keys = json.loads(Path(__file__).with_name("uk_order.json").read_text())
    row = np.array(keys["row"])
    j = np.argsort(row)
    u = tab.trigger.to_numpy()
    y = tab.y.to_numpy()
    a = np.array(M, dtype=np.int32)
    group = np.where(tab.h == 101, keys["group"][0], keys["group"][1])
    write(out, "q2_inputs", row=row[j], watts=a[j, :136], week_seconds=u[j] % 604800)
    zeros = np.zeros(len(j), bool)
    write(
        out,
        "q2_truth",
        row=row[j],
        h=group[j],
        y=y[j],
        split=["UK_DALE"] * len(j),
        dev_fold=np.full(len(j), -1),
        orig=zeros,
        extra_all=~zeros,
        new=~zeros,
        new_pair=tab.h.to_numpy()[j] == 105,
        orig_new=~zeros,
        no16=~zeros,
    )
    uid = np.arange(6902, 8608)
    write(out, "q6a_truth", uid=uid, row=row, main=~zeros, long_ok=tab.long_ok.to_numpy())
    write(out, "q6a_later", uid=uid, watts=a[:, 136:].astype("float32"))
    stamp(out, "uk")
    return str(out)
