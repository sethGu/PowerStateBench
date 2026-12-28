"""Run against public component(s) or full authorized data. No model fitting."""

from powerstatebench import Dataset
import numpy as np
import sys, json
from pathlib import Path

root = Path(sys.argv[1])
full = "--full" in sys.argv
db = Dataset(root)
checks = db.verify()
reads = []


def read(task, split, **kw):
    ids, x = db.inputs(task, split, **kw)
    y = db.labels(task, split, **kw)
    assert all(len(t) == len(ids) for t in (y.values() if isinstance(y, dict) else [y]))
    assert len(set(ids)) == len(ids)
    assert all(np.isfinite(v).all() and len(v) == len(ids) for v in x.values())
    if task == "Q6p":
        assert (
            set(x) == {"early", "history"}
            and x["early"].shape[1] == 17
            and x["history"].shape[1] == 18
        )
        np.testing.assert_allclose(x["early"][:, 0], x["history"][:, -1], atol=1.0e-5)
    reads.append((task, split, kw, len(ids)))
    return len(ids)


for f in range(6):
    assert sum(read("Q1", s, fold=f) for s in ("train", "test")) == 2106
for task, n in [("Q2", 7372), ("Q6a", 6451)]:
    assert read(task, "train") == 3668 and read(task, "test") == n
for t in ["Q3", "Q6p"]:
    if "australia" in db.parts:
        for r, s, n in [
            ("fit", "train", 470244),
            ("tune", "dev", 176916),
            ("confirm", "test", 276864),
        ]:
            assert read(t, s, region=r) == n
for f in (0, 1):
    for t in ["Q3", "Q6p", "DE_query"]:
        assert sum(read(t, s, region="DE", fold=f) for s in ("train", "test")) == 47244
    assert sum(read("Q3", s, region="PTgrid", fold=f) for s in ("train", "test")) == 12396
    assert (
        sum(
            read("Q6p", "test" if i == f else "train", region=r, fold=f)
            for i, r in enumerate(["PTgrid", "PTnew"])
        )
        == 30360
    )
assert read("Q3", "train", region="PTgrid") == 12396 and read("Q3", "test", region="PTnew") == 17964
for line in "ABCD" if full else "AB":
    for s, n in [("fit", 12000), ("val", 2880 if line == "A" else 1440), ("out", 4800)]:
        assert read("Q4", s, line=line) == n
for line in "ABEF":
    for s, n in [("train", 16000), ("dev", 4000), ("test", 3000), ("coil", 1000)]:
        assert read("Q5", s, line=line) == n
assert len(reads) == (72 if full else 66)
for s, n in [("fit", 12000), ("val", 1440), ("out", 4800)]:
    assert read("Q4", s, line="E") == n
for freq in (10000, 1000000):
    for ms in (20, 100):
        assert db.inputs("Q1", "test", fold=0, hz=freq, ms=ms)[1]["C3"].shape == (
            505,
            freq * ms // 1000,
        )
for mode in ("Q6p", "DE_query"):
    for lag in [3] if mode == "Q6p" else [1, 2]:
        ix, v = db.later(mode, np.arange(47244) < 3, region="DE", late=lag)
        assert ix.tolist() == [0, 1, 2] and v.shape == (3, 3 if lag == 3 else 2)
assert db.later("Q6a", db.eligibility())[1].shape == (6230, 135)


def ref(task, view=None, late=3, policy="fixed_all"):
    return db.score(
        task, db.reference(task, view, late, policy), view, late=late, cut=0.31124180562787374
    )


res = {"Q1": ref("Q1"), "Q2": ref("Q2")}
for view in ["confirm"] + ["DE", "PTgrid", "PTnew"]:
    res["AU" if view == "confirm" else view] = ref("Q3", view)
for line in "ABCD" if full else "AB":
    res["Q4_" + line] = ref("Q4", line)
res["E_archive_only"] = ref("Q4", "E")["correct"]
assert res["E_archive_only"] == 3922
for s in ("test", "coil"):
    res["Q5_" + s] = ref("Q5", s)
res["Q6a"] = ref("Q6a")
for view in ["AU"] + ["DE", "DE_query", "PT_local", "PT_transfer"]:
    for lag in [1, 2] if view == "DE_query" else [3]:
        for key in ("fixed_all", "quota_worth", "live_worth"):
            res[f"Q6_{view}{lag}_{key}"] = ref("Q6p", view, lag, key)
assert len(res) == (32 if full else 30)
for task, v, p in [
    ("Q4", "A", np.zeros(1)),
    ("Q4", "A", np.ones(4800) * 6),
    ("Q3", "DE", np.full(47244, np.nan)),
    ("Q1", None, np.ones(2106) * 0.5),
    ("Q5", "test", []),
    ("Q6a", None, np.ones(len(db.eligibility()))),
]:
    try:
        db.score(task, p, v)
    except ValueError:
        pass
    else:
        raise AssertionError(task)
if not full:
    assert len(db.reference("Q2")) == 7372
    assert res["Q2"]["new_pair"]["n"] == 180
    assert res["Q6a"]["n"] == 6230
print(json.dumps(dict(files=checks, reads=reads, scores=res), allow_nan=False, indent=2))
