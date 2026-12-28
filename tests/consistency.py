"""Check physical and split invariants without fitting any predictor."""

import json, sys
import numpy as np
from powerstatebench import Dataset
from powerstatebench.api import EARLY

db = Dataset(sys.argv[1])
db.verify()
assert EARLY == (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 21, 22, 24, 25, 46, 47)
q = db._get("check_q1")
t = db._get("q1_truth")
eligible = (q["reason"] != "before") & (q["Irms"] > 0.1)
c = np.where(
    eligible & (q["Vrms"] < 2), 0, np.where(eligible & (q["Vrms"] > 40) & (q["active"] > 5), 1, -1)
)
np.testing.assert_array_equal(c, t["y"])
seen = []
for f in range(6):
    tr = db._q1("train", f)
    te = db._q1("test", f)
    assert not set(t["unit"][tr]) & set(t["unit"][te])
    ix = te[:, None] + np.arange(-4, 1)
    assert (ix >= 0).all() and (t["unit"][ix] == t["unit"][te, None]).all()
    seen.extend(te)
assert len(set(seen)) == len(seen) == 2106
q = db._get("q2_truth")
assert not set(q["h"][q["split"] == "source"]) & set(q["h"][q["split"] != "source"])
assert all(len(set(q["dev_fold"][q["h"] == v])) == 1 for v in set(q["h"]))
a = db._get("q6a_truth")
assert np.array_equal(a["uid"], np.arange(len(a["uid"])))
z = db._get("check_q6a")
assert np.array_equal(z["uid"], a["uid"])
valid = z["age"].max(1) <= 16
np.testing.assert_array_equal(valid, a["long_ok"])
y = q["y"][a["row"]]
early = (a["p0"] >= 0.5) != y
late = (a["p1"] >= 0.5) != y
np.testing.assert_array_equal(a["gain"], early.astype(int) - np.where(valid, late, early))
assert len(set(q["h"][a["row"][a["main"]]])) == 15
err = {}
for region in ("fit", "tune", "confirm", "PTgrid", "PTnew", "DE"):
    v = db._get("q3_" + region)
    seq = db._get("day_" + region)["net"]
    truth = db._get("q3_truth_" + region)
    slot = v["slot"].astype(int)
    assert slot.min() >= 17 and slot.max() + 3 < 48
    idx = np.arange(len(slot))
    np.testing.assert_allclose(seq[idx // 12, slot], v["x"][:, 0], atol=1e-5)
    if region != "DE":
        pv = db._get("check_q3_" + region)["pv"]
        err[region] = float(np.max(abs(truth["target"] - v["x"][:, 0] - pv)))
        assert err[region] < 1e-5
    else:
        assert np.isfinite(truth["target"]).sum() == 45475
        assert np.isfinite(truth["lower"][truth["charging"]]).all()
        fif = db._get("q6_de_query")["fine"]
        added = db._get("check_q3_DE")["extended"]
        np.testing.assert_allclose(added[:, 0], 2 * np.diff(fif).ravel(), atol=1e-5)
        np.testing.assert_allclose(fif.sum(1), v["x"][:, 0], atol=1e-5)
    if region in ("DE", "PTgrid"):
        assert not set(truth["h"][truth["fold"] == 0]) & set(truth["h"][truth["fold"] == 1])
for line in "ABE":
    zones = db.network("Q4", line)["zones"]
    for split in ("fit", "val", "out"):
        x = db._get("check_q4_" + line + "_" + split)
        z = db.labels("Q4", split, line=line)
        np.testing.assert_array_equal([zones[k] for k in x["end1"]], z)
        assert len(z) == 12 * len(set(db.groups("Q4", split, line=line)))
        if split == "out":
            assert (np.bincount(z) == 800).all()
assert db._get("q4_truth_E_out")["archived_plus"].shape == (4800,)
assert db.score("Q4", db._get("q4_truth_E_out")["archived_plus"], "E")["correct"] == 4419
worlds = 0
for line in "ABEF":
    for split in ("train", "dev", "test", "coil"):
        groups = db.groups("Q5", split, line=line)
        y = db.labels("Q5", split, line=line)
        cts = np.bincount(groups)
        assert (cts == (2 if split in ("train", "dev") else 1)).all()
        if split in ("train", "dev"):
            assert (np.bincount(groups, weights=y["distinct"]) == 1).all()
        worlds += len(cts)
assert worlds == 56000
print(
    json.dumps(
        dict(
            q1_scored=len(seen),
            q2_rows=len(q["y"]),
            q6a=len(a["row"]),
            net_residual_kWh=err,
            q4_zone_checks=56160,
            q5_worlds=worlds,
            de_half_MAE=db.score("Q3", db.reference("Q3", "DE", policy="half"), "DE")["MAE"],
        ),
        indent=2,
    )
)
