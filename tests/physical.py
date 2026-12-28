import numpy as np, json
from powerstatebench import Dataset, generate
from powerstatebench.storage import read, verify, digest
from pathlib import Path
import sys

db = Dataset(sys.argv[1])
root = Path(sys.argv[2])
records = []
for task, lines in [("Q4", "ABCDE" if "--full" in sys.argv else "ABE"), ("Q5", "ABEF")]:
    for line in lines:
        for split in ["fit", "val", "out"] if task == "Q4" else ["train", "dev", "test", "coil"]:
            p = root / (task + line + split)
            meta = generate(db, task, line, p, split=split)
            generate(db, task, line, p.with_name(p.name + "2"), split=split)
            assert (
                digest(p / "SHA256SUMS") == digest(p.with_name(p.name + "2") / "SHA256SUMS")
                and verify(p) == 3
            )
            a = read(p / "data/inputs.parquet")
            t = read(p / "data/labels.parquet")
            x = (a["re"] + 1j * a["im"]).reshape(meta["shape"])
            y = db.labels(task, split, line=line)
            ix, f = db.inputs(task, split, line=line)
            v = f["phasors"]
            if task == "Q4":
                count = len(v) // 12
                order = np.random.default_rng([meta["seed"], 4, 501]).permutation(len(v))
                idx = np.argsort(order)[
                    np.random.default_rng([meta["seed"], 4, 501]).permutation(len(x))
                ]
                assert np.array_equal(t["zone"], y[idx])
                delta = float(np.max(abs(v[idx] - x)))
            else:
                idx = [
                    np.where(
                        (f["node1"] == node) & np.isclose(f["f1"], frac, rtol=0, atol=1.0e-13)
                    )[0]
                    for node, frac in zip(a["node1"], a["f1"])
                ]
                assert all(len(j) == (2 if split in ("train", "dev") else 1) for j in idx)
                delta = float(max(abs(x[k, :2] - v[j[0], :2]).max() for k, j in enumerate(idx)))
                if split in ("train", "dev", "test", "coil"):
                    ordered = [
                        next(l for l in j if y["distinct"][l] == t["distinct"][k])
                        for k, j in enumerate(idx)
                    ]
                    assert np.array_equal(y["node2"][ordered], t["node2"]) and np.allclose(
                        y["f2"][ordered], t["f2"]
                    )
                    delta = max(delta, float(np.max(abs(v[ordered] - x))))
            print(task, line, split, delta, flush=True)
            assert delta < 1e-4
            records.append(
                dict(
                    task=task,
                    line=line,
                    split=split,
                    rows=len(x),
                    max_abs=delta,
                    hash=digest(p / "SHA256SUMS"),
                )
            )
(root / "results.json").write_text(json.dumps(records, indent=2))
