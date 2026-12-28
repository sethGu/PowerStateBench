"""Named input views, separate labels, reference predictions and frozen metrics."""

from pathlib import Path
import csv, json, os, re
import numpy as np
from . import metrics, __version__
from .storage import read, verify
from ._frozen import one

EARLY = (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 21, 22, 24, 25, 46, 47)
REGIONS = ("fit", "tune", "confirm", "DE", "PTgrid", "PTnew")
VIEWS = {
    "AU": ["confirm"],
    "DE": ["DE"],
    "PT_local": ["PTgrid", "PTnew"],
    "PT_transfer": ["PTgrid", "PTnew"],
    "DE_query": ["DE"],
}


def records(fields):
    return [dict(zip(fields, row)) for row in zip(*fields.values())]


def merged(parts, sort=None):
    arrays = {
        k: np.concatenate([p[k] for p in parts]) for k in parts[0] if all(k in p for p in parts)
    }
    if sort:
        ix = np.argsort(arrays[sort])
        if len(set(arrays[sort])) != len(ix):
            raise ValueError("duplicate key")
        return {k: v[ix] for k, v in arrays.items()}
    return arrays


class Dataset:
    def __init__(self, root=None, *, allow_partial=False):
        self.base = Path(root or os.environ.get("POWERSTATEBENCH_DATA", "./data")).resolve()
        self.parts = {}
        self.partial = allow_partial
        for path in (
            [self.base]
            if (self.base / "version.json").exists()
            else sorted(self.base.glob("*/version.json"))
        ):
            folder = path.parent if path.name == "version.json" else path
            meta = json.loads((folder / "version.json").read_text(encoding="utf8"))
            key = meta["component"]
            if meta["version"] != __version__ or key in self.parts:
                raise ValueError("version or component conflict")
            self.parts[key] = folder
        if not __debug__:
            raise RuntimeError("Assertions required")
        if not self.parts:
            raise FileNotFoundError("pass a component directory or a parent containing components")
        if (
            ("local" in self.parts and set(self.parts) & {"australia", "cases", "caseC", "caseD"})
            or ("core" in self.parts and "uk" in self.parts)
            or ("cases" in self.parts and set(self.parts) & {"caseC", "caseD"})
        ):
            raise ValueError("duplicate local sources")

    def verify(self):
        return {k: verify(v) for k, v in self.parts.items()}

    def sources(self):
        return {
            k: (p / "NOTICE.md").read_text(encoding="utf8")
            if (p / "NOTICE.md").exists()
            else "Local restricted input. Consult SOURCES.md."
            for k, p in self.parts.items()
        }

    def files(self, name):
        if not re.fullmatch("[a-zA-Z0-9_]+", name):
            raise ValueError("invalid table")
        return [
            v / "data" / (name + ".parquet")
            for v in self.parts.values()
            if (v / "data" / (name + ".parquet")).is_file()
        ]

    def _get(self, name, cols=None):
        paths = self.files(name)
        if not paths:
            raise FileNotFoundError("missing component for " + name)
        parts = [read(f, cols) for f in paths]
        if len(parts) == 1:
            return parts[0]
        if name.startswith(("q2_", "q6a_")):
            return merged(parts, "row" if name.startswith("q2_") else "uid")
        raise ValueError("duplicate view " + name)

    def _appliance(self, wait, *, index_only=False):
        a = self._get("q2_truth", ["row", "split"] if index_only else None)
        if "core" not in self.parts:
            raise ValueError("core component required")
        if not self.partial and len(a["row"]) != 11040:
            raise ValueError("use the complete 0.2.0rc1 core component for Q2/Q6a")
        if not wait:
            return a
        z = self._get("q6a_truth", ["uid", "row"] if index_only else None)
        ix = np.searchsorted(a["row"], z["row"])
        if not np.array_equal(a["row"][ix], z["row"]):
            raise ValueError("Q6 alignment")
        return {**z, **{k: v[ix] for k, v in a.items()}}

    def _q1(self, split, fold):
        if split not in ("train", "test") or (fold not in range(6) and fold is not None):
            raise ValueError("Q1 split/fold")
        z = self._get("q1_splits")
        ix = np.flatnonzero(
            (z["role"] == split) & ((z["fold"] == fold) if fold is not None else True)
        )
        return z["row"][ix[np.lexsort((z["position"][ix], z["fold"][ix]))]]

    def q1_rows(self):
        ix = self._q1("test", None)
        return records({k: v[ix] for k, v in self._get("q1_truth").items()})

    def _pv_index(self, task, r, split, fold, *, index_only=False):
        if r not in REGIONS or (task == "DE_query" and r != "DE"):
            raise ValueError("region")
        z = self._get("q3_truth_" + r, ["fold"] if index_only else None)
        keep = np.ones(len(z["fold"]), bool)
        if r in REGIONS[:3]:
            if split != dict(fit="train", tune="dev", confirm="test")[r]:
                raise ValueError("AU split")
        elif split not in ("train", "test"):
            raise ValueError("split")
        elif r == "DE" or (task == "Q3" and r == "PTgrid" and fold is not None):
            if fold not in (0, 1):
                raise ValueError("fold 0/1 required")
            keep = (z["fold"] == fold) == (split == "test")
        elif task == "Q6p":
            if fold not in (0, 1) or ((int(r == "PTnew") == fold) != (split == "test")):
                raise ValueError("PT batch fold")
        elif fold is not None or (r == "PTgrid") != (split == "train"):
            raise ValueError("PTgrid to PTnew")
        return np.flatnonzero(keep), z

    def _batch(self, task, split, fold=None, region=None, line=None, hz=10000, ms=20, truth=False):
        if task == "Q1":
            if fold is None or hz not in (10000, 1000000) or ms not in (20, 100):
                raise ValueError("fold, Hz or ms")
            ix = self._q1(split, fold)
            if truth:
                return self._get("q1_truth")["y"][ix]
            a = self._get("q1_10k" if hz == 10000 else "q1_1m")["current"]
            return np.arange(len(ix)), {
                "C3": a[ix[:, None] + np.arange(1 - ms // 20, 1)].reshape(len(ix), -1)
            }
        if task in ("Q2", "Q6a") and split in ("train", "test"):
            z = self._appliance(task == "Q6a", index_only=not truth)
            ix = np.flatnonzero((z["split"] == "source") == (split == "train"))
            if truth:
                return (
                    z["y"][ix] if task == "Q2" else {k: z[k][ix] for k in ("y", "gain") if k in z}
                )
            a = self._get("q2_inputs")
            j = np.searchsorted(a["row"], z["row"][ix])
            if np.any(j >= len(a["row"])) or not np.array_equal(a["row"][j], z["row"][ix]):
                raise ValueError("Q2 order mismatch")
            return ix, {k: a[k][j] for k in ("watts", "week_seconds")}
        if task in ("Q3", "Q6p", "DE_query"):
            ix, z = self._pv_index(task, region, split, fold, index_only=not truth)
            if truth:
                return z["target"][ix]
            w = self._get("q3_" + region)
            seq = self._get("day_" + region)["net"]
            if task == "Q6p":
                fields = {
                    "early": w["x"][np.ix_(ix, EARLY)],
                    "history": seq[
                        ix[:, None] // 12, w["slot"][ix, None].astype(int) + np.arange(-17, 1)
                    ],
                }
            else:
                fields = {"x": w["x"][ix], "day_seq": seq[ix // 12]}
            return ix, fields
        if task in ("Q4", "Q5"):
            if task == "Q4":
                if line not in tuple("ABCDE") or split not in ("fit", "val", "out"):
                    raise ValueError("Q4 line/split")
            elif line not in tuple("ABEF") or split not in ("train", "dev", "test", "coil"):
                raise ValueError("Q5 line/split")
            key = task.lower() + ("_truth_" if truth else "_") + line + "_" + split
            v = self._get(key)
            if truth:
                return v["zone"] if task == "Q4" else {k: v[k] for k in ("distinct", "node2", "f2")}
            f = {"phasors": (v["re"] + 1j * v["im"]).reshape(-1, 2 if task == "Q4" else 3, 2, 2, 3)}
            if task == "Q5":
                f.update(node1=v["node1"], f1=v["f1"])
            return v.get("id", np.arange(len(v["re"]))), f
        raise ValueError("unknown task or split")

    def inputs(self, task, split, **kw):
        """Return (alignment positions, allowed observations). Never train on positions."""
        return self._batch(task, split, truth=False, **kw)

    def labels(self, task, split, **kw):
        """Reference targets in input order. Evaluation-only outside training."""
        return self._batch(task, split, truth=True, **kw)

    def groups(self, task, split, **kw):
        """Grouping only. Do not feed this output to models."""
        if task == "Q1":
            return self._get("q1_truth")["unit"][self._q1(split, kw.get("fold"))]
        if task in ("Q2", "Q6a"):
            if split not in ("train", "test"):
                raise ValueError("split")
            z = self._appliance(task == "Q6a")
            take = (z["split"] == "source") == (split == "train")
            return {k: v[take] for k, v in z.items() if k in ("h", "dev_fold", "split")}
        if task in ("Q3", "Q6p", "DE_query"):
            ix, z = self._pv_index(task, kw["region"], split, kw.get("fold"))
            return z["h"][ix]
        if task == "Q4":
            return self._get("q4_truth_" + kw["line"] + "_" + split)["block"]
        if task == "Q5":
            x = self.inputs(task, split, **kw)[1]["phasors"]
            return np.unique(x[:, :2].reshape(len(x), -1), axis=0, return_inverse=True)[1].ravel()
        raise ValueError(task)

    def network(self, task, line):
        if task not in ("Q4", "Q5") or line not in tuple("ABCDEF"):
            raise ValueError("task/line")
        name = task + "_" + line + (".json" if task == "Q4" else ".csv")
        for p in self.parts.values():
            path = p / "networks" / name
            if path.exists():
                if task == "Q5":
                    with path.open(encoding="utf-8-sig") as f:
                        return list(csv.DictReader(f))
                with (p / "networks/zones.csv").open(encoding="utf-8-sig") as f:
                    zones = {
                        int(r["end"]): int(r["zone"])
                        for r in csv.DictReader(f)
                        if r["grid"] == line
                    }
                return dict(json.loads(path.read_text(encoding="utf-8-sig")), zones=zones)
        raise FileNotFoundError(name)

    def later(self, task, mask, *, region=None, late=3):
        if task == "Q6a":
            z = self._get("q6a_later")
            idx = np.flatnonzero(one(mask, len(z["uid"]), True))
            return idx, z["watts"][idx]
        if task == "DE_query" and region == "DE" and late in (1, 2):
            z = self._get("q6_de_query")["fine" if late == 1 else "plug"]
            ix = np.flatnonzero(one(mask, len(z), True))
            return ix, z[ix]
        if task != "Q6p" or region not in REGIONS or late != 3:
            raise ValueError("query mode")
        slots = self._get("q3_" + region, ["slot"])["slot"].astype(int)
        ix = np.flatnonzero(one(mask, len(slots), True))
        return ix, self._get("day_" + region)["net"][
            ix[:, None] // 12, slots[ix, None] + np.arange(1, 4)
        ]

    def pvref(self, r):
        if r not in REGIONS:
            raise ValueError("region")
        z = self._get("q3_truth_" + r)
        ref = {k: z[k] for k in ["lower", "charging"] if k in z}
        for key in ["charge", "pv", "close", "visible", "scaled"]:
            name = "pairs_" + r + "_" + key
            if self.files(name):
                pair = self._get(name)
                ref[key] = np.stack([pair["hi"], pair["lo"]])
        return z["h"], z["target"], ref

    def pv_events(self, view, late):
        if view not in VIEWS or late not in ((1, 2) if view == "DE_query" else (3,)):
            raise ValueError("view/late")
        ref = [self.pvref(r) for r in VIEWS[view]]
        return (
            np.concatenate([t[0] for t in ref]),
            np.concatenate([t[1] for t in ref]),
            self._get("q6p_" + view + str(late)),
        )

    def q5_lines(self):
        lines = [l for l in "ABEF" if self.files("q5_" + l + "_test")]
        if len(lines) != 4 and not self.partial:
            raise ValueError("Q5 requires core and urban")
        if not lines:
            raise FileNotFoundError("no Q5")
        return lines

    def eligibility(self):
        """Q6a evaluation mask, for organizer use after the selector is frozen."""
        return self._appliance(True)["main"].copy()

    def table(self, key):
        if key.startswith("private_eval/Q2/"):
            return records(self._appliance(False))
        if key.startswith("private_eval/Q6/appliance/"):
            t = self._appliance(True)
            t["uid"] = np.arange(len(t["uid"]))
            return records(t)
        if key.startswith("private_eval/Q4/"):
            return records({"label": self._get("q4_truth_" + key.split("/")[2] + "_out")["zone"]})
        if key.startswith("inputs/Q5/"):
            return self.network("Q5", key.split("/")[-1][0])
        if key.startswith("private_eval/Q5/answers/"):
            return self._answers5(Path(key).stem)
        raise ValueError("unknown table")

    def _answers5(self, split):
        if split not in ("test", "coil"):
            raise ValueError("Q5 split")
        rows = []
        for l in self.q5_lines():
            z = self._get("q5_truth_" + l + "_" + split)
            rows.extend({k: str(v) for k, v in r.items()} | {"grid": l} for r in records(z))
        return rows

    def reference(self, task, view=None, late=3, policy="fixed_all"):
        """Frozen prediction vectors and decisions for replay. Never model inputs."""
        if task == "Q1":
            return self._get("q1_truth")["alarm"][self._q1("test", None)]
        if task == "Q2":
            a = self._appliance(False)
            if "Mix" not in a:
                raise ValueError("UK source recipe has no archived predictions")
            return a["Mix"][a["split"] != "source"]
        if task == "Q3" and view in REGIONS[2:]:
            if view == "DE" and policy == "half":
                return self._get("check_q3_DE", ["half"])["half"]
            if policy != "fixed_all":
                raise ValueError("Q3 reference policy")
            data = self._get("q3_truth_" + view)
            if "reference" not in data:
                raise ValueError("source recipe has no archived predictions")
            return data["reference"]
        if task == "Q4" and view in tuple("ABCDE"):
            data = self._get("q4_truth_" + view + "_out")
            if "Blend" not in data:
                raise ValueError("reconstruction has no archived predictions")
            return data["Blend"]
        if task == "Q5":
            return [
                {k: r[k] for k in ("id", "continue_search", "node_hat", "f_hat")}
                for r in self._answers5(view)
            ]
        if task == "Q6a":
            return self._appliance(True)["main"]
        if task == "Q6p":
            return self.pv_events(view, late)[2][policy]
        raise ValueError("no historical reference")

    def score(self, task, prediction, view=None, *, late=3, cut=None):
        if task == "Q1":
            return metrics.score1(self, prediction)
        if task == "Q2":
            if cut is None:
                raise ValueError("threshold required")
            out = metrics.score2(self, prediction, cut)
        elif task == "Q3" and view in REGIONS[2:]:
            return metrics.score3(self, view, prediction)
        elif task == "Q4" and view in tuple("ABCDE"):
            out = metrics.score4(self, view, prediction)
            if "case" + view in self.parts:
                out["scope"] = "locally generated line"
            if view == "E":
                out["scope"] = "reconstruction, archived predictions only for historical comparison"
            return out
        elif task == "Q5":
            out = metrics.score5(self, view, prediction)
        elif task == "Q6a":
            if "p0" not in self._appliance(True):
                raise ValueError("UK raw inputs lack frozen classifier outputs")
            out = metrics.score6a(self, prediction)
        elif task == "Q6p":
            return metrics.score6p(self, view, late, prediction)
        else:
            raise ValueError("unsupported task/view")
        if task in ("Q2", "Q6a") and len(self._appliance(False)["row"]) != 11040:
            out["scope"] = "subset without UK-DALE, not the frozen aggregate"
        if task == "Q5" and len(self.q5_lines()) != 4:
            out["scope"] = "component diagnostic only"
        return out
