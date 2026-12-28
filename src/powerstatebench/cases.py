"""Read caller-supplied network cases as text, without importing third-party code."""

import ast, csv, re, json
from pathlib import Path
import numpy as np
from .measurements import require_raw
from .build import stamp


def case(raw, output, line, *, materialize=False):
    if line not in ("C", "D"):
        raise ValueError("use C or D")
    raw = Path(raw)
    require_raw(line, raw)
    tree = {1: None}
    lines = {}
    loads = {}
    if line == "C":
        text = (raw / "cigre_networks.py").read_text(encoding="utf8")
        zones = [[2, 3], [4, 5], [6], [8], [7], [9, 10, 11]]
        meter = [(1, 2), (3, 8), (3, 4), (5, 6), (8, 7), (8, 9)]
        V = 20000 / np.sqrt(3)
        capother = 0
        # First ten cable entries, including branch 3-8. Reorient from node 1.
        start = text.index("length_km = [2.82")
        lengths = ast.literal_eval(text[start:].split("=", 1)[1].splitlines()[0].strip())
        cable = ast.literal_eval(
            next(
                r.split("=", 1)[1].strip()
                for r in text.splitlines()
                if "line_data =" in r and "CABLE" not in r and "151.1749" in r
            )
        )
        edges = [tuple(map(int, v)) for v in re.findall(r'"Line (\d+)-(\d+)"', text[start:])[:10]]
        while len(lines) < len(lengths):
            before = len(lines)
            for (p, n), l in zip(edges, lengths):
                if n in tree:
                    p, n = n, p
                if p in tree and n not in tree:
                    tree[n] = p
                    lines[n] = dict(
                        length=l,
                        r=cable["r_ohm_per_km"] * l,
                        x=cable["x_ohm_per_km"] * l,
                        r0=0.817 * l,
                        x0=1.598 * l,
                        bch=47.49e-6 * l,
                        b0ch=47.49e-6 * l,
                    )
            if len(lines) == before:
                raise ValueError("invalid cable tree")
        for node, power, factor in re.findall(
            r"create_load_from_cosphi\(net_cigre_mv, buses\[(\d+)\], ([.\d]+), ([.\d]+),", text
        ):
            n = int(node) + 1
            if n not in lines:
                continue
            pf = float(factor)
            loads[n] = loads.get(n, 0j) + float(power) * 1e6 * complex(pf, -np.sqrt(1 - pf**2)) / (
                3 * V**2
            )
    else:
        text = (raw / "case33bw.m").read_text(encoding="utf8")

        def arr(key):
            rows = text.split("mpc." + key + " = [", 1)[1].split("];", 1)[0].splitlines()[1:]
            return np.array(
                [list(map(float, r.split(";")[0].split())) for r in rows if r.split(";")[0].strip()]
            )

        buses = arr("bus")
        br = arr("branch")
        br = br[br[:, 10] == 1]
        V = 12660 / np.sqrt(3)
        capother = 0.001
        zones = [
            [2, 3],
            list(range(19, 23)),
            [23, 24, 25],
            [4, 5, 6],
            list(range(7, 19)),
            list(range(26, 34)),
        ]
        meter = [(1, 2), (3, 4), (2, 19), (3, 23), (6, 7), (6, 26)]
        for n, _, p, q, *rest in buses[1:]:
            loads[int(n)] = 1000 * complex(p, -q) / (3 * V**2)
        for p, n, r, x, *rest in br:
            tree[int(n)] = int(p)
            l = abs(complex(r, x))
            b = 0.0004 * l / np.linalg.norm(br[:, 2:4], axis=1).sum()
            lines[int(n)] = dict(length=l, r=r, x=x, r0=3 * r, x0=3 * x, bch=b, b0ch=b)
    if sorted(lines) != sorted(sum(zones, [])):
        raise ValueError("case mismatch")
    cfg = dict(
        tree=list(tree.items()),
        lines=list(lines.items()),
        loads=[[n, y.real, y.imag] for n, y in loads.items()],
        zones=zones,
        meter=meter,
        V=V,
        capother=capother,
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    p = root / "networks"
    p.mkdir()
    (p / f"solver_Q4_{line}.json").write_text(json.dumps(cfg, indent=1))
    nominal = dict(
        meters=meter[:2],
        V_phase=V,
        branches={
            v: dict(
                parent=tree[v],
                line={k: c for k, c in l.items() if k != "length"},
                Y=[loads.get(v, 0j).real, loads.get(v, 0j).imag],
            )
            for v, l in lines.items()
        },
    )
    (p / f"Q4_{line}.json").write_text(json.dumps(nominal, indent=1))
    with (p / "zones.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["grid", "end", "zone"])
        for z, nodes in enumerate(zones):
            for v in nodes:
                writer.writerow([line, v, z])
    stamp(root, "case" + line)
    if materialize:
        from .api import Dataset
        from .tos import _four, _config, seed_for
        from .storage import write
        import hashlib

        frozen = json.loads(Path(__file__).with_name("CD-hashes.json").read_text())
        checks = {}
        cfg, _ = _config(Dataset(root), "Q4", line)
        for tag, n in [("fit", 1000), ("val", 120), ("out", 400)]:
            v, _, targets, group = _four(cfg, n, seed_for("Q4", line, tag))
            expected = frozen[line + tag]
            ordered = np.column_stack([targets["zone"], group]).astype("<i8")
            if hashlib.sha256(ordered.tobytes()).hexdigest() != expected["labels"]:
                raise ValueError("zone or block order mismatch")
            checks[tag] = dict(
                labels_match=True,
                phasors_exact=hashlib.sha256(v.astype("<c16").tobytes()).hexdigest()
                == expected["phasors"],
            )
            write(root, f"q4_{line}_{tag}", re=v.real, im=v.imag)
            write(root, f"q4_truth_{line}_{tag}", zone=targets["zone"], block=group)
        (root / "comparison.json").write_text(json.dumps(checks, indent=2))
        stamp(root, "case" + line)
    return str(root)
