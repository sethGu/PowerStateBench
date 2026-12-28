"""TOS: deterministic engineering samples. No training or measurement synthesis."""

from pathlib import Path
import numpy as np
import json
from .physics import bind4, bind5, pairs, apply, Neutral
from .storage import digest, manifest, write


def seed_for(task, line, split):
    if task == "Q4" and line in tuple("ABCDE"):
        j = ("fit", "val", "out").index(split)
        if line == "D":
            return 845101 + j
        if line == "E":
            return 917411 + j
        return (13471, 21101, 583016)[j] + 100000 * "ABC".index(line)
    if task == "Q5" and line in tuple("ABEF"):
        return 17740 + ("train", "dev", "test", "coil").index(split)
    raise ValueError("unsupported simulator or feeder")


def _config(dataset, task, line):
    name = line if task == "Q4" else ("AB" if line in "AB" else "EF")
    files = [
        f / "networks" / ("solver_" + task + "_" + name + ".json") for f in dataset.parts.values()
    ]
    path = next((x for x in files if x.exists()), None)
    if path is None:
        raise FileNotFoundError("missing solver topology")
    cfg = json.loads(path.read_text())
    values = (
        dict(cfg["tree"]),
        dict(cfg["lines"]),
        {k: complex(a, b) for k, a, b in cfg["loads"]},
        cfg["zones"],
        list(map(tuple, cfg["meter"])),
        cfg["V"],
        cfg["capother"],
    )
    return values, digest(path)


def _four(cfg, n, seed):
    world, observe = bind4(cfg)
    obs = []
    target = []
    for b in range(n):
        r = np.random.default_rng([seed, 4, b])
        for z in range(6):
            for high in (0, 1):
                zz = int(r.choice(pairs(z, (b + z + high) % 2)))
                p, q = r.choice(3, 2, replace=False)
                R = 10 ** r.uniform(*[(0, 1.5), (1.5, 3.3)][high], size=2)
                x, _, _, _ = observe(world(r, z, zz), p, q, *R, 0, True)
                obs.append(x[:, :2])
                target.append(z)
    order = np.random.default_rng([seed, 4, 501]).permutation(len(obs))
    return np.stack(obs)[order], {}, dict(zone=np.array(target)[order]), order // 12


def _five(cfg, g, n, seed, split):
    world, _ = bind5(cfg)
    tree, lines, _, _, meter, _, _ = cfg
    side = int(g in "BF")
    root = meter[2 * side][1]

    def below(v):
        while v is not None:
            if v == root:
                return True
            v = tree[v]
        return False

    nodes = [v for v in lines if below(v)]
    lengths = np.array([lines[v]["length"] for v in nodes])
    obs = []
    points = []
    for b in range(n):
        rng = np.random.default_rng([seed, ord(g), b])
        a, c = rng.choice(nodes, 2, p=lengths / lengths.sum())
        u, v = rng.uniform(0.0001, 0.9999, 2)
        p, q = rng.choice(3, 2, replace=False)
        r1, r2 = 10 ** rng.uniform(-1, 3, 2)
        state = world(Neutral(rng, split != "coil"), 0, 0, (int(a), u, int(c), v))
        pre = state[1][..., 0]
        before = apply(state, [p], [r1], True)[0]
        both = apply(state, [p, q + 3], [r1, r2], True)[0]
        same = apply(state, [p, q], [r1, r2], True)[0]
        obs.append(np.stack([pre, before, both, same])[:, 2 * side : 2 * side + 2])
        points.append((a, u, c, v))
    order = np.random.default_rng([seed, ord(g), 982]).permutation(n)
    if split in ("train", "dev"):
        ix = np.tile(order, 2)
        distinct = np.repeat([0, 1], n)
    else:
        ix = order
        count = 3000 if split == "test" else 1000
        frozen = np.random.default_rng([seed, ord(g), 982]).permutation(count)
        assignments = (
            np.random.default_rng([99262, ord(g), int(split == "coil")]).permutation(count) % 2
        )
        distinct = assignments[np.argsort(frozen)[ix]]
    stage = np.stack(obs)
    x = np.stack((stage[ix, 0], stage[ix, 1], stage[ix, 3 - distinct]), axis=1)
    a, u, c, v = np.asarray(points)[ix].T
    return (
        x,
        dict(node1=a.astype(int), f1=u),
        dict(
            distinct=distinct,
            node2=np.where(distinct, c, a).astype(int),
            f2=np.where(distinct, v, u),
        ),
        ix,
    )


def generate(dataset, task, line, output, *, split=None, size="tiny", seed=None):
    """Emit new local simulations. Q4 units are 12-event blocks. Q5 units are worlds."""
    if not __debug__:
        raise RuntimeError("solver checks require assertions")
    if split is None:
        split = "fit" if task == "Q4" else "train"
    default = seed_for(task, line, split)
    seed = default if seed is None else seed
    if type(seed) != int or not 0 <= seed < 2**32:
        raise ValueError("invalid seed")
    full = (
        dict(fit=1000, val=240 if line == "A" else 120, out=400)
        if task == "Q4"
        else dict(train=8000, dev=2000, test=3000, coil=1000)
    )[split]
    units = {"tiny": 1 if task == "Q4" else 4, "small": 4 if task == "Q4" else 16, "full": full}[
        size
    ]
    cfg, sha = _config(dataset, task, line)
    dest = Path(output).resolve()
    if any(dest.is_relative_to(v) for v in dataset.parts.values()):
        raise ValueError("keep generated samples outside inputs")
    dest.mkdir(parents=True, exist_ok=False)
    x, inputs, targets, group = (
        _four(cfg, units, seed) if task == "Q4" else _five(cfg, line, units, seed, split)
    )
    if not np.isfinite(x).all():
        raise ArithmeticError("solver returned invalid phasors")
    write(dest, "inputs", re=x.real, im=x.imag, **inputs)
    write(dest, "labels", group=group, **targets)
    info = dict(
        version="0.2.0rc1",
        task=task,
        line=line,
        split=split,
        size=size,
        seed=seed,
        units=units,
        topology_sha256=sha,
        rows=len(x),
        shape=list(x.shape),
        numpy=np.__version__,
        scope="new simulation, line-local order, never a recovered original",
    )
    (dest / "generation.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    manifest(dest)
    return info
