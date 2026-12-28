"""Offline commands, plus an opt-in fetcher for pinned upstream resources."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from . import Dataset, generate, TASKS, __version__
from .storage import verify, digest


def install_data(archive, target, expected):
    import zipfile

    if digest(archive) != expected.lower():
        raise ValueError("bad archive digest")
    root = Path(target).resolve()
    root.mkdir(exist_ok=False, parents=True)
    with zipfile.ZipFile(archive) as z:
        if sum(m.file_size for m in z.infolist()) > 4 * 1024**3:
            raise ValueError("archive too large")
        for member in z.infolist():
            parts = Path(member.filename).parts
            if (
                not parts
                or len(parts) > 2
                or any(c in member.filename for c in ("\\", ":", ".."))
                or (len(parts) == 2 and parts[0] not in ("data", "networks"))
            ):
                raise ValueError("unexpected member")
            dest = (root / member.filename).resolve()
            if not dest.is_relative_to(root):
                raise ValueError("unsafe path")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("xb") as f, z.open(member) as r:
                for block in iter(lambda: r.read(1 << 20), b""):
                    f.write(block)
    return {"verified_files": verify(root)}


def download(key, folder):
    from urllib.request import urlopen
    from .measurements import matches

    catalog = json.loads(Path(__file__).with_name("sources.json").read_text())
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, row in catalog[key].items():
        target = folder / name
        if target.exists():
            if digest(target) != row["sha256"] and not (
                "weather_sha256" in row and matches(target.read_bytes(), row)
            ):
                raise ValueError("unexpected existing " + name)
            continue
        with urlopen(row["url"], timeout=60) as response:
            if not response.url.startswith("https://"):
                raise ValueError("insecure redirect")
            blob = response.read(int(row["bytes"]) + (8192 if "weather_sha256" in row else 1))
        if not matches(blob, row):
            raise ValueError("upstream revision differs: " + name)
        with target.open("xb") as f:
            f.write(blob)
    return {"verified": len(catalog[key])}


def run(a):
    if a.command == "list":
        return TASKS
    if a.command == "install-data":
        return install_data(a.archive, a.out, a.sha256)
    if a.command == "download":
        if not a.accept_terms:
            raise ValueError("review upstream licenses and pass --accept-terms")
        return download(a.source, a.out)
    if a.command == "build":
        if not __debug__:
            raise ValueError("assertions required for conversion")
        if a.materialize and a.component not in ("C", "D"):
            raise ValueError("materialize supports C/D")
        if a.component in ("AU", "UK"):
            from .measurements import australian, british

            return (australian if a.component == "AU" else british)(a.source, a.out)
        if a.component in ("C", "D"):
            from .cases import case

            return case(a.source, a.out, a.component, materialize=a.materialize)
        from .build import build

        return build(a.source, a.out, a.component, reconstruction=a.reconstruction)
    b = Dataset(a.data, allow_partial=a.partial)
    if a.command == "verify":
        return b.verify()
    if a.command == "sources":
        return b.sources()
    if a.command == "generate":
        return generate(b, a.task, a.line, a.out, split=a.split, size=a.size, seed=a.seed)
    if a.command == "read":
        ix, f = b.inputs(
            a.task, a.split, line=a.line, region=a.region, fold=a.fold, hz=a.hz, ms=a.ms
        )
        return {"rows": len(ix), "input_shapes": {k: v.shape for k, v in f.items()}}
    if a.reference:
        p = b.reference(a.task, a.view, a.late, a.policy)
    elif a.task == "Q5":
        with open(a.prediction, encoding="utf-8-sig", newline="") as f:
            p = list(csv.DictReader(f))
    else:
        p = np.load(a.prediction, allow_pickle=False)
    return b.score(a.task, p, view=a.view, cut=a.cut, late=a.late)


def main():
    parser = argparse.ArgumentParser(prog="powerstatebench")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--data", help="component folder or parent of components")
    parser.add_argument("--partial", action="store_true", help="component diagnostics only")
    sub = parser.add_subparsers(dest="command", required=True)
    for k in ("list", "sources", "verify"):
        sub.add_parser(k)
    a = sub.add_parser("install-data")
    a.add_argument("archive")
    a.add_argument("--out", required=True)
    a.add_argument("--sha256", required=True)
    a = sub.add_parser("download")
    a.add_argument("source", choices=["C", "D", "AU"])
    a.add_argument("--accept-terms", action="store_true")
    a.add_argument("--out", required=True)
    a = sub.add_parser("build")
    a.add_argument(
        "component",
        choices=["C", "D", "AU", "UK", "core", "urban", "local", "cases", "uk", "australia"],
    )
    a.add_argument("--source", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--reconstruction")
    a.add_argument(
        "--materialize", action="store_true", help="C/D only: simulate all splits locally"
    )
    a = sub.add_parser("generate")
    a.add_argument("task", choices=["Q4", "Q5"])
    a.add_argument("--line", required=True)
    a.add_argument("--split")
    a.add_argument("--seed", type=int)
    a.add_argument("--size", choices=["tiny", "small", "full"], default="tiny")
    a.add_argument("--out", required=True)
    a = sub.add_parser("read")
    a.add_argument("task")
    a.add_argument("split")
    a.add_argument("--line")
    a.add_argument("--fold", type=int)
    a.add_argument("--region")
    a.add_argument("--hz", type=int, default=10000)
    a.add_argument("--ms", type=int, default=20)
    a = sub.add_parser("score")
    a.add_argument("task")
    m = a.add_mutually_exclusive_group(required=True)
    m.add_argument("--reference", action="store_true")
    m.add_argument("--prediction")
    a.add_argument("--view")
    a.add_argument("--late", type=int, default=3)
    a.add_argument("--cut", type=float)
    a.add_argument("--policy", default="fixed_all")
    try:
        result = run(parser.parse_args())
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, TypeError, KeyError, OSError, AssertionError) as err:
        parser.exit(2, "Invalid input or unavailable component: " + str(err) + "\n")


if __name__ == "__main__":
    main()
