from pathlib import Path
import hashlib, re
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def digest(f):
    m = hashlib.sha256()
    with Path(f).open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            m.update(buf)
    return m.hexdigest()


def write(root, name, **fields):
    """Write numeric columns or fixed-width vectors with no pandas index metadata."""
    dest = Path(root) / "data" / (name + ".parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for col, val in fields.items():
        v = np.asarray(val)
        if v.ndim == 1:
            arrays[col] = pa.array(v)
        else:
            v = np.ascontiguousarray(v.reshape(len(v), -1))
            arrays[col] = pa.ListArray.from_arrays(
                np.arange(len(v) + 1, dtype=np.int32) * v.shape[1], pa.array(v.ravel())
            )
    pq.write_table(
        pa.table(arrays), dest, compression="zstd", use_dictionary=False, row_group_size=1024
    )
    return dest


def read(f, cols=None):
    tab = pq.read_table(f, columns=cols, use_threads=False)
    result = {}
    for key in tab.column_names:
        c = tab[key].combine_chunks()
        if pa.types.is_list(c.type):
            val = c.values.to_numpy(zero_copy_only=False).reshape(len(c), -1)
        else:
            val = c.to_numpy(zero_copy_only=False)
        result[key] = val
    return result


def manifest(root):
    root = Path(root)
    lines = [
        digest(f) + "  " + f.relative_to(root).as_posix()
        for f in sorted(root.rglob("*"))
        if f.is_file() and f.name != "SHA256SUMS" and ".git" not in f.parts
    ]
    (root / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode())


def verify(root):
    root = Path(root).resolve(strict=True)
    records = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    seen = set()
    for line in records:
        checksum, rel = line.split("  ", 1)
        path = (root / rel).resolve(strict=True)
        if (
            not path.is_relative_to(root)
            or rel in seen
            or not re.fullmatch("[a-f0-9]{64}", checksum)
            or digest(path) != checksum
        ):
            raise ValueError("checksum mismatch or invalid member: " + rel)
        seen.add(rel)
    actual = {
        f.relative_to(root).as_posix()
        for f in root.rglob("*")
        if f.is_file()
        and f.name != "SHA256SUMS"
        and ".git" not in f.parts
        and ".cache" not in f.parts
        and f.name != ".gitattributes"
    }
    if not seen or actual != seen:
        raise ValueError("unlisted or missing files")
    return len(seen)
