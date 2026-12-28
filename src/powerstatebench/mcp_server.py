"""Local stdio, explicit operator-selected public data only. No path arguments."""

import json, tempfile
from pathlib import Path
from typing import Literal
from . import Dataset, TASKS, generate
from .storage import digest


def main():
    from mcp.server.fastmcp import FastMCP
    import os

    server = FastMCP("PowerStateBench", log_level="ERROR")
    root = Path(os.environ["POWERSTATEBENCH_DATA"]).resolve(strict=True)
    db = Dataset(root, allow_partial=True)
    if set(db.parts) - {"core", "urban", "australia"}:
        raise ValueError("use a public-only root")
    db.verify()

    @server.tool()
    def list_tasks() -> dict:
        """List the six research tasks."""
        return TASKS

    @server.tool()
    def describe(task: Literal["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]) -> dict:
        """Summarize allowed observations, without records or reference keys."""
        fields = {
            "Q1": "C3 current only",
            "Q2": "aggregate W and cyclic weekly seconds",
            "Q3": "offline x and day net energy",
            "Q4": "two-station phasors and nominal network",
            "Q5": "three stages, nominal network and known first contact",
            "Q6": "early power or 17 early fields and 18 net intervals. Extra readings only after selection.",
        }
        return dict(
            task=TASKS[task], observations=fields[task], scope="public retrospective components"
        )

    @server.tool()
    def verify_data() -> dict:
        """Verify public manifests."""
        try:
            return db.verify()
        except Exception:
            return {"error": "verification failed"}

    @server.tool()
    def score(
        task: Literal["Q1", "Q2", "Q3", "Q4", "Q5", "Q6a", "Q6p"],
        view: str = "",
        zones: list[int] | None = None,
    ) -> dict:
        """Replay a public reference or score 4800 Q4 zones. Returns aggregate metrics only."""
        valid = {
            "Q1": [""],
            "Q2": [""],
            "Q3": ["confirm", "DE", "PTgrid", "PTnew"],
            "Q4": ["A", "B", "E"],
            "Q5": ["test", "coil"],
            "Q6a": [""],
            "Q6p": ["AU", "DE", "PT_local", "PT_transfer"],
        }
        if view not in valid[task]:
            return {"error": "unsupported view"}
        if zones is not None and (task != "Q4" or len(zones) != 4800):
            return {"error": "Q4 needs exactly 4800 zone predictions"}
        try:
            pred = db.reference(task, view) if zones is None else zones
            result = db.score(task, pred, view, cut=0.31124180562787374)
            return json.loads(json.dumps(result, allow_nan=False))
        except Exception:
            return {"error": "input invalid or component unavailable"}

    @server.tool()
    def generate_tiny(
        task: Literal["Q4", "Q5"], line: Literal["A", "B", "E", "F"], seed: int = 7
    ) -> dict:
        """Simulate a tiny sample in temporary storage and return counts and digest, no arrays."""
        try:
            with tempfile.TemporaryDirectory() as temp:
                out = Path(temp) / "sample"
                rec = generate(db, task, line, out, size="tiny", seed=seed)
                return dict(rows=rec["rows"], sha256=digest(out / "SHA256SUMS"))
        except Exception:
            return {"error": "unsupported simulation"}

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
