"""Exercise the installed stdio server with the official Python SDK."""

import asyncio, json, os, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test():
    env = {
        k: os.environ[k]
        for k in ("SystemRoot", "TEMP", "TMP", "PATH", "WINDIR", "HOME", "USERPROFILE")
        if k in os.environ
    }
    env.update(
        POWERSTATEBENCH_DATA=str(Path(sys.argv[1]).resolve()),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        CUDA_VISIBLE_DEVICES="-1",
    )
    exe = Path(sys.executable).with_name(
        "powerstatebench-mcp" + (".exe" if os.name == "nt" else "")
    )
    args = StdioServerParameters(command=str(exe), args=[], env=env)
    async with stdio_client(args) as pipes:
        async with ClientSession(*pipes) as session:
            await session.initialize()
            tools = await session.list_tools()
            assert len(tools.tools) == 5 and all(
                "path" not in t.inputSchema.get("properties", {}) for t in tools.tools
            )
            results = []
            for name, params in [
                ("list_tasks", {}),
                ("describe", {"task": "Q6"}),
                ("verify_data", {}),
                ("score", {"task": "Q4", "view": "A"}),
                ("score", {"task": "Q4", "view": "B", "zones": [0] * 4800}),
                ("generate_tiny", {"task": "Q5", "line": "E"}),
                ("generate_tiny", {"task": "Q4", "line": "A"}),
            ]:
                r = await session.call_tool(name, params)
                v = r.structuredContent or json.loads(r.content[0].text)
                assert not r.isError and v and "error" not in v, (name, r.content[0].text[:100])
                if name == "score":
                    assert v["correct"] == (4069 if params["view"] == "A" else 800)
                results.append([name, v])
            bad = await session.call_tool("score", {"task": "Q4", "view": "../"})
            assert bad.isError or "error" in (
                bad.structuredContent or json.loads(bad.content[0].text)
            )
            print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(test())
