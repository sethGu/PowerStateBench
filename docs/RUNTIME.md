# Runtime options

The development check used 64-bit Windows, CPython 3.10, NumPy 2.0.1, pandas 2.2.3, PyArrow 19.0.1, SciPy 1.14.1 and the MCP Python SDK 1.26.0. requirements-win310.txt pins the checked environment without the package itself. For the CLI image requirements-docker.txt pins the Linux dependencies. The Dockerfile pins the tested Python image by digest. The container runs as UID 65534 and carries no data or credentials.

## Docker

Build from the software repository. Docker Engine must be running. Use an absolute host directory with the three components. The following example uses a POSIX shell and limits the runtime to one CPU.

```sh
docker build -t powerstatebench:0.2.0rc1 .
docker run --rm --cpus=1 --network=none --read-only -v "$PWD/data:/data:ro" powerstatebench:0.2.0rc1 verify
docker run --rm --cpus=1 --network=none --read-only -v "$PWD/data:/data:ro" powerstatebench:0.2.0rc1 score Q4 --view A --reference
docker run --rm --cpus=1 --network=none --read-only --tmpfs /tmp:rw,size=32m,mode=1777 -v "$PWD/data:/data:ro" powerstatebench:0.2.0rc1 generate Q4 --line A --size tiny --out /tmp/one
```

The Linux/amd64 image was built and run with Docker Engine 28.3.2. The CLI verified all three data components and scored all six tasks with read-only mounts. Source distribution builds use python -m build. Install a wheel with python -m pip install "powerstatebench-0.2.0rc1-py3-none-any.whl[recipes,mcp]".

## Local MCP over stdio

Install the mcp extra. Configure your client with the executable inside the virtual environment and a trusted public data directory. Replace the sample path locally. Keep credentials and unrelated directories outside the server environment.

```json
{
  "mcpServers": {
    "powerstatebench": {
      "command": "powerstatebench-mcp",
      "args": [],
      "env": {
        "POWERSTATEBENCH_DATA": "/absolute/path/to/data",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1"
      }
    }
  }
}
```

The server validates manifests on startup and accepts only core, urban and australia. Use a local client with a trusted, read-only snapshot. There is no remote listener, general file interface, token parameter, raw label endpoint or user-specified output path.

| Tool | Example arguments | Result |
| --- | --- | --- |
| list_tasks | {} | Six task descriptions |
| describe | {"task":"Q6"} | Observation rules |
| verify_data | {} | Verified file counts per component |
| score | {"task":"Q4","view":"A"} | Aggregated historical metrics |
| generate_tiny | {"task":"Q5","line":"E","seed":7} | Temporary generation count and digest |

The score tool also accepts a zones array of exactly 4,800 integers for a supported Q4 line. Other tasks replay public references only. The historical German Q3 replay uses finer readings. All temporary generated rows stay local. Run python tests/stdio.py data to exercise the actual client, server and invalid-view handling. Do not point this public replay service at a future blind evaluation.
