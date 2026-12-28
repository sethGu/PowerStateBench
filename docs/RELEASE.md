# Release notes • PowerStateBench 0.2.0rc1

The software and three data collections support retrospective evaluation of six tasks across laboratory appliances, household energy and simulated distribution networks. Each data repository mirrors one versioned ZIP. The [archive list](ARCHIVES.csv) identifies the files by name, byte count and SHA-256. Install all three components as siblings.

## Scope of verification

The three distributed collections support 66 of the 72 original observation configurations. Three separate Q4 E reconstruction views are additional. Of 32 historical checks, 30 are reproducible directly, including a count of correct archived Q4 E predictions. The remaining two rely on C and D inputs and predictions held locally. The software includes upstream build recipes for those lines. New E scores are reconstruction results. Evaluate the standard German half-hour reference with the half policy to distinguish it from the historical enhanced predictor.

- The laboratory task uses a loaded voltage drop as an electrical proxy. No independent optical arc labels are claimed.
- Household records retain regional and time features required for the tasks. Do not attempt to identify participants. Early acquisition decisions exclude later readings, future availability and reference answers.
- Q4 and Q5 are steady-state simulations. Transfer to field operations requires independent validation.
- Test labels are available for reproducible scoring. These results cannot establish performance under blind evaluation.

## Citation

Gu, Junquan. PowerStateBench, version 0.2.0rc1. Software. Cite each data component used by its version DOI when issued and retain its upstream credits. See [source notices](SOURCES.md) for attribution and transformations. The MIT software license does not apply to the underlying data.

## Verification

Run the following checks after installation. Use a new destination for simulations. No model fitting is involved.

```sh
powerstatebench --data data verify
python tests/consistency.py data
python tests/replay.py data
python tests/physical.py data fresh-example
python tests/stdio.py data
```

The optional MCP dependency is required only for the last command. The Docker image contains the CLI, numerical dependencies and original software. Mount data read-only. The release page lists distribution links when available.
