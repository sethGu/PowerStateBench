# Data installation and task preparation

## Install the three release archives

Place the three ZIP files beside this working directory's data folder. Use a fresh destination for each installation. Compare the digests against [ARCHIVES.csv](ARCHIVES.csv) from a trusted copy of the software release. In a shell with the package installed run

```sh
powerstatebench install-data powerstatebench-core-0.2.0rc1.zip --sha256 d5c673ad47cc796414486c3d4d1c2d063498afe26612bdf3e4b63a1518e2683c --out data/core
powerstatebench install-data powerstatebench-australia-0.2.0rc1.zip --sha256 81ee231116855f93ed93da68cd4d7d5bf4e94646c5270bbd04052d6035497db3 --out data/australia
powerstatebench install-data powerstatebench-urban-0.2.0rc1.zip --sha256 ab73c609b0791953e918ea561b2f3eeb1bb67544a69935115158a83e3a1ca9f7 --out data/urban
powerstatebench --data data verify
powerstatebench --data data sources
```

A complete local snapshot of each dataset repository can be used in the same layout. Ensure actual Parquet data were downloaded. Dataset.verify checks per-file hashes, missing members and unexpected data files. Checksums inside a bundle require a trusted outer checksum. Use new output directories after a failed build. Do not mix multiple copies of the same component.

## TOS data preparation

Measured inputs are observations. The package offers validated conversion and subset reconstruction. No method synthesizes replacement measurements.

- Q1 uses the two preprocessed current arrays from the reviewed export. Q2 uses aligned metered events. Q3 uses prepared regional arrays. Q6 makes observation views by indexing Q2 and Q3. The public archives suffice for model inputs, targets and archived scoring of these tasks.
- Holders of the exact 20261224 organizer export may run the following conversions. Lowercase selectors read an authorized export. A reconstruction folder is required for Urban. Hashes of the required E arrays and keys are in E-hashes.json. This conversion produces observation tables and nominal network data. Solver configurations come separately with the three reviewed releases. The cases export contains restricted C/D materials for local use only. Run conversions serially.

```sh
powerstatebench build core --source organizer --out exports/core
powerstatebench build australia --source organizer --out exports/australia
powerstatebench build urban --source organizer --reconstruction verified_E --out exports/urban
powerstatebench build cases --source organizer --out exports/cases
```

### Raw data checks

Uppercase selectors operate on upstream files. [Source credits](SOURCES.md) and [input digests](UPSTREAM.csv) identify versions. The package sources.json contains path mappings, download locations and expected sizes. Review the applicable terms before using download. No provider token is required by these commands. The download command checks each source and rejects revisions. It never uploads files.

```sh
powerstatebench download AU --accept-terms --out raw/au
powerstatebench build AU --source raw/au --out checks/au
powerstatebench build UK --source raw/uk --out checks/uk
```

The AU converter needs the recipes extra, solar.zip, AU.zip and 15 historical weather JSON responses. It checks hashes, accepting changes to JSON layout and generation time only when all other weather content matches. Updated GeoNames or weather revisions may fail. Use the released Australia component for the exact prepared version. AU uses the fixed household permutation 20261221 and the original annual quality rules. Filter nonactual and missing readings, negative values, daylight-saving transition days and insufficient histories. At least 20 of the preceding 28 days must be valid.

For UK, obtain the [UK-DALE 2017 ZIP](https://dap.ceda.ac.uk/edc/d1/7d78f943-f9fe-413b-af52-1816f9d968b0/data/version_0/ukdale.zip) from CEDA and extract the original house_1 and house_5 subdirectories under raw/uk. Only the two mains streams and appliance channels 5, 6 and 24, 22 respectively are read. The converter also accepts the aliases in sources.json. The file uk_order.json records numeric sort and grouping codes. It contains no trigger timestamps. The two raw recipes generate measurements and targets. Historical model outputs require the corresponding release. Do not mix these reconstructions with their duplicate release partitions.

No raw laboratory conversion, non-UK appliance extraction or non-Australian PV preprocessing from scratch is claimed. Use the prepared tables for these sources. The versioned upstream records in SOURCES.md and the checked exports document the conversion boundary.

### Q4 C and D

The following reads pinned files and parses their numerical data without importing upstream Python code or executing MATLAB. A changed input is rejected. Keep the two derived components local.

```sh
powerstatebench download C --accept-terms --out raw/cases
powerstatebench download D --accept-terms --out raw/cases
powerstatebench build C --source raw/cases --out cases/C
powerstatebench build D --source raw/cases --out cases/D
powerstatebench --data cases generate Q4 --line C --size tiny --out runs/C
powerstatebench --data cases generate Q4 --line D --size tiny --out runs/D
```

The default build prepares topology only. For a full local simulation use build C or build D with --materialize and a fresh destination, e.g. data/caseC or data/caseD. A run costs 18,240 rows per case. The converter checks the complete zone and block sequence against CD-hashes.json, then records exact complex128 phasor equality per split in comparison.json. Numeric variation across solver environments can change exact equality. Label agreement alone cannot verify the original input. Archived C/D predictions are excluded. Full simulation was outside the release smoke test.

### Physical generator

```sh
powerstatebench --data data generate Q4 --line A --split fit --seed 13471 --size tiny --out runs/Q4A
powerstatebench --data data generate Q5 --line E --split test --size small --out runs/Q5E
python tests/physical.py data runs/physics
```

Use generate(db, task, line, output, split=None, size="tiny", seed=None) from Python. It returns metadata and saves generation.json, flattened inputs and labels in separate Parquet files and SHA256SUMS. The generator uses the recorded 50 Hz steady-state model, sequences of electrical states, network configuration hashes, contact parameters and block or world seeds from the project. It exposes two stations. Q4 draws two resistance strata per zone per block. The first fault edge defines the zone. Q5 draws contact locations by length and computes the two possible final states, retaining paired examples in training and development and one state per held-out world. The second contact determines distinct and the coordinate.

| Task | Splits in order | Default seeds in that order | Units for tiny / small |
| --- | --- | --- | --- |
| Q4 A, B, C | fit, val, out | 13471, 21101, 583016 with line offset 0, 100000, 200000 | 1 / 4 blocks of 12 |
| Q4 D | fit, val, out | 845101 through 845103 | 1 / 4 blocks |
| Q4 E | fit, val, out | 917411 through 917413 | 1 / 4 blocks |
| Q5 A, B, E, F | train, dev, test, coil | 17740 through 17743 with line and world substreams | 4 / 16 worlds |

Full uses the task-card split counts. A custom seed is a nonnegative 32-bit integer. Generated samples are local line-specific simulations with their own order. Keep them outside frozen splits. Tiny samples share random streams with stored cases and cannot serve as independent validation. The physical test matches labels and aligned phasors within an absolute tolerance of 0.0001 and repeats every tested configuration.
