# PowerStateBench

**Release candidate 0.2.0rc1** · Electrical state inference from limited observations

PowerStateBench measures how well a model can identify an electrical state from the observations available to it. The benchmark spans laboratory appliances, household energy and simulated distribution networks. It also measures the value of requesting another reading before knowing what that reading will show.

| Task | Observable input | Prediction and principal measure |
| --- | --- | --- |
| Q1 | Supply current, trailing 20 or 100 ms | Loaded voltage drop, device-averaged balanced accuracy, recall and false alarms |
| Q2 | Aggregate power and cyclic time | Laundry vs dishwasher, household-averaged recall and false alarms |
| Q3 | Offline net energy, calendar, capacity, history and reanalysis | Gross demand in kWh, household MAE and paired error |
| Q4 | Two stations and a nominal graph | Ground-fault zone, six-class mean recall |
| Q5 | Three stages and a known first contact | Continue inspection and locate the second point, distance errors and extra trips |
| Q6 | Early household information | Request another observation, net error reduction and request rate |

[Task cards](docs/TASKS.md) · [API, splits and scores](docs/USAGE.md) · [Field dictionary](docs/FIELDS.md) · [Solar columns](docs/SOLAR.csv) · [Build and simulation](docs/BUILD.md) · [Attribution](docs/SOURCES.md) · [Archive checksums](docs/ARCHIVES.csv)

## Install

Install from [PyPI](https://pypi.org/project/powerstatebench/0.2.0rc1/).

```sh
python -m pip install powerstatebench==0.2.0rc1
```

Install the [versioned wheel](https://github.com/sethGu/PowerStateBench/releases/tag/v0.2.0rc1) in a fresh Python 3.10 environment.

```sh
python -m pip install "https://github.com/sethGu/PowerStateBench/releases/download/v0.2.0rc1/powerstatebench-0.2.0rc1-py3-none-any.whl#sha256=cb72ac2de81abd519b2d0036c026f4c8a3588c7bd8e583c8dff88ac8b7d9da18"
powerstatebench --version
powerstatebench list
powerstatebench generate --help
```

To work from the source repository, install the package with the optional raw-data and local MCP dependencies. The base install requires only NumPy, pandas and PyArrow. Keep Python assertions enabled.

```sh
python -m pip install ".[recipes,mcp]"
powerstatebench --version
powerstatebench list
```

## Datasets

| Collection | Hugging Face | Zenodo archive |
| --- | --- | --- |
| Core | [Files and task views](https://huggingface.co/datasets/gujunquan/powerstatebench-core/tree/v0.2.0rc1) | [10.5281/zenodo.25714189](https://doi.org/10.5281/zenodo.25714189) |
| Australia | [Files and task views](https://huggingface.co/datasets/gujunquan/powerstatebench-australia/tree/v0.2.0rc1) | [10.5281/zenodo.25714219](https://doi.org/10.5281/zenodo.25714219) |
| Urban | [Files and task views](https://huggingface.co/datasets/gujunquan/powerstatebench-urban/tree/v0.2.0rc1) | [10.5281/zenodo.25714156](https://doi.org/10.5281/zenodo.25714156) |

With the Hugging Face CLI installed, download each complete snapshot into its own folder.

```sh
hf download gujunquan/powerstatebench-core --repo-type dataset --revision v0.2.0rc1 --local-dir data/core
hf download gujunquan/powerstatebench-australia --repo-type dataset --revision v0.2.0rc1 --local-dir data/australia
hf download gujunquan/powerstatebench-urban --repo-type dataset --revision v0.2.0rc1 --local-dir data/urban
powerstatebench --data data verify
```

The Australian and Urban dataset cards on Hugging Face use absolute license links. Their README checksums reflect this change. Data files match the corresponding versioned archives.

See [release notes](docs/RELEASE.md) for scope and citation. Use the three versioned ZIPs with their verified SHA-256 files, or place the matching complete Parquet folders side by side under data. [Installation commands](docs/BUILD.md) include exact digests. The wheel contains software only.

| Component | Coverage | Terms |
| --- | --- | --- |
| core | Q1, Q2, German and Portuguese Q3, A/B of Q4 and Q5, household Q6 | CC BY 4.0 |
| australia | Australian Q3 and Q6 solar waiting | Ausgrid CC BY 3.0 Australia, other contributions CC BY 4.0 |
| urban | Reconstructed Q4 E and Q5 E/F | ODbL 1.0 and DbCL 1.0 |

Annual gross-meter records in Australia support reconstruction of the net signal. German and Portuguese demand labels combine net exchange and PV. Q1 has an electrical voltage-drop proxy. Neither Q4 nor Q5 contains field incident outcomes. Q4 C/D require local case files. E is a separate reconstruction without a historical input fingerprint.

## Read and score

```sh
powerstatebench --data data verify
powerstatebench --data data read Q6p test --region DE --fold 0
powerstatebench --data data score Q4 --view A --reference
powerstatebench --data data score Q3 --view DE --policy half --reference
python tests/replay.py data
```

```python
from powerstatebench import Dataset
import numpy as np

db = Dataset("data")
db.verify()
positions, obs = db.inputs("Q4", "out", line="A")
assert obs["phasors"].shape == (4800, 2, 2, 2, 3)
prediction = np.zeros(len(positions), dtype=int)
print(db.score("Q4", prediction, "A"))  # constant prediction, 800 correct
print(db.score("Q4", db.reference("Q4", "A"), "A"))  # archived, 4069 correct
```

Test labels are included for reproducible scoring. Use only inputs from the named view. Keep training, calibration and evaluation groups separate. The score replay uses saved predictions and does not train models. The default historical German replay uses fine-resolution information. Use the half policy for the standard input comparison. A new blind evaluation would require disjoint unseen groups, private answers, controlled access to later readings and a fixed submission policy.

## Scope and credit

This research resource is unsuitable for operational protection, switching or billing decisions. Report each task, component version, grouping and observation condition separately. No global score combines unlike units.

Junquan Gu is the software author and dataset compiler. See CITATION.cff. The MIT license covers original software. Cite all upstream datasets used and retain their individual terms and notices. No endorsement is implied. [Docker and local MCP](docs/RUNTIME.md) are optional.
