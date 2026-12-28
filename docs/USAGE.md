# Python and CLI contract • 0.2.0rc1

Use TASKS from powerstatebench to list the six tasks. Dataset(root) accepts a component directory or a parent containing components. If omitted it reads POWERSTATEBENCH_DATA, then ./data. Each component must have the same version. Use db.verify() before loading and db.sources() for notices. Duplicate components, invalid views, incorrect vector shapes, nonfinite predictions and checksum failures raise exceptions. Missing files raise FileNotFoundError. The CLI exits nonzero on errors. Use a complete root for official comparisons. Optional allow_partial=True or --partial supports feeder diagnostics and must be disclosed.

## Access

db.inputs(task, split, **options) returns (positions, fields). Positions align predictions and must never be features. Fields is a dictionary of NumPy arrays. db.labels uses the same arguments and returns a target array or named arrays. Use labels in training and evaluation code only. db.groups returns grouping keys for cross-validation or uncertainty estimates. db.network(task, line) supplies the nominal graph and, for Q4, the zone map. Test sets are fixed. A valid comparison requires matching observations and calibration rules.

| Task | Split and options | Model fields | Target |
| --- | --- | --- | --- |
| Q1 | train/test, fold=0..5, hz=10000 or 1000000, ms=20 or 100 | C3 in A | 0/1 |
| Q2 | train/test | watts, week_seconds | 0/1 |
| Q3 | train/dev/test as below, region required | x and day_seq in [N,48] | kWh |
| Q4 | fit/val/out, line A..E | phasors [N,2,2,2,3] | zone 0..5 |
| Q5 | train/dev/test/coil, line A/B/E/F | phasors [N,3,2,2,3], node1, f1 | distinct, node2, f2 |
| Q6a | train/test | watts, week_seconds | y and archived gain |
| Q6p | regional splits below | early [N,17] and history [N,18] | original interval kWh |
| DE_query | train/test, region DE, fold 0 or 1 | offline x and day_seq | original interval kWh |

- Q1 positions are local per role and fold. Concatenate six test vectors in ascending fold order. No row order feature is allowed.
- Q2 and Q6a train on source households. Use groups(...)[dev_fold] for Q2 inner development and leave one source household out at a time for Q6a development. Positions index the combined task array.
- AU uses region fit/train, tune/dev and confirm/test. DE requires fold 0 or 1, each defining a held-out test fold. Use each test row once. PTgrid uses two household folds in Q3. For external PTnew train on PTgrid and test on PTnew, omitting fold. For Q6p, fold 0 tests PTgrid and trains PTnew. Fold 1 reverses them. For PT_transfer fit on Australia and evaluate both Portuguese test batches. Positions are local to the region.
- Q4 uses line-specific models and no pooling of repeated blocks between splits. Q5 coordinates use the parent edge of the predicted node. Use valid node IDs from the matching nominal tree. The first point is already known.
- Q6a later requests have length 10,119 including the source rows. After committing early decisions, intersect with db.eligibility() before scoring. The archival all-eligible reference uses this mask. Q6p masks cover an entire region in source order. The later API takes one region per call. The scoring API uses concatenated batches for Portuguese views. For Q6p and DE_query the returned label is the original target. The scorer computes the value of the request using the frozen forecasts.

```python
import numpy as np
from powerstatebench import Dataset

db = Dataset("data")
ix, x = db.inputs("Q6p", "test", region="DE", fold=0)
assert x["early"].shape == (len(ix), 17)
mask = np.zeros(47244, dtype=bool)
mask[ix[:2]] = True  # interface check only
selected, readings = db.later("Q6p", mask, region="DE")
assert readings.shape == (2, 3)
print(db.score("Q6p", mask, "DE"))
```

For Q6a call db.later("Q6a", mask). For the German offline query call db.later("DE_query", mask, region="DE", late=1) for finer net readings or late=2 for vehicle connection. The release enforces shapes and view boundaries. A static dataset cannot enforce chronological commitment or prevent file-level leakage.

## Scoring

Call db.score(task, prediction, view=None, late=3, cut=None). It returns named metrics. db.reference(task, view=None, late=3, policy="fixed_all") gives the matching archived prediction or choice vector. Replaying a historical submission is a scoring check. It cannot demonstrate how a newly fitted model generalizes.

| Task | View | Prediction in scoring order |
| --- | --- | --- |
| Q1 | omitted | 2,106 binary decisions |
| Q2 | omitted | 7,372 finite scores and cut from source development |
| Q3 | confirm / DE / PTgrid / PTnew | 276,864 / 47,244 / 12,396 / 17,964 finite kWh values, nonnegative in DE |
| Q4 | A/B/C/D/E | 4,800 integers 0–5, each line separately |
| Q5 | test / coil | list of 12,000 / 4,000 mappings with id, continue_search, node_hat, f_hat |
| Q6a | omitted | 10,119 binary requests, zero outside main |
| Q6p | AU / DE / PT_local / PT_transfer | 276,864 / 47,244 / 30,360 / 30,360 binary requests, late=3 |
| Q6p | DE_query | 47,244 binary requests, late=1 or 2 |

Q6p historical policies are fixed_all, quota_worth and live_worth. Q3 DE defaults to the archived enhanced forecast for historical continuity. Use policy="half" for a predictor with the standard observations. A and B share one physical system. Use E only as a separately marked reconstruction. Full Q5 requires both Core and Urban. C/D require user-supplied local cases. No official mixed-task or cross-unit mean is defined.

```sh
powerstatebench --data data score Q1 --reference
powerstatebench --data data score Q2 --reference --cut 0.31124180562787374
powerstatebench --data data score Q3 --reference --view confirm
powerstatebench --data data score Q4 --reference --view B
powerstatebench --data data score Q5 --reference --view test
powerstatebench --data data score Q6a --reference
powerstatebench --data data score Q6p --view AU --policy quota_worth --reference
powerstatebench --data data score Q6p --view DE_query --late 1 --reference
```

Replace --reference with --prediction submissions.npy for a one-dimensional numeric NumPy file or --prediction submissions.csv for Q5. No Python pickles are accepted. Q5 CSV requires the four named columns and unique original IDs. Report null metrics as unavailable. Pair diagnostics require at least ten qualifying pairs in a household. Costs, group definitions and units are in TASKS.md and FIELDS.md.
