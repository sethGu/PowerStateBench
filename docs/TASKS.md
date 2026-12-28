# Task cards • PowerStateBench 0.2.0rc1

Each task specifies a physical state, the observations available before a decision and the unit of evaluation. Scores have different units and must be reported separately. The rules cover the three data components and two local Q4 cases. Model inputs and retrospective labels are separate. Public test data can be scored locally. Leakage controls rely on the protocol. Split names, row order, grouping variables and target files are never model features.

## Electrical safety

### Q1 · Loaded voltage drop on an unseen appliance use

Thirteen appliances were each recorded once for 250 cycles. Six leave-use-out folds keep a recording together. C3 supply current is the only input. The original options are 20 or trailing 100 ms at 1 MHz or 10 kHz. Each 100 ms window ends at the decision cycle. Calibration must stay on training uses.

An independent C2 channel supports a proxy for a loaded voltage drop. From 0.1 s onward, with current RMS above 0.1 A, reference RMS below 2 V indicates normal operation. RMS above 40 V with cycle active power divided by current RMS above 5 V indicates a drop. The remaining 1,144 cycles are unscored. This proxy cannot establish optical arc presence. Compute false alarm and drop recall per device, then average devices equally. Balanced accuracy is half the sum of specificity and recall. Report normal low-current and high-current false alarms separately, using the geometric mean of the device's normal P10 and P90 RMS currents as a reference boundary. The target is at least 90% recall with both false alarm rates at most 10%.

**Output** is one binary decision per eligible cycle, concatenated in organizer fold and position order. The current tables have 3,250 cycles. Six test folds cover 2,106 unique scored cycles in total, with 1,333 normal and 773 positive. Unscored cycles remain available for causal context. Current units are A. The 1 MHz array stores the original signal. The 10 kHz array stores a mean-removed and filtered signal. Within the training fold normalize inverse counts of each device and class combination to mean one.

## Household energy

### Q2 · Attribute an appliance heating event

Distinguish a laundry appliance, including a washer-dryer (1), from a dishwasher (0). The appliance identity comes from a separately metered channel. It does not identify a specific internal heating mode. Aggregate power is sampled every 8 s from −960 to +120 s around a trigger. The full protocol also permits cyclic time features. An aggregate rise of at least 900 W over the preceding 48 s baseline must persist for at least five samples in the first 40 s. A matching plug jump crosses 1,200 W and reaches that level in at least five of six samples. Exclude ambiguous simultaneous candidates and invalid windows.

Nine REFIT development households provide 3,668 examples in three household folds. The full test has 6,451 two-class events and 921 single-class events. Submit 7,372 finite scores oriented toward laundry and a development threshold. Compute recall and false alarm rates within each household with eligible observations, weight households equally within each class, then compute balanced accuracy. A test-curve FPR at 90% recall is descriptive. Single-class groups cannot establish both rates. The 11,040 combined rows comprise REFIT (3,668 source, 3,234 prior test and 921 single-class), UK-DALE (1,706), DEDDIAG (274) and IDEAL (1,237). The archived Mix threshold is 0.31124180562787374. Choose a separate development threshold for a new predictor.

### Q3 · Recover gross household electricity consumption behind PV

The Australian main task estimates half-hour load in kWh for twelve daytime intervals per day. Gross load equals general plus controlled load. Subtracting separately recorded generation reconstructs the net reading. A missing year-round controlled channel counts as zero under the original convention. The full offline model receives 48 net intervals, historical summaries, installed capacity, calendar and weather proxies. Actual generation is excluded from all model inputs. This is offline estimation with full-day and reanalysis information. No forecast-time weather availability is assumed.

The three Australian annual partitions have 117, 44 and 69 retained households and 470,244, 176,916 and 276,864 intervals. Predict one energy value per interval. Score the household mean absolute error (MAE) with weight 1/2 and each side of the close and visible pair groups with weight 1/8. Pairs use the same household, dates within 60 days, clocks within one hour and net energy within 0.025 kWh. Each group needs ten pairs per household. Actual generation separates the close group while the irradiance proxy is similar. The visible group is separated by the proxy.

German BDL uses net exchange plus PV, including vehicle consumption, with discharge and invalid targets masked. Two household folds contain 47,244 intervals including 45,475 scorable values. Portuguese PTProsumer uses net plus PV, with 12,396 and 17,964 intervals in two batches. Report valid interval MAE per household and paired contrasts separately by region. Each region supplies the same 48-column interface. The historical German replay uses an enhanced predictor that also observed subinterval variation. Use the separate half-hour reference for a like-for-like comparison. The Portuguese batches have five households each. One additional-batch home has questionable capacity scaling and remains included. Germany and Portugal use derived targets. Only Australia has the primary gross-consumption protocol. Local standard times are UTC+10, UTC+1 and UTC respectively for Australia, Germany and Portugal.

### Q6 · Decide whether another observation is worth acquiring

Q6 reuses Q2 and Q3 observations. It tests a decision before the later information arrives. For a fixed early and late predictor, value equals early loss minus late loss. A changed prediction can increase error. The selector may see neither realized gain nor future availability.

- **Appliance** uses 3,668 development events and 6,451 two-class external events. The main evaluation covers 6,230 events in 15 households. Score all early rows before the organizer applies the eligibility mask. Waiting costs 1,080 s and permits 135 further readings from +128 to +1,200 s. Staleness above 16 s triggers fallback to the early decision without refunding time. Return a binary request vector of length 10,119 with zero outside the organizer mask. Report household-equal error reduction in percentage points, corrected and harmed counts and actual request rate.
- **Solar** uses the current and preceding 17 net intervals and 17 early fields. A request exposes three following half-hours. Germany has two separate offline queries for finer net readings or plug status. In the main waiting protocol these query inputs are unavailable. Submit requests in region order. Report household-equal reductions in absolute error in Wh over valid targets and actual acquisition rate. Australia uses the original train, development and confirmation households. Germany uses two household folds. Portugal uses batch holdout or transfer from Australia, reported separately.
- A 10% within-household quota is an offline reference, distinct from a fixed development threshold. Results depend on the predictors and timing. Public early fields are shared with Q2 and Q3. Request later observations via the later method only after the decision. Frozen predictor traces and selection outcomes are evaluation data. Household quotas use floor(0.1 n + 0.5). Q6a breaks ties in original uid order with NumPy default_rng(12898) random values in ascending order.

## Distribution networks

### Q4 · Locate a single ground fault in six zones

Simulated 50 Hz complex RMS phasors mark the pre-fault and fault stages. Two stations report phase-to-ground voltage and downstream current for phases A, B and C. The nominal graph and zone map are available. For each line fit on its own training rows, choose settings on validation only and return one integer zone in 0–5 per test event in file order. The main metric is mean recall over six zones. Also report the binary partition at zone 3. Each test has 800 events per zone. Use blocks of 12 for uncertainty estimates.

A and B share one 11 kV system. C and D are separate cases with unresolved redistribution terms. E is a separate reconstruction of 12,000 fit, 1,440 validation and 4,800 test rows. Historical IDs, block assignments and zone labels match all 4,800 test rows. No original continuous input fingerprint survives. Report new E scores under the reconstruction version only. The archived two-station and extra-station predictions give 3,922 and 4,419 correct respectively. Neither represents a model run on the reconstruction. The additional stations are outside the two-station task.

### Q5 · Decide whether to inspect another location after finding the first

The first contact persists when another phase grounds. The known first point is supplied as a downstream node and a fraction along its parent edge. Use three stages of two-station phasors and nominal network data. Predict whether to continue and a second coordinate even when stopping. Training and validation contain matched same-site and distinct-site states. Keep worlds together and predict each row independently. The isolated-neutral test and resonant coil test each have one state per world. Four feeders give 56,000 worlds and 96,000 rows.

Return CSV columns `id,continue_search,node_hat,f_hat`. Use a binary decision and a fraction in [0,1]. For each edge, take the absolute difference between path lengths traversed from the root to the two coordinates and sum across edges. For distinct sites, report the fraction above 0.5 km, the stop rate, their union, median and P90 distance. For same-site events report the unnecessary inspection rate, targeted at ≤5% on development. Weight feeders equally. Report coil separately without adjusting the threshold. Neither a simulated contact nor a path distance is a field inspection outcome.
