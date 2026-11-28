# 0002 · One feature state for training and serving

**Context.** Fraud features are point-in-time: velocity, "first payment to this payee", device age, fraud marks.
Computing them in SQL for training and in Python for serving is the classic source of skew and leakage.

**Decision.** `FeatureState` has `features()` (reads only the past), `update()` and `apply_report()`. Training
replays the event stream through it, and the API calls the same methods.

**Consequences.** Leakage is testable: `test_no_future_leakage` shows the features of the first half of the
stream are identical whether or not the second half exists. The state is in-process, and production would
back it with Redis/Aerospike.
