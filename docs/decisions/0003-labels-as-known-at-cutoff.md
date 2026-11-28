# 0003 · Train on labels as they were known, with a maturity window

**Context.** MED claims arrive hours to days late, and 10–50% of frauds are never reported. Training on ground
truth is impossible in production.

**Decision.** Training labels = "reported before the cutoff". Training data ends 7 days before the cutoff, so recent
frauds have time to be reported. The test set is always scored against ground truth.

**Consequences.** The gap between this and an oracle is measured, not assumed. Some unreported frauds stay labeled
as legit, and that is part of the measured cost.
