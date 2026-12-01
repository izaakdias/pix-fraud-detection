# Follow-up studies

Seven questions the first version left open. Each one is a module in
[`src/pixfraud/studies/`](../src/pixfraud/studies/). It writes `reports/study_<name>.json` and, when a picture
helps, a figure. Reproduce with `./scripts/run_studies.sh` after `./scripts/run_all.sh`.

Unless stated otherwise: 3 simulation seeds (7, 8, 9), mean ± std, test = days 42–60 scored against ground
truth, training labels = MED reports known on the training day.

| # | Question | Short answer |
|---|---|---|
| 1 | Can we learn from frauds that are never reported? | **Yes. Propagating DICT marks closes about half the gap to the oracle** (PR-AUC 0.86 → 0.90). Textbook PU learning does not. |
| 2 | How fast does retraining recover after the rings change tactics? | Daily retraining lifts post-drift recall 60% → 72%, but **nothing helps in the first 3 days**: the labels are not there yet. |
| 3 | Can drift be detected without labels? | **Not reliably at one bank's volume.** The fast MED reports do it in 1 day. |
| 4 | What if the rings adapt to the model? | They move to old mule accounts, then to slow bursts. Retraining keeps a 6–8 point edge in R$ caught over a static model. |
| 5 | Does graph learning beat hand-built graph features? | **No.** Daily-batch PageRank adds nothing, and spectral embeddings memorize mule identities (PR-AUC 0.86 → 0.77). |
| 6 | How robust is the R$ policy? | Wrong cost assumptions cost < 1.5%. **Ignoring the payment amount costs 19%.** |
| 7 | Does the recipe hold on a large real dataset? | **Trees and amount weighting, yes.** Hand-built card history adds nothing on top of Vesta's own velocity columns. **A random split inflates PR-AUC from 0.54 to 0.85.** |

---

## 1. Learning from frauds that are never reported

`pixfraud study pu` · [`pu.py`](../src/pixfraud/studies/pu.py) · ADR [0006](decisions/0006-propagate-dict-marks-to-labels.md)

At the cutoff, 73% of training-period frauds are reported. The rest are labeled legit. Two fixes, both using
only what the bank knows at the cutoff:

- **DICT-mark propagation.** An unreported payment to a non-merchant account that already has a fraud mark,
  within a few hours of a reported payment to that same account, is relabeled fraud. Mules serve several
  victims in a short burst, so one victim's report speaks for the others. The window is chosen on validation.
- **Elkan-Noto PU correction.** Estimate c = P(reported | fraud), then re-weight unlabeled rows.

| Training labels | PR-AUC | Recall at 0.5% alerts | Gap to oracle closed |
|---|---|---|---|
| Reported by cutoff (main pipeline) | 0.860 ± 0.007 | 80.0% | – |
| Elkan-Noto | 0.870 ± 0.023 | 80.4% | 9% ± 35% (noise) |
| **DICT-mark propagation** | **0.899 ± 0.021** | **84.1%** | **52% ± 27%** |
| Propagation + Elkan-Noto | 0.907 ± 0.021 | 84.5% | 63% ± 25% |
| Oracle (every fraud known) | 0.930 ± 0.013 | 87.4% | 100% |

- Propagation lifted label coverage from 73% to 95% of training frauds, at about 92% label precision.
  Any window from 3 h to 24 h beats the baseline in every seed.
- **Why Elkan-Noto fails:** it assumes "selected completely at random". Here reporting depends on the scam
  (50% for QR tampering, 90% for account takeover). The c it estimated was 0.55, against a true 0.73.
- **Lesson:** a domain signal (a shared fraud mark on the receiving account) recovers labels. A generic
  statistical correction does not, because its assumption is false in this domain.

## 2. Retraining cadence after a tactic change

`pixfraud study retrain` · [`retrain.py`](../src/pixfraud/studies/retrain.py)

Each day's payments are scored by the latest model available that morning, trained on labels known that
day. Recall is measured at a daily 0.5% alert budget.

| Schedule | PR-AUC (3 seeds) | Post-drift recall (3 seeds) | Unseen-tactics ablation: days 50–52 → days 50–60 |
|---|---|---|---|
| Static (day 42) | 0.870 | 74.7% | 48% → 60% |
| Weekly | 0.865 | 74.8% | 40% → 58% |
| Every 3 days | 0.875 | 75.6% | 42% → 67% |
| Daily | 0.878 | 76.0% | 46% → **72%** |
| **Daily, drop the last 2 days** | **0.887** | **77.3%** | 49% → 71% |
| Daily, last 21 days only | 0.827 | 70.9% | 45% → 70% |

![retraining](../reports/retrain_cadence.png)

- **The first 3 days after a tactic change are lost whatever the cadence** (40–49% recall), because the new
  frauds have not been reported yet. Retraining cannot fix what the labels do not contain yet. Study 3 is
  about seeing that moment.
- **Dropping the 2 most recent days helps.** Those frauds are mostly not reported yet, so they would enter
  training labeled legit.
- **Forgetting hurts.** A 21-day window loses 4 points of PR-AUC, because old tactics never fully disappear.
- **The open hypothesis from v1 is settled, and it was wrong.** The partial recovery at the end of the
  ablation is not the DICT marks piling up. The static model's daily recall tracks, almost exactly, the share
  of that day's frauds that used a *fresh* mule account (0.29, 0.61, 0.35 … 0.75, 0.82). The rings still use
  40% fresh mules after the change, and the model catches those. Removing the DICT-mark features does lower
  post-drift recall (60% → 50%), mostly in the middle of the window, but the late rise happens with or without them.

## 3. A label-free drift detector, measured

`pixfraud study drift` · [`drift.py`](../src/pixfraud/studies/drift.py)

Daily signals, then a two-sided CUSUM (k = 0.5, h = 5, reference = the validation week). Seven worlds:
- 3 with the standard tactic change (recall barely moves).
- 1 with unseen tactics (recall collapses).
- 3 **controls where nothing changes**, where every alarm is false.

| Signal | Drifts detected | Delay | Alarms in no-drift worlds | Unseen-tactics alarm |
|---|---|---|---|---|
| Alert rate | 2/4 | 1–5 d | 2/3 | day 55 |
| Score PSI | 2/4 | 1–7 d | **3/3** | never |
| Share of alerts to fresh keys | 3/4 | 3–6 d | 1/3 | day 53 |
| Share of alerts to young accounts | 2/4 | 2–3 d | 1/3 | day 52 |
| Adversarial validation (all features) | 0/4 | – | **3/3** (from day 42) | – |
| Adversarial validation (non-trending features) | 2/4 | 2 d | **3/3** | day 52 |
| **Recall on reports from the last 3 days** | 3/4 | 1–7 d | 1/3 | **day 51** |

![drift detector](../reports/drift_detector.png)

- **At one bank's volume, label-free signals are mostly noise.** Bank 0 sees ~9,400 payments and ~45 alerts
  a day. The alert rate swings from 0.26% to 0.74% on days when nothing changes, and 3-day windows did not
  fix it (tested and discarded).
- **Score PSI and adversarial validation fail for the same reason the feature PSI failed in v1:** features
  like key age and history length trend with calendar time, so "today looks different from last week" is
  always true.
- **The best early warning needs labels, just fast ones.** About 30% of frauds are reported within a day.
  Recall on those reports fell from 96% to 27% by day 53 and fired the CUSUM on day 51, one day after the
  change. Recommendation: monitor recall on fresh MED reports, and treat the composition of alerts (fresh
  keys, young accounts) as a second opinion.

## 4. Rings that adapt to the model

`pixfraud study adaptive` · [`adaptive.py`](../src/pixfraud/studies/adaptive.py)

The simulator gained six evasion tactics, which leave the standard world's random stream untouched (a test
checks it):

| Tactic | What changes |
|---|---|
| `baseline` | The standard behavior. |
| `aged_mule` | The money goes to an old, bought account with old keys and normal-looking history. |
| `slow` | At most 2 transfers, 30–180 min apart. |
| `mimic` | Each transfer is capped near the victim's usual payment size. |
| `rat` | Account takeover through remote access on the victim's own phone. |
| `combo` | All of the above. |

Each generation is a fresh world:
1. The defender trains on the rings' current mix.
2. The rings then probe every tactic.
3. They shift toward the tactics that paid the most R$ per attack (multiplicative weights, η = 4, 10% exploration).

| Gen | Ring mix the defender trained on | R$ caught, retrained defender | R$ caught, static gen-0 model |
|---|---|---|---|
| 0 | 100% baseline | 88% | 88% |
| 1 | 62% baseline, 29% aged mule | 80% | 74% |
| 2 | 77% aged mule, 10% slow | 88% | 80% |
| 3 | 75% aged mule, 19% slow | 84% | 77% |
| 4 | 48% slow, 41% aged mule | 72% | 65% |

*The two recall columns are measured against the rings' next move, before the defender can retrain.*

![adaptive rings](../reports/adaptive_rings.png)

- **The rings found the model's blind spot first:** old mule accounts, where key and account age (the
  model's top features) look normal. Once the defender trained on them, recall on that tactic rose from 79%
  to 93%, and the rings moved on to slow bursts.
- **Retraining is worth 6–8 points of R$ caught in every generation.**
- **`combo` evades best (10–36% of R$ caught) but the rings barely use it.** Keeping each transfer near the
  victim's habits caps the money, so it pays less per attack than an aged mule. The model does not need to
  catch everything, only to make fraud pay less than the alternatives.
- **Caveat:** about 80 attacks per tactic per generation, so each catch rate carries ±5–8 points of noise.

## 5. Hand-built graph features vs graph learning

`pixfraud study graph` · [`graph.py`](../src/pixfraud/studies/graph.py)

Both learned methods are built on the graph bank 0 can see: payments with one side at our bank, plus our
customers' devices. That graph has ~86k nodes and 1.5M edges. Both are recomputed nightly from data known
before the day.

| Features | PR-AUC | Recall at 0.5% | Social-engineering recall |
|---|---|---|---|
| No graph features | 0.847 ± 0.005 | 80.0% | 74.8% |
| **Hand-built, real-time (main model)** | **0.860 ± 0.007** | **80.0%** | 74.0% |
| + risk PageRank (seeded at DICT marks) | 0.836 ± 0.027 | 77.8% | 71.1% |
| + 16-dim spectral embedding | 0.772 ± 0.027 | 71.3% | 61.2% |
| + both | 0.732 ± 0.065 | 70.7% | 61.1% |
| No hand-built graph features + both | 0.762 ± 0.045 | 68.8% | 60.0% |

- **Embeddings memorize.** With the spectral embedding, 26% of the model's gain comes from it, and test
  performance drops. The embedding encodes *which* accounts were mules in training, and those accounts are
  retired before the test period. Transductive embeddings learn identities, and fraud rings replace their
  identities every few days.
- **Risk PageRank is too slow for mules.** A nightly batch is up to 24 h stale, while a mule lives for
  minutes to hours. The hand-built features update on every payment, and the DICT mark already carries the
  one-hop signal.
- **Cost is not the issue.** PageRank takes 23 ms and the embedding fold-in 13 ms per daily batch. The
  failure is about freshness and generalization.
- **When graph learning would pay off:** in an inductive model (GraphSAGE-style, on node features rather
  than node identity), updated in streaming, at a bank that sees enough of the graph.

## 6. Robustness of the R$ decision policy

`pixfraud study costs` · [`costs.py`](../src/pixfraud/studies/costs.py)

**Decision rule:**

| Policy | Net R$ (test) | Fraud loss prevented | Good customers stepped-up / blocked per 1k |
|---|---|---|---|
| Two score thresholds (main pipeline) | 436k ± 69k | 73.8% | 4.6 / 0.15 |
| Same two thresholds, on expected loss (p × amount) | 507k | 86.5% | 4.6 / 0.35 |
| **Per-payment expected cost** (calibrated p, amount, step-up efficacy) | **536k ± 46k** | **91.8%** | 6.0 / 1.0 |
| Same, calibrated on true labels (upper bound) | 545k | 93.5% | 7.0 / 1.5 |

- The v1 policy thresholds the score alone, so a R$20 and a R$5,000 payment with the same score get the same
  decision. **Bringing the amount in is worth +23% net R$.** About 70% of that comes from the amount itself,
  the rest from deciding by expected cost. Both stay well under the 2-per-1k block cap.

**Cost assumptions:** 12 misspecified scenarios. Friction R$0.25–5, wrongly blocked customer R$5–150, MED
recovery 0–30%, step-up efficacy against social engineering 5–50% and against takeover 50%.
- The default-tuned thresholds lose at most 1.3% of net R$ against thresholds tuned on the true costs. In 7
  scenarios the thresholds do not move at all.
- The scores are so separated that few payments sit near a threshold. **The assumptions matter much less
  than the decision rule.**

**Calibration:**
- A model trained on reported frauds predicts only 48% of the frauds that actually happen.
- Isotonic calibration on validation labels known 7 days later: 57%. On labels known at deploy time: 48%.
  On true labels: 78%.
- Expected-cost decisions still win with the under-calibrated probability, but a production system should
  recalibrate as reports mature.

**Label timing for threshold tuning:** tuning on validation labels known at day 42 or at day 49 gives the
*same* thresholds. The v1 shortcut of using day-49 labels did not flatter the results.

## 7. A second real dataset: IEEE-CIS

`pixfraud study ieee` · [`ieee.py`](../src/pixfraud/studies/ieee.py)

590,540 card-not-present transactions from Vesta (OpenML 46858, the Kaggle IEEE-CIS competition data), about 6
months, 3.5% fraud. The split is chronological 70/10/20 by `TransactionDT`, which leaves **4,064 test frauds**
(the ULB benchmark in v1 had 75). LightGBM runs over 3 seeds. Logistic regression is fit on a 150k-row train
sample. The raw file is not committed (licence: Kaggle / IEEE-CIS).

| Model (time split) | PR-AUC | ROC-AUC | Recall @ 1% alerts | Recall @ 5% alerts | R$ recall @ 5% |
|---|---|---|---|---|---|
| Logistic regression | 0.183 | 0.806 | 3.4% | 38.8% | 29.8% |
| LightGBM | 0.540 ± 0.002 | 0.903 | 25.6% | 58.1% | 55.5% |
| LightGBM, fraud weighted by amount | **0.544 ± 0.000** | 0.904 | 25.8% | **58.9%** | **55.9%** |
| LightGBM + per-card history | 0.539 ± 0.003 | 0.904 | 25.6% | 58.5% | 53.6% |
| *LightGBM, random split* | *0.847* | *0.969* | *28.8%* | *83.8%* | *82.4%* |

At a 1% budget only 1,181 payments can be flagged against 4,064 frauds, so 29% is the ceiling; LightGBM
reaches 88% of it.

**What carries over from the simulation:**
- **Trees over linear, by a wide margin** (PR-AUC 0.18 → 0.54). Real fraud is interactions and missing-value
  patterns, which a linear model cannot use.
- **Weighting frauds by amount is free.** A small gain in PR-AUC and R$ recall, and the variance across seeds
  disappears. Same direction as on Pix, smaller because card amounts are less spread out.

**What does not:**
- **Per-card history adds nothing here** (0.539 vs 0.540), although the model uses it (8% of the gain,
  `card_n_prev` is the 11th feature by gain). Vesta's anonymized `C*` (counts per card, address, email) and `D*`
  (days since previous events) columns already *are* point-in-time velocity features. The history lesson is
  "make sure they exist", not "build them twice". On Pix data, where no vendor ships them, they are the model.

**The headline:** a random split reports **PR-AUC 0.85 and 84% recall at 5% alerts**; the honest time split
gives 0.54 and 58%. Same model, same data, +57% PR-AUC from shuffling the rows. Part is the same card on both
sides of the split, part is fraud patterns that drift over 6 months. Any fraud benchmark with a random split
should be read with that gap in mind.
