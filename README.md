# pix-fraud-detection

Real-time fraud detection for **Pix**, Brazil's instant-payment system: 6+ billion transfers a month, settled
in seconds, with no chargeback. The project builds the whole loop: an agent-based simulator of fraud rings and mule
accounts, point-in-time features from one bank's point of view, training on labels that arrive late and
incomplete, a decision policy priced in R$, a sub-millisecond scoring API, and drift monitoring. The modeling
recipe is also checked on **real** fraud labels.

![CI](https://github.com/izaakdias/pix-fraud-detection/actions/workflows/ci.yml/badge.svg)

## Results

All numbers come from `./scripts/run_all.sh`. They are reported as mean ± std over 3 simulation seeds, with about
800 test frauds per seed. Test = days 42–60, scored against ground truth. The fraud rings change tactics on day 50.

### Pix stream (simulated, bank-0 view)

| | PR-AUC | fraud recall at 0.5% alert budget | fraud loss prevented* | good customers stepped-up / blocked per 1k |
|---|---|---|---|---|
| First-generation rules | 0.07 ± 0.02 | 8.5% | 14% ± 4% | 16.8 / 0.0 |
| **LightGBM, labels as known at cutoff** | **0.86 ± 0.01** | **80%** | **74% ± 6%** | **4.6 / 0.15** |
| LightGBM, oracle labels (upper bound) | 0.93 ± 0.01 | 87% | – | – |

\* The policy (approve / step-up / block) is tuned on validation and applied to test, with costs in [`decision.py`](src/pixfraud/models/decision.py).

**Recall by scam type** at the step-up threshold, before → after the rings adapt:

| Account takeover | Social engineering ("falsa central") | Fake relative ("golpe do WhatsApp") | Tampered QR |
|---|---|---|---|
| 99% → 100% | 94% → 81% | 91% → 86% | 77% → 75% (few cases, ±15pp) |

**Serving:** model scoring p99 = **1.0 ms**, HTTP round-trip p99 = **5.7 ms** (in-process, 3,000 test payments, laptop CPU).

### Real labels: ULB card fraud (OpenML 1597), chronological split

| | PR-AUC | recall at 0.5% alerts | R$ of fraud caught at 0.5% alerts |
|---|---|---|---|
| Logistic regression | 0.715 | 84% | 69% |
| LightGBM | 0.791 ± 0.008 | 83% | 75% ± 4% |
| **LightGBM, fraud weighted by amount at risk** | **0.803 ± 0.006** | 83% | **77% ± 0.1%** |

The test set has only 75 frauds, so read these as directional.

## What I learned

1. **Label delay costs about 7 points of PR-AUC, and almost all of it comes from frauds that are never reported.**
   Training on labels as known at the cutoff gives 0.86. The oracle gives 0.93. A 7-day maturity window made no
   measurable difference (0.86 vs 0.87 without it): a recent fraud gets reported eventually, but an unreported one
   stays labeled legit. More reporting (a better MED flow) is worth more than a smarter training window.
2. **A model only adapts to tactics it has seen.** In the ablation, every mule was a brand-new account before
   day 50. Recall fell from 98% to **36%** when the rings switched to old, bought accounts. With 25% old
   accounts in the training period, recall held at ~90%. Recall partly recovered on days 57–62, probably as
   shared DICT fraud marks on the new mules accumulated. That is a hypothesis, not something I measured.

   ![drift](reports/drift_recall.png)
3. **Label-free monitoring is harder than it looks.** In the ablation, score PSI stayed at ~0.002 while recall
   collapsed, so the score distribution barely moved. The **alert rate** was the signal: it dropped from 0.49% to
   0.27%. Raw feature PSI was useless as an alarm: features like key age trend with time and sat at ~0.5 in every
   window, drift or not.
4. **Step-up is not a universal fix.** It stops a fraudster on a stolen session, but in social engineering the victim
   is the one authenticating. The policy prices that per scam type, so it learns to *block* bursts to fresh keys
   instead of challenging them.
5. **Which bank you are matters.** My first version leaned 69% on the recipient's devices and inflows. The paying
   bank only sees those when the recipient is its own customer. For other banks it gets what DICT exposes: key
   and account age, and fraud marks. Modeling one bank's view made the metrics lower and honest.

![friction](reports/friction_vs_loss.png)

## How the data is made

There is no public Pix fraud dataset. Sampling features and writing the label as a function of them proves nothing,
so the simulator works the other way: **agents act, and the label is who caused the payment.**

- **40k customers** pay contacts, merchants, rent and new people. They change phones, open accounts and create random
  keys, so every fraud footprint also shows up in legit traffic.
- **4 scams**, each with its own process: social engineering, account takeover, fake relative and tampered QR.
  Mule accounts receive from several victims and pass the money on within minutes.
- **The BCB night limit** (R$1,000 from 20h to 6h) is respected by everyone, fraudsters included.
- **MED reports** arrive hours to days late, 10–50% of frauds are never reported, and 0.02% of legit payments are
  falsely disputed.
- **8 banks.** The model is bank 0, and it sees other banks' accounts only through DICT.

Full description, assumptions, and the four times the model exposed a shortcut in the simulator:
[docs/simulator.md](docs/simulator.md).

## Architecture

```
simulator ──► event stream (payments + MED reports, in time order)
                    │
                    ▼
            FeatureState.features()  ◄── same object in training replay and in the API
            payer: velocity, bursts, amount vs habit, new payee
            device: new for payer, shared across payers, linked to claims
            payee (DICT): key age/type, account age, fraud marks
            payee (own bank only): inflow, pass-through, mule-device graph
                    │
                    ▼
            LightGBM ──► score ──► policy: approve / step-up / block (+ reasons in Portuguese)
                                         tuned on R$ prevented − friction
```

Design decisions: [docs/decisions/](docs/decisions/).
- [Agent-based simulator](docs/decisions/0001-agent-based-simulator.md)
- [One feature state for training and serving](docs/decisions/0002-one-feature-state-for-train-and-serve.md)
- [Labels as known at cutoff](docs/decisions/0003-labels-as-known-at-cutoff.md)
- [Decide on money](docs/decisions/0004-decide-on-money.md)
- [Bank perspective](docs/decisions/0005-bank-perspective.md)

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[serve,dev]"
python -c "from sklearn.datasets import fetch_openml as f; import os; os.makedirs('data/raw', exist_ok=True); \
  f(data_id=1597, as_frame=True, parser='auto').frame.to_parquet('data/raw/creditcard_ulb.parquet')"
./scripts/run_all.sh      # every number above, ~6 min on a laptop
python scripts/serve.py   # API on localhost:8000
pytest
```

A social-engineering victim from the simulation (day 52), on their own phone, sending money to a mule that uses an
old phone key:

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d \
  '{"tx_id": 1638451, "ts": 4543556, "payer_id": 24154, "payee_key": "phone:0092161", "amount": 1710.53, "device_id": 24155}'
# {"score":0.0055,"action":"step_up","reasons":["valor alto","primeiro pagamento para este recebedor","valor muito acima do habitual"],...}
```

A second transfer to the same key a minute later scores **0.25**, with the reason "sequência rápida de transferências".
The burst is the signal.

## Tests worth reading

- `test_no_future_leakage`: the features of the first half of the stream are identical whether or not the second
  half exists.
- `test_other_bank_payee_is_only_seen_through_dict`: the bank-perspective rule.
- `test_reports_arrive_after_the_payment_and_not_all_frauds_are_reported`: the label model.
- `test_night_limit_respected_for_p2p`: this one caught a real simulator bug. A fraud burst that started at 19:58 did
  not re-check the limit after 20:00.

## Limitations

- The simulator encodes my assumptions about Brazilian fraud, so results are claims about this world. The real-data
  benchmark checks the method, not the Pix numbers.
- Costs (friction R$1, wrongly blocked customer R$15, step-up effectiveness per scam) are assumptions. Changing them
  moves the thresholds, not the model.
- The feature state is in-process. Production would back it with Redis/Aerospike and stream reports from MED/DICT.
- No graph neural network. The graph signal is hand-built: mule pass-through, shared devices and shared fraud marks.
  A GNN is the obvious next experiment.
