# The Pix simulator

There is no public Pix fraud dataset. The usual shortcut, sampling features and then writing the label
as a function of those features, produces a model that rediscovers the formula and proves nothing.
This simulator works the other way around. Agents act, and the label is a fact about who caused a
payment. The model then has to recover the footprints those processes leave in raw events.

All parameters live in [`src/pixfraud/sim/config.py`](../src/pixfraud/sim/config.py). They are
assumptions, and the reasoning for each one is below. None of them were tuned to make the model look good.
Several were changed **because** the model looked too good (see "Calibration history").

## World

| Entity | What it does |
|---|---|
| Customers (40k) | Pay contacts (Zipf), habitual merchants (QR), and sometimes someone new. Some pay rent monthly (large, legit). 12% are night owls. ~10% of accounts are opened during the window. |
| Merchants (1.5k) | Receive QR payments. Popularity is Zipf, so a few merchants receive a lot, including false disputes. |
| Keys (DICT) | CPF, phone, email, random (EVP), CNPJ. Each has a creation time. 15% of customers create a fresh EVP key, because fresh keys are common and legitimate. |
| Devices | One phone per customer. Some change phone mid-window (a legit "new device"). |
| Banks | 8 institutions. The model takes the view of bank 0 (30% share). Mules concentrate in small, fast-onboarding banks. |

## Fraud typologies

| Typology | Process | Footprint it leaves (and the legit behavior that blurs it) |
|---|---|---|
| Social engineering ("falsa central") | Daytime. The victim, on their **own phone**, sends 1–4 transfers (2–6 after drift) to a mule within minutes. | A burst of payments to a new payee and a fresh key. There is no device signal, and step-up rarely stops it because the victim authenticates. |
| Account takeover | A fraudster's phone, **reused across victims**, sends 2–5 transfers, mostly at night (daytime after drift). It respects the BCB night limit, splitting amounts. | A new device for the payer, a device shared across victims, and bursts. Blurred by legit phone changes. |
| Fake relative ("golpe do WhatsApp") | One transfer (sometimes two) of R$300–3,000 to a fresh key. | A new payee, a fresh key, and an unusual amount. Blurred by people paying new contacts, a common behavior. |
| QR tamper | A payment of merchant-like size to a mule instead of the merchant. | A new payee with a fresh key, at a merchant-like amount. |

**Mules.** Each mule account serves 2–8 victims, then is replaced. It forwards 80–97% of what it receives
to tier-2 accounts within minutes to hours, and those cash out. Before day 50, 25% of new mules are old
bought accounts, with old CPF/phone keys and some normal-looking inbound history. After day 50 that share is 60%.

**Night limit.** From 20h to 6h, person-to-person transfers are capped at R$1,000 unless the customer raised
the limit (8%). Both legit users and fraudsters respect it, and the tests check it per transfer.

## Evasion tactics (optional)

`SimConfig.tactics_before_drift` and `tactics_after_drift` give the rings a mix of evasion tactics, drawn per attack:
`baseline`, `aged_mule` (old bought account), `slow` (at most 2 transfers, 30–180 min apart), `mimic` (each transfer
near the victim's usual size), `rat` (account takeover from the victim's own phone) and `combo` (all of them). When
both are `None`, the default, the simulator produces exactly the same stream as before. They are used by the
adaptive-rings study ([studies.md §4](studies.md#4-rings-that-adapt-to-the-model)).

## Labels: late, incomplete, noisy

- A victim reports through MED with probability 50–90%, depending on the typology. The report arrives after a
  lognormal delay with a median of ~30h (~9h for account takeover, because a stolen account gets noticed fast).
- 0.02% of legit payments get a false report ("friendly fraud"), drawn uniformly from all legit payments, so popular merchants collect the most.
- At the training cutoff (day 42), only ~70% of training-window frauds and ~60% of last-week frauds are known.

## What bank 0 can see

| Information | Own customer | Payee at another bank |
|---|---|---|
| Payment history, devices, bursts | yes | no |
| Key creation time, key type, account opening date | yes | yes (DICT) |
| Fraud marks on the key/account | yes | yes (DICT marks are shared) |
| Inflow, pass-through, devices of the payee | yes | **no**: these are NaN in the features |

## Calibration history (the model kept catching shortcuts)

1. **v1:** No legit account was young, so 93% of the model's gain came from payee account age. After
   the rings switched to old accounts, recall dropped to 0%. *Fix:* legit young accounts.
2. **v2:** The model leaned 69% on "devices of the payee linked to reported accounts", which the paying
   bank cannot see for other banks. *Fix:* the bank-0 perspective.
3. **v3:** Young legit accounts were all opened before day 0, so by the test window none were young
   anymore. Attacks also did not scale with population. *Fix:* accounts opened throughout the window, and
   attack rates per 20k customers.
4. **v4:** Before the drift, every mule was brand new, so pre-drift recall was ~100%. *Fix:* 25% of
   mules are old accounts even before the drift. The v4 setup with 0% is kept as an ablation
   (`--aged-before 0`).
