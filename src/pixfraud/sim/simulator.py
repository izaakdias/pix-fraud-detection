"""Agent-based Pix simulator.

The fraud label is never a formula of the features. Agents behave, and the label is a fact about
the process: a transaction is fraud when a fraud ring caused it. The model then has to find the
footprints those processes leave in the raw events (new device, fresh key, mule pass-through...).
Legitimate behavior produces the same footprints on purpose: people change phones, pay new keys,
pay rent at night, etc. That overlap is what makes the problem hard.

Outputs (pandas DataFrames, times in seconds from day 0):
  accounts      account_id, kind, created_ts, night_limit
  keys          key, account_id, key_type, created_ts
  transactions  tx_id, ts, payer_id, payee_key, payee_id, amount, device_id, channel,
                typology, attack_id, is_fraud
  reports       tx_id, report_ts       (MED claims: late, incomplete, a few false)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pixfraud.sim.config import SimConfig

DAY = 86_400.0
HOUR = 3_600.0
MIN = 60.0

FRAUD_TYPES = ("social_engineering", "account_takeover", "fake_relative", "qr_tamper")
# Evasion tactics a ring can pick per attack (only when SimConfig.tactics_* is set):
#   baseline   the standard behavior
#   aged_mule  receive on an old, bought account with an old key and some normal inbound history
#   slow       at most 2 transfers, 30-180 min apart (beats velocity and burst features)
#   mimic      each transfer capped near the victim's usual payment size (beats amount-vs-habit)
#   rat        account takeover through remote access on the victim's own phone (no new device)
#   combo      all of the above
TACTICS = ("baseline", "aged_mule", "slow", "mimic", "rat", "combo")


def _hour_profile(night_owl: bool) -> np.ndarray:
    h = np.arange(24)
    p = 0.15 + np.exp(-((h - 12.5) ** 2) / 8) + 1.2 * np.exp(-((h - 19.5) ** 2) / 6)
    if night_owl:
        p = np.roll(p, 3) + 0.25
    p[1:6] *= 0.15 if not night_owl else 0.6
    return p / p.sum()


@dataclass
class SimOutput:
    accounts: pd.DataFrame
    keys: pd.DataFrame
    transactions: pd.DataFrame
    reports: pd.DataFrame
    config: SimConfig


class _World:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.accounts: list[dict] = []
        self.keys: list[dict] = []
        self.tx: list[dict] = []
        self._next_device = 0
        self._key_seq = 0

    # ---------- entities ----------
    def new_device(self) -> int:
        self._next_device += 1
        return self._next_device

    def add_account(self, kind: str, created_ts: float, night_limit: float = 1_000.0) -> int:
        aid = len(self.accounts)
        # mules are opened mostly at small, fast-onboarding institutions
        shares = self.cfg.mule_bank_shares if kind == "mule" else self.cfg.bank_shares
        bank = int(self.rng.choice(len(shares), p=np.asarray(shares) / sum(shares)))
        self.accounts.append(
            {
                "account_id": aid,
                "kind": kind,
                "created_ts": created_ts,
                "night_limit": night_limit,
                "bank": bank,
            }
        )
        return aid

    def add_key(self, account_id: int, key_type: str, created_ts: float) -> str:
        self._key_seq += 1
        key = f"{key_type}:{self._key_seq:07d}"
        self.keys.append(
            {"key": key, "account_id": account_id, "key_type": key_type, "created_ts": created_ts}
        )
        return key


def simulate(cfg: SimConfig | None = None) -> SimOutput:
    cfg = cfg or SimConfig()
    w = _World(cfg)
    rng = w.rng
    horizon = cfg.days * DAY

    # ---------------- customers ----------------
    n = cfg.n_customers
    cust_ids = np.empty(n, dtype=np.int64)
    cust_keys: list[list[tuple[str, float]]] = []
    cust_created = np.empty(n)
    income = rng.lognormal(0.0, 0.6, n)  # relative spending power
    raised = rng.random(n) < cfg.p_raised_night_limit
    for i in range(n):
        # digital banks: a real share of legit customers opened their account days ago
        # and new accounts keep being opened during the whole window
        young = rng.random() < cfg.p_young_account
        created = (rng.uniform(-30, cfg.days) if young else -rng.uniform(30, 3_000)) * DAY
        cust_created[i] = created
        cid = w.add_account("customer", created, 5_000.0 if raised[i] else cfg.night_limit_brl)
        cust_ids[i] = cid
        ks = []
        for ktype, p_has, t_key in [
            ("cpf", 1.0, created + rng.uniform(0, 2) * HOUR),
            ("phone", 0.8, created + rng.uniform(0, 1) * max(-created, 3 * DAY)),
            ("email", 0.3, created + rng.uniform(0, 1) * max(-created, 3 * DAY)),
            # people create random keys to sell things online: fresh keys are common and legit
            ("evp", cfg.p_recent_evp, max(created, rng.uniform(-30, cfg.days * 0.5) * DAY)),
        ]:
            if rng.random() < p_has:
                ks.append((w.add_key(cid, ktype, t_key), t_key))
        cust_keys.append(ks)

    # ---------------- merchants ----------------
    merch_ids = np.empty(cfg.n_merchants, dtype=np.int64)
    merch_key: list[str] = []
    for j in range(cfg.n_merchants):
        created = -rng.uniform(60, 4_000) * DAY
        mid = w.add_account("merchant", created, 1e9)
        merch_ids[j] = mid
        merch_key.append(w.add_key(mid, "cnpj", created + 5 * DAY))
    merch_popularity = rng.zipf(1.3, cfg.n_merchants).astype(float)
    merch_popularity /= merch_popularity.sum()

    # social graph and habits
    n_contacts = rng.integers(5, 31, n)
    contacts = [rng.choice(n, size=k, replace=False) for k in n_contacts]
    n_fav = rng.integers(3, 13, n)
    favorites = [rng.choice(cfg.n_merchants, size=k, replace=False, p=merch_popularity) for k in n_fav]
    landlord = np.where(rng.random(n) < 0.3, rng.integers(0, n, n), -1)
    night_owl = rng.random(n) < cfg.p_night_owl
    profiles = {False: _hour_profile(False), True: _hour_profile(True)}

    # devices (one phone each; some change phone during the window)
    device = np.array([w.new_device() for _ in range(n)])
    change_at = np.where(
        rng.random(n) < 1 - (1 - cfg.p_device_change_per_day) ** cfg.days,
        rng.uniform(0, horizon, n),
        np.inf,
    )
    new_device = np.array([w.new_device() if np.isfinite(c) else -1 for c in change_at])

    def device_at(i: int, ts: float) -> int:
        return int(new_device[i]) if ts >= change_at[i] else int(device[i])

    weight = {"cpf": 0.45, "phone": 0.4, "email": 0.15, "evp": 0.5}

    def pick_key(i: int, ts: float) -> str | None:
        ks = [k for k, t in cust_keys[i] if t <= ts]  # a key can only be paid once it exists
        if not ks:
            return None
        p = np.array([weight[k.split(":")[0]] for k in ks])
        return ks[rng.choice(len(ks), p=p / p.sum())]

    def is_night(ts: float) -> bool:
        h = (ts % DAY) / HOUR
        return h >= 20 or h < 6

    # ---------------- legitimate traffic ----------------
    rate = rng.gamma(1.5, cfg.mean_tx_per_day / 1.5, n)
    counts = rng.poisson(rate * cfg.days)
    for i in range(n):
        k = counts[i]
        if k == 0:
            continue
        days = rng.integers(0, cfg.days, k)
        hours = rng.choice(24, size=k, p=profiles[bool(night_owl[i])])
        ts_all = days * DAY + hours * HOUR + rng.uniform(0, HOUR, k)
        kind = rng.random(k)
        for ts, u in zip(ts_all, kind):
            if ts < cust_created[i] + HOUR:  # no payments before the account exists
                continue
            if u < cfg.p_contact:
                rank = min(int(rng.zipf(1.6)), n_contacts[i]) - 1
                j = int(contacts[i][rank])
                payee_key, payee, channel = pick_key(j, ts), int(cust_ids[j]), "key"
                amount = rng.lognormal(np.log(80 * income[i]), 1.1)
            elif u < cfg.p_contact + cfg.p_merchant:
                rank = min(int(rng.zipf(1.5)), n_fav[i]) - 1
                m = int(favorites[i][rank])
                payee_key, payee, channel = merch_key[m], int(merch_ids[m]), "qr"
                amount = rng.lognormal(np.log(45 * income[i]), 0.9)
            else:  # first payment to someone new
                if rng.random() < 0.6:
                    j = int(rng.integers(0, n))
                    payee_key, payee, channel = pick_key(j, ts), int(cust_ids[j]), "key"
                    amount = rng.lognormal(np.log(120 * income[i]), 1.2)
                else:
                    m = int(rng.choice(cfg.n_merchants, p=merch_popularity))
                    payee_key, payee, channel = merch_key[m], int(merch_ids[m]), "qr"
                    amount = rng.lognormal(np.log(60 * income[i]), 1.0)
            if payee_key is None:
                continue
            if channel == "key" and is_night(ts):
                amount = min(amount, w.accounts[cust_ids[i]]["night_limit"])
            w.tx.append(_tx(ts, cust_ids[i], payee_key, payee, amount, device_at(i, ts), channel))
        # monthly rent: a large, legitimate transfer
        if landlord[i] >= 0:
            j = int(landlord[i])
            rent = rng.lognormal(np.log(1_400 * income[i]), 0.25)
            for d in range(4, cfg.days, 30):
                ts = d * DAY + rng.uniform(8, 23) * HOUR
                key = pick_key(j, ts)
                if key is None or ts < cust_created[i] + HOUR:
                    continue
                amt = min(rent, w.accounts[cust_ids[i]]["night_limit"]) if is_night(ts) else rent
                w.tx.append(_tx(ts, cust_ids[i], key, int(cust_ids[j]), amt, device_at(i, ts), "key"))

    # ---------------- fraud rings ----------------
    tier2 = [w.add_account("mule_t2", -rng.uniform(100, 900) * DAY) for _ in range(40)]
    cashout = [w.add_account("cashout", -rng.uniform(300, 2000) * DAY) for _ in range(6)]
    cashout_keys = [w.add_key(a, "cnpj", -200 * DAY) for a in cashout]
    tier2_keys = [w.add_key(a, "evp", -rng.uniform(10, 90) * DAY) for a in tier2]
    ring_devices = [w.new_device() for _ in range(25)]  # fraudsters' phones, reused across victims
    mule_devices = [w.new_device() for _ in range(30)]  # one phone runs several mule accounts

    mule_state: dict[str, dict] = {}
    tactic_mode = cfg.tactics_before_drift is not None or cfg.tactics_after_drift is not None

    def get_mule(ts: float, typ: str, force_aged: bool = False) -> tuple[int, str]:
        drifted = cfg.drift_start_day is not None and ts >= cfg.drift_start_day * DAY
        slot = f"{typ}:aged" if force_aged else typ
        st = mule_state.get(slot)
        if st is None or st["left"] <= 0 or (drifted and not st["post_drift"]):
            if force_aged:
                aged = True
            else:
                # with explicit tactics, the drift is the tactic mix itself, not a higher aged share
                p_after = cfg.p_aged_mule_before_drift if tactic_mode else cfg.p_aged_mule_after_drift
                aged = rng.random() < (p_after if drifted else cfg.p_aged_mule_before_drift)
            if aged:  # bought/rented old accounts with old CPF/phone keys
                created = ts - rng.uniform(200, 2_000) * DAY
                aid = w.add_account("mule", created)
                key = w.add_key(aid, rng.choice(["cpf", "phone"]), created + rng.uniform(10, 150) * DAY)
                # some normal-looking inbound history to blend in
                for _ in range(int(rng.integers(3, 15))):
                    t0 = ts - rng.uniform(1, 30) * DAY
                    if t0 > 0:
                        j = int(rng.choice(established))
                        w.tx.append(
                            _tx(
                                t0,
                                cust_ids[j],
                                key,
                                aid,
                                rng.lognormal(np.log(60), 0.8),
                                device_at(j, t0),
                                "key",
                            )
                        )
            else:  # fresh account, random key created right before use
                created = ts - rng.uniform(0.5, 20) * DAY
                aid = w.add_account("mule", created)
                key = w.add_key(aid, "evp", max(created, ts - rng.lognormal(np.log(2.0), 1.0) * DAY))
            lo, hi = cfg.victims_per_mule
            st = {
                "aid": aid,
                "key": key,
                "left": int(rng.integers(lo, hi + 1)),
                "aged": aged,
                "post_drift": drifted,
                "device": int(rng.choice(mule_devices)),
            }
            mule_state[slot] = st
        st["left"] -= 1
        return st["aid"], st["key"]

    def forward(mule_aid: int, ts: float, amount: float) -> None:
        mdev = next(s["device"] for s in mule_state.values() if s["aid"] == mule_aid)
        share = rng.uniform(*cfg.mule_forward_share)
        t1 = ts + rng.uniform(*cfg.mule_forward_delay_min) * MIN
        k = int(rng.integers(0, len(tier2)))
        w.tx.append(_tx(t1, mule_aid, tier2_keys[k], tier2[k], amount * share, mdev, "key", "mule_forward"))
        t2 = t1 + rng.uniform(10, 600) * MIN
        c = int(rng.integers(0, len(cashout)))
        w.tx.append(
            _tx(t2, tier2[k], cashout_keys[c], cashout[c], amount * share * 0.97, -1, "key", "mule_forward")
        )

    reports: list[dict] = []
    attack_id = 0
    scale = n / 20_000  # attack rates are given per 20k customers
    established = np.flatnonzero(cust_created < -30 * DAY)  # victims with savings and history
    for d in range(cfg.days):
        drifted = cfg.drift_start_day is not None and d >= cfg.drift_start_day
        rates = cfg.drift_attacks_per_day if drifted else cfg.attacks_per_day
        for typ in FRAUD_TYPES:
            for _ in range(
                rng.poisson(rates[typ] * scale * (cfg.attack_scale_after_drift if drifted else 1.0))
            ):
                attack_id += 1
                i = int(rng.choice(established))
                mix = cfg.tactics_after_drift if drifted else cfg.tactics_before_drift
                tactic = _draw_tactic(rng, mix) if mix else "baseline"
                combo = tactic == "combo"
                victim = int(cust_ids[i])
                limit = w.accounts[victim]["night_limit"]
                if typ == "social_engineering":
                    t = d * DAY + rng.uniform(9, 20) * HOUR
                    balance = rng.lognormal(np.log(2_500 * income[i]), 0.8)
                    k = int(rng.integers(2, 7)) if drifted else int(rng.integers(1, 5))
                    total = balance * rng.uniform(0.4, 0.95)
                    parts = total * rng.dirichlet(np.ones(k))
                    dev, channel = device_at(i, t), "key"  # the victim's own phone
                elif typ == "account_takeover":
                    night = rng.random() < (0.3 if drifted else 0.7)
                    t = d * DAY + (rng.uniform(0, 5) if night else rng.uniform(9, 19)) * HOUR
                    k = int(rng.integers(2, 6))
                    cap = limit if is_night(t) else 20_000
                    balance = rng.lognormal(np.log(3_000 * income[i]), 0.7)
                    parts = np.minimum(balance * rng.dirichlet(np.ones(k)) * 0.95, cap * 0.98)
                    if tactic in ("rat", "combo"):  # remote access: the victim's own phone
                        dev, channel = device_at(i, t), "key"
                    else:
                        dev, channel = int(rng.choice(ring_devices)), "key"
                elif typ == "fake_relative":
                    t = d * DAY + rng.uniform(8, 22) * HOUR
                    k = 1 if rng.random() < 0.75 else 2
                    parts = np.minimum(rng.lognormal(np.log(900), 0.6, k), 5_000)
                    dev, channel = device_at(i, t), "key"
                else:  # qr_tamper
                    t = d * DAY + rng.uniform(10, 22) * HOUR
                    k = 1
                    parts = np.array([rng.lognormal(np.log(150), 0.9)])
                    dev, channel = device_at(i, t), "qr"
                if is_night(t) and channel == "key":
                    parts = np.minimum(parts, limit * 0.98)
                if tactic == "slow" or combo:
                    if len(parts) > 2:  # same money in at most two transfers
                        parts = np.array([parts[: len(parts) // 2].sum(), parts[len(parts) // 2 :].sum()])
                if tactic == "mimic" or combo:
                    parts = np.minimum(parts, 2.0 * 80 * income[i])  # near what the victim usually pays
                mule, mkey = get_mule(t, typ, force_aged=tactic == "aged_mule" or combo)
                ts = t
                positions = []
                for amt in parts:
                    if is_night(ts) and channel == "key":  # each transfer of a burst checks the rule
                        amt = min(amt, limit * 0.98)
                    positions.append(len(w.tx))
                    w.tx.append(
                        _tx(ts, victim, mkey, mule, float(amt), dev, channel, typ, attack_id, 1, tactic)
                    )
                    forward(mule, ts, float(amt))
                    ts += (
                        rng.uniform(30, 180) * MIN
                        if (tactic == "slow" or combo)
                        else rng.uniform(1, 12) * MIN
                    )
                if rng.random() < cfg.p_report[typ]:
                    med = cfg.report_delay_median_h * (0.3 if typ == "account_takeover" else 1.0)
                    delay = rng.lognormal(np.log(med), cfg.report_delay_sigma) * HOUR
                    last_ts = w.tx[positions[-1]]["ts"]
                    for p in positions:
                        reports.append({"_pos": p, "report_ts": last_ts + delay})

    # ---------------- assemble ----------------
    tx = pd.DataFrame(w.tx)
    tx["_pos"] = np.arange(len(tx))
    tx = tx[(tx.ts >= 0) & (tx.ts < horizon)].sort_values("ts", kind="stable").reset_index(drop=True)
    tx["tx_id"] = np.arange(len(tx))
    tx["amount"] = tx["amount"].round(2).clip(lower=1.0)
    pos_to_id = dict(zip(tx["_pos"], tx["tx_id"]))
    rep = [
        {"tx_id": int(pos_to_id[x["_pos"]]), "report_ts": x["report_ts"]}
        for x in reports
        if x["_pos"] in pos_to_id
    ]
    legit = tx.index[(tx.is_fraud == 0) & (tx.typology == "legit")]
    false = rng.choice(legit, size=int(len(legit) * cfg.p_false_report), replace=False)
    for idx in false:
        rep.append(
            {
                "tx_id": int(tx.at[idx, "tx_id"]),
                "report_ts": tx.at[idx, "ts"] + rng.lognormal(np.log(48), 1) * HOUR,
            }
        )
    reports_df = pd.DataFrame(rep, columns=["tx_id", "report_ts"]).drop_duplicates("tx_id")

    cols = [
        "tx_id",
        "ts",
        "payer_id",
        "payee_key",
        "payee_id",
        "amount",
        "device_id",
        "channel",
        "typology",
        "attack_id",
        "is_fraud",
        "tactic",
    ]
    return SimOutput(
        accounts=pd.DataFrame(w.accounts),
        keys=pd.DataFrame(w.keys),
        transactions=tx[cols],
        reports=reports_df.sort_values("report_ts").reset_index(drop=True),
        config=cfg,
    )


def _draw_tactic(rng: np.random.Generator, mix: dict[str, float]) -> str:
    names = list(mix)
    p = np.array([mix[n] for n in names], dtype=float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def _tx(
    ts,
    payer,
    payee_key,
    payee,
    amount,
    device,
    channel,
    typology="legit",
    attack_id=0,
    is_fraud=0,
    tactic="none",
):
    return {
        "ts": float(ts),
        "payer_id": int(payer),
        "payee_key": payee_key,
        "payee_id": int(payee),
        "amount": float(amount),
        "device_id": int(device),
        "channel": channel,
        "typology": typology,
        "attack_id": int(attack_id),
        "is_fraud": int(is_fraud),
        "tactic": tactic,
    }
