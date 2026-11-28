"""Point-in-time feature state for Pix scoring.

One class serves training and serving: `features()` reads only what was known strictly before the
transaction, `update()` records it afterwards, and `apply_report()` records an MED claim at the
moment it arrives. Training replays history through the same object, so there is no
training/serving skew and no future information can leak in.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

DAY = 86_400.0
HOUR = 3_600.0

KEY_TYPES = {"cpf": 0, "phone": 1, "email": 2, "evp": 3, "cnpj": 4}

FEATURES = [
    "amount_log",
    "hour",
    "is_night",
    "is_qr",
    # payer behavior
    "payer_hist_n",
    "payer_tx_1h",
    "payer_tx_24h",
    "payer_amt_24h_log",
    "amount_vs_payer_mean",
    "amount_vs_payer_max",
    "secs_since_payer_last_tx_log",
    "payer_new_payees_24h",
    # device
    "device_new_for_payer",
    "device_age_for_payer_h_log",
    "payer_n_devices",
    "device_n_payers_7d",
    "device_reported_payers",
    # payee (DICT + history)
    "payee_new_for_payer",
    "payee_key_type",
    "payee_key_age_d_log",
    "payee_account_age_d_log",
    "payee_in_n_total",
    "payee_in_payers_24h",
    "payee_in_amt_24h_log",
    "payee_passthrough_24h",
    "payee_same_bank",
    # graph: reports known before t
    "payee_reports_known",
    "payee_device_neighbors_reported",
]


def _log(x: float) -> float:
    return math.log1p(max(x, 0.0))


@dataclass
class _Payer:
    n: int = 0
    sum_log: float = 0.0
    max_amt: float = 0.0
    last_ts: float = -math.inf
    recent: deque = field(default_factory=deque)  # (ts, amount) in last 24h
    new_payee_ts: deque = field(default_factory=deque)
    payees: set = field(default_factory=set)
    devices: dict = field(default_factory=dict)  # device -> first seen ts


@dataclass
class _Payee:
    n_in: int = 0
    inflow: deque = field(default_factory=deque)  # (ts, payer, amount)
    payers_24h: Counter = field(default_factory=Counter)
    in_amt_24h: float = 0.0
    outflow: deque = field(default_factory=deque)  # (ts, amount)
    out_amt_24h: float = 0.0
    reports: int = 0


class FeatureState:
    def __init__(
        self,
        key_info: dict[str, tuple[int, int, float]],
        account_created: dict[int, float],
        own_accounts: set[int] | None = None,
    ):
        """key_info: key -> (account_id, key_type_code, key_created_ts), as DICT returns it.

        own_accounts: accounts held at our bank. For any other payee we only know what DICT
        exposes (key and account age, fraud marks); its inflows and devices stay hidden (NaN).
        None means we see everything (single-bank world, used in tests).
        """
        self.key_info = key_info
        self.own = own_accounts
        self.account_created = account_created
        self.payers: dict[int, _Payer] = defaultdict(_Payer)
        self.payees: dict[int, _Payee] = defaultdict(_Payee)
        self.device_payers: dict[int, deque] = defaultdict(deque)  # device -> (ts, payer) in 7d
        self.device_payer_count: dict[int, Counter] = defaultdict(Counter)
        self.account_devices: dict[int, set] = defaultdict(set)  # account -> devices it used to pay
        self.device_accounts: dict[int, set] = defaultdict(set)
        self.reported_accounts: set[int] = set()  # payees with a known report (marked in DICT)
        self.reported_payers_by_device: dict[int, set] = defaultdict(set)
        self.tx_meta: dict[int, tuple[int, int, int]] = {}  # tx_id -> payer, payee, device

    # ------------------------------------------------------------------
    def features(self, ts: float, payer: int, payee_key: str, amount: float, device: int, channel: str):
        payee, ktype, kcreated = self.key_info.get(payee_key, (-1, 3, ts))
        p = self.payers[payer]
        self._prune_payer(p, ts)
        hour = (ts % DAY) / HOUR
        mean_amt = math.exp(p.sum_log / p.n) if p.n else 0.0

        tx_1h = sum(1 for t, _ in p.recent if t > ts - HOUR)
        amt_24h = sum(a for _, a in p.recent)

        dev_first = p.devices.get(device)
        dq = self.device_payers[device]
        cnt = self.device_payer_count[device]
        while dq and dq[0][0] < ts - 7 * DAY:
            _, old = dq.popleft()
            cnt[old] -= 1
            if cnt[old] == 0:
                del cnt[old]
        n_payers_dev = len(cnt) + (0 if payer in cnt else 1)

        q = self.payees[payee]
        self._prune_payee(q, ts)
        # rolling float sums leave residue near zero; treat < R$1 as empty and cap the ratio
        in_amt = q.in_amt_24h if q.in_amt_24h >= 1.0 else 0.0
        out_amt = q.out_amt_24h if q.out_amt_24h >= 1.0 else 0.0
        passthrough = min(out_amt / in_amt, 5.0) if in_amt > 0 else (5.0 if out_amt > 0 else 0.0)

        visible = self.own is None or payee in self.own
        nan = math.nan
        neigh_reported = 0
        if visible:
            for d in self.account_devices.get(payee, ()):
                neigh_reported += sum(
                    1 for a in self.device_accounts[d] if a != payee and a in self.reported_accounts
                )

        return [
            _log(amount),
            hour,
            float(hour >= 20 or hour < 6),
            float(channel == "qr"),
            p.n,
            tx_1h,
            len(p.recent),
            _log(amt_24h),
            amount / mean_amt if mean_amt else -1.0,
            amount / p.max_amt if p.max_amt else -1.0,
            _log(ts - p.last_ts) if p.n else -1.0,
            len(p.new_payee_ts),
            float(dev_first is None),
            _log((ts - dev_first) / HOUR) if dev_first is not None else 0.0,
            len(p.devices),
            n_payers_dev,
            len(self.reported_payers_by_device.get(device, ())),
            float(payee not in p.payees),
            ktype,
            _log((ts - kcreated) / DAY),
            _log((ts - self.account_created.get(payee, ts)) / DAY),
            q.n_in if visible else nan,
            len(q.payers_24h) if visible else nan,
            _log(in_amt) if visible else nan,
            passthrough if visible else nan,
            float(visible),
            q.reports,
            neigh_reported if visible else nan,
        ]

    # ------------------------------------------------------------------
    def update(self, tx_id: int, ts: float, payer: int, payee_key: str, amount: float, device: int) -> None:
        payee = self.key_info.get(payee_key, (-1, 3, ts))[0]
        p = self.payers[payer]
        p.n += 1
        p.sum_log += math.log(max(amount, 1.0))
        p.max_amt = max(p.max_amt, amount)
        p.last_ts = ts
        p.recent.append((ts, amount))
        if payee not in p.payees:
            p.payees.add(payee)
            p.new_payee_ts.append(ts)
        if device >= 0 and device not in p.devices:
            p.devices[device] = ts
        if device >= 0:
            self.device_payers[device].append((ts, payer))
            self.device_payer_count[device][payer] += 1
            self.account_devices[payer].add(device)
            self.device_accounts[device].add(payer)

        q = self.payees[payee]
        q.n_in += 1
        q.inflow.append((ts, payer, amount))
        q.payers_24h[payer] += 1
        q.in_amt_24h += amount
        # the payer's own outflow feeds its pass-through ratio as a payee
        out = self.payees[payer]
        out.outflow.append((ts, amount))
        out.out_amt_24h += amount
        self.tx_meta[tx_id] = (payer, payee, device)

    def apply_report(self, tx_id: int) -> None:
        meta = self.tx_meta.get(tx_id)
        if meta is None:
            return
        payer, payee, device = meta
        self.payees[payee].reports += 1  # DICT fraud mark: shared by every institution
        self.reported_accounts.add(payee)
        if device >= 0 and (self.own is None or payer in self.own):  # we only know our own claims
            self.reported_payers_by_device[device].add(payer)

    # ------------------------------------------------------------------
    @staticmethod
    def _prune_payer(p: _Payer, ts: float) -> None:
        while p.recent and p.recent[0][0] < ts - DAY:
            p.recent.popleft()
        while p.new_payee_ts and p.new_payee_ts[0] < ts - DAY:
            p.new_payee_ts.popleft()

    @staticmethod
    def _prune_payee(q: _Payee, ts: float) -> None:
        while q.inflow and q.inflow[0][0] < ts - DAY:
            _, payer, amt = q.inflow.popleft()
            q.in_amt_24h -= amt
            q.payers_24h[payer] -= 1
            if q.payers_24h[payer] == 0:
                del q.payers_24h[payer]
        while q.outflow and q.outflow[0][0] < ts - DAY:
            _, amt = q.outflow.popleft()
            q.out_amt_24h -= amt
