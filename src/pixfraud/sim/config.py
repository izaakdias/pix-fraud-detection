"""Simulation parameters. Every number is an assumption; docs/simulator.md explains each one."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    n_customers: int = 20_000
    n_merchants: int = 1_500
    days: int = 60
    # Day the fraud rings change tactics (adversarial drift). None turns drift off.
    drift_start_day: int | None = 50

    # Legitimate behavior
    mean_tx_per_day: float = 0.8
    p_contact: float = 0.55  # pay a known person
    p_merchant: float = 0.37  # pay a habitual merchant (QR / key)
    # the rest (~8%) is a first payment to someone new, which is legitimate and common
    p_device_change_per_day: float = 0.0015  # new phone
    p_night_owl: float = 0.12
    p_young_account: float = 0.10  # account opened between day -30 and the end of the window
    p_recent_evp: float = 0.15  # created a random (EVP) key recently

    # Institutions. The model is built from the point of view of bank 0 ("our bank"): it sees its own
    # customers fully, and other banks' accounts only through what DICT exposes.
    bank_shares: tuple[float, ...] = (0.30, 0.22, 0.15, 0.12, 0.08, 0.06, 0.04, 0.03)
    mule_bank_shares: tuple[float, ...] = (0.15, 0.08, 0.07, 0.10, 0.15, 0.20, 0.13, 0.12)

    # Share of new mule accounts that are old, bought accounts once the rings adapt
    p_aged_mule_before_drift: float = 0.25
    p_aged_mule_after_drift: float = 0.6

    # Fraud volume: victims attacked per day, by typology
    attacks_per_day: dict[str, float] = field(
        default_factory=lambda: {
            "social_engineering": 9.0,  # "falsa central": the victim authorizes the transfer
            "account_takeover": 5.0,  # fraudster on a new device
            "fake_relative": 8.0,  # "golpe do WhatsApp": one transfer to a fresh key
            "qr_tamper": 4.0,  # tampered QR code at a merchant
        }
    )
    # After drift_start_day the rings shift their mix and tactics
    drift_attacks_per_day: dict[str, float] = field(
        default_factory=lambda: {
            "social_engineering": 14.0,
            "account_takeover": 4.0,
            "fake_relative": 7.0,
            "qr_tamper": 4.0,
        }
    )

    # Mule accounts
    victims_per_mule: tuple[int, int] = (2, 8)
    mule_forward_share: tuple[float, float] = (0.80, 0.97)
    mule_forward_delay_min: tuple[float, float] = (3.0, 180.0)

    # Reporting (MED). Labels arrive late and some never arrive.
    p_report: dict[str, float] = field(
        default_factory=lambda: {
            "social_engineering": 0.70,
            "account_takeover": 0.90,
            "fake_relative": 0.65,
            "qr_tamper": 0.50,
        }
    )
    report_delay_median_h: float = 30.0
    report_delay_sigma: float = 1.0
    p_false_report: float = 0.0002  # "friendly fraud": a legit payment disputed

    # Adaptive rings (study 4). A mix over simulator.TACTICS, drawn per attack before / after
    # drift_start_day. None keeps the standard behavior, with the exact same random stream.
    tactics_before_drift: dict[str, float] | None = None
    tactics_after_drift: dict[str, float] | None = None
    attack_scale_after_drift: float = 1.0  # more attacks after the drift, to measure each tactic

    # BCB nighttime rule: 20h-6h transfers between people capped at R$1,000 by default
    night_limit_brl: float = 1_000.0
    p_raised_night_limit: float = 0.08
