"""Feature contract. Jaimin Ashokkumar Purohit, 2025EM1200262."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
RAW_SHA256 = "90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1"
COLUMN_MAP = {
    "Call  Failure": "call_failures",
    "Complains": "complaints",
    "Subscription  Length": "subscription_months",
    "Charge  Amount": "charge_band",
    "Seconds of Use": "seconds_of_use",
    "Frequency of use": "call_frequency",
    "Frequency of SMS": "sms_frequency",
    "Distinct Called Numbers": "distinct_called_numbers",
    "Tariff Plan": "tariff_plan",
}
NUMERIC = [n for n in COLUMN_MAP.values() if n != "tariff_plan"]
CATEGORICAL = ["tariff_plan"]
FEATURES = NUMERIC + CATEGORICAL
EXCLUDED = ["Status", "Customer Value", "Age Group", "Age"]
TARIFF_MAP = {1: "pay_as_you_go", 2: "contract"}
FN_PENALTY = (
    10.0  # Explicit illustrative business assumption, not a measured monetary cost.
)
FP_PENALTY = 1.0
