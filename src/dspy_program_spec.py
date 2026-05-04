from __future__ import annotations

from typing import Dict, List


DSPY_SIGNATURE = "ticket_text -> intent"

DSPY_SYSTEM_GOAL = (
    "Route a user support ticket to the correct banking intent category using concise, reliable text classification."
)

FEW_SHOT_EXAMPLES: List[Dict[str, str]] = [
    {
        "ticket_text": "the transfer to my friend failed and money is missing",
        "intent": "beneficiary_transfer",
    },
    {
        "ticket_text": "cash withdrawal was declined but balance was reduced",
        "intent": "cash_withdrawal",
    },
    {
        "ticket_text": "scheduled transfer to beneficiary account is still pending",
        "intent": "beneficiary_transfer",
    },
    {
        "ticket_text": "atm cash was not dispensed but the account changed",
        "intent": "cash_withdrawal",
    },
]


def export_spec() -> Dict[str, object]:
    return {
        "signature": DSPY_SIGNATURE,
        "system_goal": DSPY_SYSTEM_GOAL,
        "few_shot_examples": FEW_SHOT_EXAMPLES,
    }
