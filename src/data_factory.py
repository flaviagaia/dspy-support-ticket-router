from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List


PUBLIC_DATASET_REFERENCE = {
    "primary_dataset": {
        "name": "Banking77",
        "url": "https://huggingface.co/datasets/PolyAI/banking77",
        "role": "Intent classification benchmark with 77 banking support intents used in DSPy documentation examples.",
    },
    "dspy_reference": {
        "name": "DSPy classification optimization example",
        "url": "https://dspy.ai/",
        "role": "Official DSPy documentation showcasing prompt optimization for classification with Banking77.",
    },
    "notes": [
        "The runtime dataset in this repository is a small local sample inspired by Banking77 to keep the project lightweight and reproducible.",
        "The project is designed to compare a manual router against a DSPy-ready routing architecture.",
    ],
}


SAMPLE_ROWS = [
    {"ticket_id": "SUP-1001", "text": "my card was captured by the atm and i need help", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1002", "text": "why is my cash withdrawal showing reversed", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1003", "text": "i transferred money but it did not arrive", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1004", "text": "bank transfer is pending since yesterday", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1005", "text": "cash withdrawal limit is too low for this weekend", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1006", "text": "my cash withdrawal was charged twice", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1007", "text": "i forgot my pin and cannot use the card", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1008", "text": "the transfer to my friend failed and money is missing", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1009", "text": "cash was not delivered even though the atm debited me", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1010", "text": "why is there a bank transfer fee on this payment", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1011", "text": "cash withdrawal was declined but balance was reduced", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1012", "text": "beneficiary bank transfer was cancelled automatically", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1013", "text": "recipient did not get the transfer i sent this morning", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1014", "text": "atm cash was not dispensed but the account changed", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1015", "text": "scheduled transfer to beneficiary account is still pending", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1016", "text": "i need help because the atm debit happened without cash", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1017", "text": "recipient account still has not received the payment i routed", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1018", "text": "my payout to another bank account remains in processing", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1019", "text": "the machine debited me but did not hand out any notes", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1020", "text": "self service terminal kept my card after the withdrawal attempt", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1021", "text": "my external payment to the recipient is stuck in review", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1022", "text": "i tried to take money out but the dispenser failed", "intent": "cash_withdrawal"},
    {"ticket_id": "SUP-1023", "text": "the payee was not credited after i moved funds out", "intent": "beneficiary_transfer"},
    {"ticket_id": "SUP-1024", "text": "account was charged during the withdrawal attempt and no money came out", "intent": "cash_withdrawal"},
]


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_sample_dataset(base_dir: Path) -> Dict[str, str]:
    raw_dir = base_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = raw_dir / "support_tickets.csv"
    reference_path = raw_dir / "public_dataset_reference.json"

    _write_csv(dataset_path, SAMPLE_ROWS)
    reference_path.write_text(json.dumps(PUBLIC_DATASET_REFERENCE, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "dataset_source": "banking77_style_local_sample",
        "dataset_path": str(dataset_path),
        "dataset_reference_path": str(reference_path),
    }
