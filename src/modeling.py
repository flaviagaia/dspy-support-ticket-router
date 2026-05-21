from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from .data_factory import build_sample_dataset


def _read_rows(path: str) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _manual_router(text: str) -> str:
    normalized = text.lower()
    if any(keyword in normalized for keyword in ["beneficiary", "bank transfer"]):
        return "beneficiary_transfer"
    return "cash_withdrawal"


def _evaluate_predictions(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    labels = sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "labels": labels,
        "confusion_matrix": matrix.tolist(),
    }


def _train_test_rows(rows: List[Dict[str, str]]) -> tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    test_ids = {"SUP-1003", "SUP-1014", "SUP-1017", "SUP-1020", "SUP-1021", "SUP-1022"}
    train_rows = [row for row in rows if row["ticket_id"] not in test_ids]
    test_rows = [row for row in rows if row["ticket_id"] in test_ids]
    return train_rows, test_rows


def _prediction_rows(test_rows: List[Dict[str, str]], predictions: List[str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for row, prediction in zip(test_rows, predictions):
        rows.append(
            {
                "ticket_id": row["ticket_id"],
                "text": row["text"],
                "actual_intent": row["intent"],
                "predicted_intent": prediction,
                "correct": prediction == row["intent"],
            }
        )
    return rows


def run_modeling(base_dir: Path) -> Dict[str, object]:
    dataset_info = build_sample_dataset(base_dir)
    rows = _read_rows(dataset_info["dataset_path"])
    train_rows, test_rows = _train_test_rows(rows)
    x_train = [row["text"] for row in train_rows]
    y_train = [row["intent"] for row in train_rows]
    x_test = [row["text"] for row in test_rows]
    y_test = [row["intent"] for row in test_rows]

    manual_predictions = [_manual_router(text) for text in x_test]
    manual_metrics = _evaluate_predictions(y_test, manual_predictions)
    manual_prediction_rows = _prediction_rows(test_rows, manual_predictions)

    sklearn_router = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 3))),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced", C=3.0)),
        ]
    )
    sklearn_router.fit(x_train, y_train)
    sklearn_predictions = sklearn_router.predict(x_test)
    sklearn_metrics = _evaluate_predictions(y_test, list(sklearn_predictions))
    sklearn_prediction_rows = _prediction_rows(test_rows, list(sklearn_predictions))

    processed_dir = base_dir / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_path = processed_dir / "dspy_support_router_report.json"
    report = {
        "dataset_source": dataset_info["dataset_source"],
        "row_count": len(rows),
        "intent_count": len(sorted({row["intent"] for row in rows})),
        "train_row_count": len(train_rows),
        "test_row_count": len(test_rows),
        "baseline_router": {
            "name": "manual_keyword_router",
            **manual_metrics,
        },
        "dspy_ready_router": {
            "name": "signature_ready_classifier_baseline",
            "intended_dspy_signature": "ticket_text -> intent",
            **sklearn_metrics,
        },
        "improvement_over_manual_f1": round(sklearn_metrics["f1_macro"] - manual_metrics["f1_macro"], 4),
        "manual_router_errors": [row for row in manual_prediction_rows if not row["correct"]],
        "dspy_ready_router_errors": [row for row in sklearn_prediction_rows if not row["correct"]],
        "report_artifact": str(Path("data") / "processed" / "dspy_support_router_report.json"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
