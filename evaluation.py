import pandas as pd
import numpy as np
from consistency_checker import ConsistencyChecker
from train_model import extract_features
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate():
    df = pd.read_csv("dataset/train.csv")

    # Normalize labels
    df["label_clean"] = df["label"].astype(str).str.lower().str.strip()
    df["y_true"] = df["label_clean"].map({
        "consistent": 1,
        "contradict": 0
    })

    if df["y_true"].isna().any():
        print("⚠️ Unmapped labels:")
        print(df[df["y_true"].isna()]["label"].value_counts())
        raise ValueError("Fix label mapping.")

    checker = ConsistencyChecker()
    clf = joblib.load("trained_verifier.joblib")

    y_true = []
    y_pred = []

    false_positives = []
    false_negatives = []

    print("Evaluating...")

    for i, (_, row) in enumerate(df.iterrows(), 1):
        result = checker.predict_row(row, k=5)
        feats = extract_features(result)

        pred = clf.predict([feats])[0]
        true = row["y_true"]

        y_true.append(true)
        y_pred.append(pred)

        record = {
            "id": row["id"],
            "book_name": row["book_name"],
            "backstory": row["content"],
            "true_label": "consistent" if true == 1 else "contradict",
            "predicted_label": "consistent" if pred == 1 else "contradict",
            "reason": result["reason"],
            "trigger": result.get("trigger", "classifier"),
            "evidence": result["evidence"]
        }

        # False Positive: predicted contradict, actually consistent
        if pred == 0 and true == 1:
            false_positives.append(record)

        # False Negative: predicted consistent, actually contradict
        if pred == 1 and true == 0:
            false_negatives.append(record)

        if i % 10 == 0:
            print(f"Processed {i}/{len(df)}")

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print("\n=== Evaluation Results ===")
    print("Accuracy:", acc)
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["contradict", "consistent"]))

    # Save detailed error reports
    pd.DataFrame(false_positives).to_csv("false_positives_detailed.csv", index=False)
    pd.DataFrame(false_negatives).to_csv("false_negatives_detailed.csv", index=False)

    print("\nSaved:")
    print("→ false_positives_detailed.csv")
    print("→ false_negatives_detailed.csv")


if __name__ == "__main__":
    evaluate()
