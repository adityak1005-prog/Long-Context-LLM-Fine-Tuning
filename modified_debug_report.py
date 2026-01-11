import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from collections import Counter


def generate_debug_report(results_df, output_prefix="debug"):
    y_true = results_df["true_label"]
    y_pred = results_df["predicted_label"]

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

    # -----------------------------
    # NEW: epistemic diagnostics
    # -----------------------------
    epistemic_counter = Counter()

    for _, row in results_df.iterrows():
        for ev in row["evidence"]:
            epistemic_counter[ev["epistemic_label"]] += 1

    print("\nEpistemic Distribution:")
    for k, v in epistemic_counter.items():
        print(f"{k}: {v}")

    # -----------------------------
    # NEW: enhanced FN / FP reports
    # -----------------------------
    false_negatives = results_df[
        (results_df["true_label"] == 0) &
        (results_df["predicted_label"] == 1)
    ]

    false_positives = results_df[
        (results_df["true_label"] == 1) &
        (results_df["predicted_label"] == 0)
    ]

    def enrich(df):
        enriched = []
        for _, row in df.iterrows():
            enriched.append({
                "book": row["book"],
                "backstory": row["backstory"],
                "contradiction_score": row.get("contradiction_score", 0.0),
                "num_contradict_chunks": sum(
                    1 for ev in row["evidence"]
                    if ev["epistemic_label"] == "contradicts"
                ),
                "evidence": row["evidence"]
            })
        return pd.DataFrame(enriched)

    enrich(false_negatives).to_csv(f"{output_prefix}_false_negatives.csv", index=False)
    enrich(false_positives).to_csv(f"{output_prefix}_false_positives.csv", index=False)

    # -----------------------------
    # NEW: sanity check
    # -----------------------------
    for _, row in false_positives.iterrows():
        contradicts = any(
            ev["epistemic_label"] == "contradicts"
            for ev in row["evidence"]
        )
        assert contradicts, (
            "Contradiction predicted with zero contradiction evidence"
        )
