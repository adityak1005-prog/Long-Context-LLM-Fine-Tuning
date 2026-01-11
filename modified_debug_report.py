import pandas as pd
import numpy as np
from consistency_checker import ConsistencyChecker
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import time


def extract_features(result):
    max_weighted_contradiction = 0
    sum_weighted_contradiction = 0
    contradiction_count = 0
    similarities = []

    for r in result["evidence"]:
        similarities.append(r["similarity"])
        if r["label"] == "CONTRADICTION":
            contradiction_count += 1
            max_weighted_contradiction = max(
                max_weighted_contradiction,
                r["weighted_score"]
            )
            sum_weighted_contradiction += r["weighted_score"]

    contradiction_density = contradiction_count / max(1, len(result["evidence"]))
    mean_similarity = np.mean(similarities) if similarities else 0
    max_similarity = max(similarities) if similarities else 0

    return [
        max_weighted_contradiction,
        sum_weighted_contradiction,
        contradiction_density,
        mean_similarity,
        max_similarity
    ]


def main():
    df = pd.read_csv("dataset/train.csv")

    df["label_clean"] = df["label"].astype(str).str.lower().str.strip()
    df["y"] = df["label_clean"].map({"consistent": 1, "contradict": 0})

    if df["y"].isna().any():
        print("⚠️ Unmapped labels:")
        print(df[df["y"].isna()]["label"].value_counts())
        raise ValueError("Fix label mapping.")

    checker = ConsistencyChecker()

    X, y = [], []
    all_results = []

    all_similarities = []
    kept_counts = []
    dropped_counts = []

    start_time = time.time()
    total = len(df)

    print("Extracting features + collecting debug info...")

    for i, (_, row) in enumerate(df.iterrows(), 1):
        res = checker.predict_row(row, k=5)
        feats = extract_features(res)

        X.append(feats)
        y.append(row["y"])
        all_results.append(res)

        kept = 0
        dropped = 0

        for r in res["evidence"]:
            sim = r["similarity"]
            all_similarities.append(sim)

            if sim >= checker.hard_sim_gate:
                kept += 1
            else:
                dropped += 1

        kept_counts.append(kept)
        dropped_counts.append(dropped)

        elapsed = time.time() - start_time
        avg_time = elapsed / i
        eta = avg_time * (total - i)

        if i % 5 == 0 or i == total:
            print(
                f"[{i}/{total}] done | "
                f"Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))} | "
                f"ETA: {time.strftime('%H:%M:%S', time.gmtime(eta))}"
            )

    X = np.array(X)
    y = np.array(y)

    # ========================
    # DEBUG REPORT
    # ========================
    print("\n==============================")
    print("🔍 DEBUG REPORT")
    print("==============================")

    print("\nSIMILARITY DISTRIBUTION")
    print("Min:", np.min(all_similarities))
    print("Max:", np.max(all_similarities))
    print("Mean:", np.mean(all_similarities))
    print("Median:", np.median(all_similarities))

    print("\nEVIDENCE COUNTS")
    print("Avg kept:", np.mean(kept_counts))
    print("Min kept:", min(kept_counts))
    print("Max kept:", max(kept_counts))

    print("\nFEATURE DISTRIBUTION")
    print("Feature mins:", X.min(axis=0))
    print("Feature maxs:", X.max(axis=0))
    print("Feature means:", X.mean(axis=0))

    print("\nFeature meanings:")
    print("1. max_weighted_contradiction")
    print("2. sum_weighted_contradiction")
    print("3. contradiction_density")
    print("4. mean_similarity")
    print("5. max_similarity")

    # ========================
    # TRAIN
    # ========================
    print("\nTraining classifier...")

    clf = LogisticRegression(max_iter=1000, class_weight={0: 2, 1: 1})
    clf.fit(X, y)

    # ========================
    # LOGIC-GATED PREDICTION
    # ========================
    preds = []

    for i, res in enumerate(all_results):
        trigger = res.get("trigger", "classifier")

        if trigger in [
            "strong_weighted",
            "sum_weighted",
            "cumulative_contradiction"
        ]:
            pred = 0  # CONTRADICT
        elif trigger in [
            "no_contradiction"
        ]:
            pred = 1  # CONSISTENT
        else:
            pred = clf.predict([X[i]])[0]

        preds.append(pred)

    preds = np.array(preds)

    acc = accuracy_score(y, preds)
    cm = confusion_matrix(y, preds)

    print("\n=== TRAINING + EVAL RESULTS ===")
    print("Accuracy:", acc)
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y, preds, target_names=["contradict", "consistent"]))

    # ========================
    # ERROR LOGGING
    # ========================
    false_positives = []
    false_negatives = []

    for i, (_, row) in enumerate(df.iterrows()):
        true = y[i]
        pred = preds[i]
        res = all_results[i]

        record = {
            "id": row["id"],
            "book_name": row["book_name"],
            "backstory": row["content"],
            "true_label": "consistent" if true == 1 else "contradict",
            "predicted_label": "consistent" if pred == 1 else "contradict",
            "reason": res["reason"],
            "trigger": res.get("trigger", "classifier"),
            "evidence": res["evidence"]
        }

        if pred == 0 and true == 1:
            false_positives.append(record)

        if pred == 1 and true == 0:
            false_negatives.append(record)

    pd.DataFrame(false_positives).to_csv("false_positives_detailed.csv", index=False)
    pd.DataFrame(false_negatives).to_csv("false_negatives_detailed.csv", index=False)

    print("\nSaved:")
    print("→ false_positives_detailed.csv")
    print("→ false_negatives_detailed.csv")

    joblib.dump(clf, "trained_verifier.joblib")
    print("\nSaved trained_verifier.joblib")


if __name__ == "__main__":
    main()
