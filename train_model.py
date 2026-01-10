import pandas as pd
import numpy as np
from consistency_checker import ConsistencyChecker
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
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
            max_weighted_contradiction = max(max_weighted_contradiction, r["weighted_score"])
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


def train():
    df = pd.read_csv("dataset/train.csv")
    df["y"] = df["label"].str.lower().map({"consistent": 1, "contradict": 0})

    checker = ConsistencyChecker()

    X, y = [], []

    start_time = time.time()
    total = len(df)

    for i, (_, row) in enumerate(df.iterrows(), 1):
        res = checker.predict_row(row, k=5)
        feats = extract_features(res)

        X.append(feats)
        y.append(row["y"])

        # ETA calculation
        elapsed = time.time() - start_time
        avg_time_per_item = elapsed / i
        remaining = total - i
        eta = avg_time_per_item * remaining

        if i % 5 == 0 or i == total:
            print(
                f"[{i}/{total}] done | "
                f"Elapsed: {time.strftime('%H:%M:%S', time.gmtime(elapsed))} | "
                f"ETA: {time.strftime('%H:%M:%S', time.gmtime(eta))}"
            )

    X = np.array(X)
    y = np.array(y)

    print("Training classifier...")

    clf = LogisticRegression(max_iter=1000, class_weight={0: 2, 1: 1})
    clf.fit(X, y)

    preds = clf.predict(X)
    print("Training accuracy:", accuracy_score(y, preds))

    joblib.dump(clf, "trained_verifier.joblib")
    print("Saved trained_verifier.joblib")


if __name__ == "__main__":
    train()
