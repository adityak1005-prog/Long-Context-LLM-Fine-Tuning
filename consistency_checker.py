import pandas as pd
import numpy as np
import faiss
from transformers import pipeline
from sentence_transformers import SentenceTransformer


def normalize_book_name(s):
    return str(s).strip().lower()


class ConsistencyChecker:
    def __init__(self):
        self.nli = pipeline(
            "text-classification",
            model="roberta-large-mnli",
            truncation=True,
            max_length=512
        )

        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        self.novel_df = pd.read_csv("novel_chunks.csv")
        self.novel_df["norm_book"] = self.novel_df["book_name"].apply(normalize_book_name)

        self.book_cache = {}
        self._build_all_book_indices()

        # ===== Tuned thresholds =====
        self.hard_sim_gate = 0.50

        self.strong_weighted = 0.50
        self.medium_weighted = 0.40

        self.sum_weighted_threshold = 0.90

    def _build_all_book_indices(self):
        for book in self.novel_df["norm_book"].unique():
            sub = self.novel_df[self.novel_df["norm_book"] == book]
            chunks = sub["chunk"].tolist()

            embs = self.embedder.encode(chunks)
            embs = np.array(embs).astype("float32")

            index = faiss.IndexFlatL2(embs.shape[1])
            index.add(embs)

            self.book_cache[book] = {
                "index": index,
                "chunks": chunks
            }

    def retrieve(self, book_name, query, k=5):
        key = normalize_book_name(book_name)
        if key not in self.book_cache:
            raise ValueError(f"Book '{book_name}' not found.")

        index = self.book_cache[key]["index"]
        chunks = self.book_cache[key]["chunks"]

        q_emb = self.embedder.encode([query]).astype("float32")
        D, I = index.search(q_emb, k)

        sims = 1 / (1 + D[0])

        results = []
        for i, s in zip(I[0], sims):
            results.append({
                "chunk": chunks[i],
                "similarity": float(s)
            })

        return results

    def nli_check(self, premise, hypothesis):
        text = f"{premise} </s></s> {hypothesis}"
        out = self.nli(text)[0]
        return out["label"], float(out["score"])

    def predict_row(self, row, k=5):
        book_name = row["book_name"]
        backstory = str(row["content"])
        caption = str(row.get("caption", ""))

        query = caption + ". " + backstory if caption.strip() and caption.lower() != "nan" else backstory

        retrieved = self.retrieve(book_name, query, k=k)

        evidence = []
        contradiction_scores = []
        contradiction_count = 0

        for r in retrieved:
            sim = r["similarity"]

            if sim < self.hard_sim_gate:
                continue

            label, score = self.nli_check(r["chunk"], backstory)
            weighted = sim * score

            rec = {
                "chunk": r["chunk"],
                "similarity": sim,
                "label": label,
                "score": score,
                "weighted_score": weighted
            }

            evidence.append(rec)

            if label == "CONTRADICTION":
                contradiction_scores.append(weighted)
                contradiction_count += 1

                # Strong single contradiction
                if weighted >= self.strong_weighted:
                    return {
                        "label": 0,
                        "reason": "Strong weighted contradiction.",
                        "trigger": "strong_weighted",
                        "evidence": evidence
                    }

        # No evidence survived → consistent
        if len(evidence) == 0:
            return {
                "label": 1,
                "reason": "No relevant evidence.",
                "trigger": "no_evidence",
                "evidence": evidence
            }

        # If no contradictions at all → consistent
        if contradiction_count == 0:
            return {
                "label": 1,
                "reason": "No contradiction found (neutral/entailed).",
                "trigger": "neutral_override",
                "evidence": evidence
            }

        # 2+ medium contradictions → contradict
        medium_hits = [w for w in contradiction_scores if w >= self.medium_weighted]
        if len(medium_hits) >= 2:
            return {
                "label": 0,
                "reason": "Multiple medium-strength contradictions.",
                "trigger": "multi_medium",
                "evidence": evidence
            }

        # Cumulative contradiction
        sum_weighted = sum(contradiction_scores)
        if sum_weighted >= self.sum_weighted_threshold:
            return {
                "label": 0,
                "reason": "Cumulative weighted contradiction.",
                "trigger": "sum_weighted",
                "evidence": evidence
            }

        # Otherwise → consistent
        return {
            "label": 1,
            "reason": "Weak or insufficient contradiction evidence.",
            "trigger": "weak_override",
            "evidence": evidence
        }
