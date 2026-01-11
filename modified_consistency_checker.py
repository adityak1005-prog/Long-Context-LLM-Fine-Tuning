import pandas as pd
import numpy as np
import faiss
import re
from transformers import pipeline
from sentence_transformers import SentenceTransformer


# =====================
# Epistemic labels
# =====================
SUPPORT = "SUPPORT"
CONTRADICTION = "CONTRADICTION"
NEUTRAL = "NEUTRAL"


def normalize_book_name(name):
    name = str(name).lower().strip()
    name = re.sub(r"[^a-z0-9 ]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


class ConsistencyChecker:
    def __init__(
        self,
        novel_chunks_path="novel_chunks.csv",
        embeddings_path="embeddings.npy",
        model_name="all-MiniLM-L6-v2",
    ):
        self.novel_df = pd.read_csv(novel_chunks_path)
        self.embeddings = np.load(embeddings_path).astype("float32")

        self.embedder = SentenceTransformer(model_name)
        self.nli = pipeline(
            "text-classification",
            model="roberta-large-mnli",
            truncation=True,
            max_length=512
        )

        self.book_cache = {}

        # =====================
        # Thresholds (unchanged)
        # =====================
        self.hard_sim_gate = 0.50

        self.strong_weighted = 0.50
        self.medium_weighted = 0.40
        self.sum_weighted_threshold = 0.90

        self._build_all_book_indices()

    def _build_all_book_indices(self):
        self.novel_df["norm_book"] = self.novel_df["book_name"].apply(normalize_book_name)

        for book_name, group in self.novel_df.groupby("norm_book"):
            idxs = group.index.tolist()
            chunk_texts = group["chunk"].tolist()
            chunk_embs = self.embeddings[idxs]

            dim = chunk_embs.shape[1]
            index = faiss.IndexFlatIP(dim)

            faiss.normalize_L2(chunk_embs)
            index.add(chunk_embs)

            self.book_cache[book_name] = {
                "index": index,
                "chunks": chunk_texts,
            }

        print(f"Built FAISS indices for {len(self.book_cache)} books.")

    def retrieve(self, book_name, query, k=5):
        if book_name not in self.book_cache:
            raise ValueError(f"Book '{book_name}' not found.")

        data = self.book_cache[book_name]
        index = data["index"]
        chunks = data["chunks"]

        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb).astype("float32")

        scores, indices = index.search(q_emb, k)

        results = []
        for i, s in zip(indices[0], scores[0]):
            results.append({"chunk": chunks[i], "similarity": float(s)})

        return results

    def nli_check(self, premise, hypothesis):
        text = f"{premise} </s></s> {hypothesis}"
        out = self.nli(text)[0]
        return out["label"], float(out["score"])

    def predict_row(self, row, k=5):
        book_name = normalize_book_name(row["book_name"])
        backstory = str(row["content"])
        caption = str(row.get("caption", ""))

        query = (
            caption + ". " + backstory
            if caption.strip() and caption.lower() != "nan"
            else backstory
        )

        retrieved = self.retrieve(book_name, query, k=k)

        evidence = []
        contradiction_scores = []
        contradiction_count = 0
        medium_hits = 0

        for r in retrieved:
            sim = r["similarity"]
            if sim < self.hard_sim_gate:
                continue

            nli_label, nli_score = self.nli_check(r["chunk"], backstory)
            weighted = sim * nli_score

            if nli_label == "CONTRADICTION":
                epistemic = CONTRADICTION
            elif nli_label == "ENTAILMENT":
                epistemic = SUPPORT
            else:
                epistemic = NEUTRAL

            rec = {
                "chunk": r["chunk"],
                "similarity": sim,
                "label": epistemic,
                "nli_label": nli_label,
                "score": nli_score,
                "weighted_score": weighted
            }

            evidence.append(rec)

            if epistemic == CONTRADICTION:
                contradiction_scores.append(weighted)
                contradiction_count += 1

            if weighted >= self.medium_weighted:
                medium_hits += 1

        # =====================
        # Strong local contradiction
        # =====================
        if any(w >= self.strong_weighted for w in contradiction_scores):
            return {
                "label": 0,
                "reason": "Strong local contradiction detected.",
                "trigger": "strong_weighted",
                "evidence": evidence
            }

        # =====================
        # NEW: cumulative contradiction
        # =====================
        sum_weighted = sum(contradiction_scores)
        if sum_weighted >= self.sum_weighted_threshold:
            return {
                "label": 0,
                "reason": "Cumulative weak contradictions across chunks.",
                "trigger": "cumulative_contradiction",
                "evidence": evidence
            }

        # =====================
        # No contradiction evidence
        # =====================
        if contradiction_count == 0:
            return {
                "label": 1,
                "reason": "No contradiction evidence found.",
                "trigger": "no_contradiction",
                "evidence": evidence
            }

        # =====================
        # Ambiguous → classifier
        # =====================
        return {
            "label": None,
            "reason": "Ambiguous evidence; defer to classifier.",
            "trigger": "classifier",
            "evidence": evidence
        }
