import pandas as pd
import numpy as np
import faiss
import re
from transformers import pipeline
from sentence_transformers import SentenceTransformer


# -----------------------------
# NEW: epistemic labels
# -----------------------------
SUPPORTS = "supports"
CONTRADICTS = "contradicts"
NEUTRAL = "neutral"


def normalize_book_name(name):
    name = str(name).lower().strip()
    name = re.sub(r"[^a-z0-9 ]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


class ConsistencyChecker:
    def __init__(
        self,
        chunk_df,
        embedding_model_name="all-MiniLM-L6-v2",
        strong_contradiction_threshold=0.85,
        strong_support_threshold=0.35,
        claim_contradiction_threshold=1.2,
        lr_model=None,
        lr_escalation_threshold=0.7
    ):
        self.chunk_df = chunk_df
        self.embedder = SentenceTransformer(embedding_model_name)

        self.STRONG_CONTRADICTION_THRESHOLD = strong_contradiction_threshold
        self.STRONG_SUPPORT_THRESHOLD = strong_support_threshold
        self.CLAIM_CONTRADICTION_THRESHOLD = claim_contradiction_threshold

        self.lr_model = lr_model
        self.LR_ESCALATION_THRESHOLD = lr_escalation_threshold

        self.index, self.embeddings = self._build_faiss_index()

    def _build_faiss_index(self):
        embeddings = np.vstack(self.chunk_df["embedding"].values).astype("float32")
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index, embeddings

    # -----------------------------
    # NEW: epistemic chunk classifier
    # -----------------------------
    def _classify_chunk(self, similarity, lr_features=None):
        # Strong signals: core logic dominates
        if similarity >= self.STRONG_CONTRADICTION_THRESHOLD:
            return CONTRADICTS, similarity

        if similarity <= self.STRONG_SUPPORT_THRESHOLD:
            return SUPPORTS, 1.0 - similarity

        # Mid-zone: explicitly NEUTRAL unless escalated
        if self.lr_model is None or lr_features is None:
            return NEUTRAL, 0.0

        lr_prob = self.lr_model.predict_proba([lr_features])[0][1]

        if lr_prob >= self.LR_ESCALATION_THRESHOLD:
            return CONTRADICTS, lr_prob

        return NEUTRAL, lr_prob

    def check_consistency(self, book_name, backstory, top_k=5):
        book_name = normalize_book_name(book_name)
        subset = self.chunk_df[self.chunk_df["book"] == book_name]

        if subset.empty:
            return {
                "label": None,
                "reason": "Book not found",
                "trigger": "missing_book",
                "evidence": []
            }

        backstory_embedding = self.embedder.encode([backstory]).astype("float32")
        scores, indices = self.index.search(backstory_embedding, top_k)

        evidence = []
        claim_chunk_results = []

        for score, idx in zip(scores[0], indices[0]):
            chunk = subset.iloc[idx]
            similarity = float(score)

            # Existing feature vector preserved
            lr_features = np.array([similarity])

            label, confidence = self._classify_chunk(similarity, lr_features)

            evidence.append({
                "chunk": chunk["text"],
                "similarity": similarity,
                "epistemic_label": label,
                "confidence": confidence
            })

            claim_chunk_results.append((label, confidence))

        # -----------------------------
        # NEW: cumulative contradiction logic
        # -----------------------------
        contradiction_score = sum(
            conf for lbl, conf in claim_chunk_results
            if lbl == CONTRADICTS
        )

        if contradiction_score >= self.CLAIM_CONTRADICTION_THRESHOLD:
            return {
                "label": 0,
                "reason": "Cumulative contradiction across multiple chunks.",
                "trigger": "cumulative",
                "contradiction_score": contradiction_score,
                "evidence": evidence
            }

        # Explicit neutral outcome (not forced)
        return {
            "label": 1,
            "reason": "No cumulative contradiction detected.",
            "trigger": "consistent",
            "contradiction_score": contradiction_score,
            "evidence": evidence
        }
