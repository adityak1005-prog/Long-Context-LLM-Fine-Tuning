import pandas as pd
import numpy as np
import faiss
import re
from transformers import pipeline
from sentence_transformers import SentenceTransformer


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

        # FINAL thresholds
        self.hard_sim_gate = 0.50
        self.strong_nli = 0.85
        self.strong_sim = 0.85
        self.medium_nli = 0.80
        self.medium_sim = 0.80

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

        query = caption + ". " + backstory if caption.strip() and caption.lower() != "nan" else backstory

        retrieved = self.retrieve(book_name, query, k=k)

        evidence = []
        medium_hits = 0

        for r in retrieved:
            sim = r["similarity"]
            if sim < self.hard_sim_gate:
                continue  # HARD IGNORE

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
                # Strong rule
                if score >= self.strong_nli and sim >= self.strong_sim:
                    return {
                        "label": 0,
                        "reason": "Strong relevant contradiction.",
                        "trigger": "strong",
                        "evidence": evidence
                    }

                # Medium rule
                if score >= self.medium_nli and sim >= self.medium_sim:
                    medium_hits += 1

        if medium_hits >= 2:
            return {
                "label": 0,
                "reason": "Multiple medium contradictions.",
                "trigger": "multi",
                "evidence": evidence
            }

        return {
            "label": None,
            "reason": "No strong contradiction.",
            "trigger": "classifier",
            "evidence": evidence
        }
