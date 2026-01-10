import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class LocalSemanticRetriever:
    """
    Builds a local FAISS index for a single novel.

    chunks: list of novel text chunks
    """

    def __init__(self, chunks, model):
        self.chunks = chunks
        self.model = model  # Pass shared model, do NOT reload

        self.embeddings = self.model.encode(
            chunks,
            normalize_embeddings=True
        )
        self.embeddings = np.array(self.embeddings).astype("float32")

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product = cosine if normalized
        self.index.add(self.embeddings)

    def retrieve(self, query, k=5):
        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(q_emb, k)

        results = []
        for i, s in zip(indices[0], scores[0]):
            results.append({
                "chunk": self.chunks[i],
                "score": float(s)
            })

        return results
