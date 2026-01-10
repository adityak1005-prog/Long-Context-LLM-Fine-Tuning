import pandas as pd
import numpy as np
novel_df = pd.read_csv("novel_chunks.csv")
novel_chunks = novel_df["chunk"].tolist()
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
novel_embeddings = embedder.encode(
    novel_chunks,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)
np.save("embeddings.npy", novel_embeddings)
novel_df.to_csv("novel_chunks_with_meta.csv", index=False)
print("Novel chunks:", len(novel_chunks))
print("Embedding shape:", novel_embeddings.shape)
