import pathway as pw
import os

NOVEL_GLOB = "dataset/Books/*.txt"

CHUNK_SIZE = 400
OVERLAP = 200

def chunk_with_overlap(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []

    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)

    return chunks

def extract_book_name(path):
    # Pathway gives a JSON-like object, convert to string first
    path = str(path)
    return os.path.splitext(os.path.basename(path))[0]

novel_table = pw.io.fs.read(
    NOVEL_GLOB,
    format="plaintext_by_file",
    with_metadata=True
)

chunked_novels = novel_table.select(
    book_name=pw.apply(extract_book_name, pw.this._metadata["path"]),
    chunks=pw.apply(chunk_with_overlap, pw.this.data, CHUNK_SIZE, OVERLAP)
).flatten(pw.this.chunks)

pw.io.csv.write(
    chunked_novels.select(
        book_name=pw.this.book_name,
        chunk=pw.this.chunks
    ),
    "novel_chunks.csv"
)

pw.run(monitoring_level=pw.MonitoringLevel.NONE)
