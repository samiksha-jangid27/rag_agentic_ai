"""Deterministic PDF and retrieval guards, independent of the UI/provider."""
def extract_pdf_text(reader):
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise ValueError("This PDF has no extractable text. Use a text PDF or run OCR first.")
    return text

def select_chunks(index, embedding, chunks, k=3):
    if not chunks or k < 1:
        return []
    _, neighbors = index.search(embedding, min(k, len(chunks)))
    return [chunks[int(i)] for i in neighbors[0] if 0 <= i < len(chunks)]
