import argparse
import json
import re

import pdfplumber


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{'page': 1, 'text': '...'}, ...] for every page with text."""
    pages = []
    with pdfplumber.open("test_document.pdf") as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = clean_text(text)
            if text:
                pages.append({"page": i, "text": text})
    return pages


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)      # join words hyphenated at line end
    text = re.sub(r"[ \t]+", " ", text)         # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)      # collapse blank lines
    return text.strip()


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """
    Split text into chunks of ~chunk_size characters, preferring paragraph,
    then sentence boundaries. Consecutive chunks share `overlap` characters.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)

        if end < n:
            window = text[start:end]
            # look for the best break point in the last 30% of the window
            min_break = int(len(window) * 0.7)
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                idx = window.rfind(sep, min_break)
                if idx != -1:
                    end = start + idx + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def pdf_to_chunks(pdf_path: str, chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """Full pipeline: PDF -> list of chunk dicts with metadata."""
    results = []
    chunk_id = 0
    for page in extract_pages(pdf_path):
        for piece in split_text(page["text"], chunk_size, overlap):
            results.append(
                {
                    "id": chunk_id,
                    "page": page["page"],
                    "text": piece,
                    "source": pdf_path,
                }
            )
            chunk_id += 1
    return results


def main():
    parser = argparse.ArgumentParser(description="Extract and chunk a PDF for embeddings")
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Max characters per chunk")
    parser.add_argument("--overlap", type=int, default=150, help="Characters shared between chunks")
    parser.add_argument("--out", default="chunks.json", help="Output JSON file")
    args = parser.parse_args()

    chunks = pdf_to_chunks(args.pdf, args.chunk_size, args.overlap)

    if not chunks:
        print("No text found. The PDF may be scanned - use OCR (pytesseract + pdf2image) first.")
        return

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"Created {len(chunks)} chunks -> {args.out}")


if __name__ == "__main__":
    main()

    # ---- Next step: create embeddings (example) ----
    # from sentence_transformers import SentenceTransformer
    # model = SentenceTransformer("all-MiniLM-L6-v2")
    # chunks = pdf_to_chunks("input.pdf")
    # vectors = model.encode([c["text"] for c in chunks])