import json
import time
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader


from contextlib import contextmanager

@contextmanager
def timer(label: str, log: dict):
    t = time.perf_counter()
    yield
    log[label] = round((time.perf_counter() - t) * 1000)  # milliseconds

load_dotenv()

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "static"      
EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 200  
RETRIEVE_K = 5                          
MIN_SIMILARITY = 0.3                    
MIN_RELEVANCE = 5                       

client = genai.Client()  # reads GEMINI_API_KEY

# Chroma stores vectors on disk; "cosine" makes it rank by cosine distance.
# similarity = 1 - distance
db = chromadb.PersistentClient(path=str(BASE_DIR / "chroma_db"))
collection = db.get_or_create_collection("pdf_chunks", metadata={"hnsw:space": "cosine"})

app = FastAPI(title="PDF Q&A")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ---------- helpers ----------
def chunk_text(text: str) -> list[str]:
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        if start + CHUNK_SIZE >= len(text):
            break
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def embed(texts: list[str], task_type: str) -> list[list[float]]:
    """task_type: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions."""
    vectors = []
    for i in range(0, len(texts), 50):  # small batches to respect free-tier limits
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 50],
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in result.embeddings)
        if i + 50 < len(texts):
            time.sleep(1)
    return vectors


# def search(question: str, top_k: int, source: str | None = None) -> list[dict]:
#     """Semantic search: embed the question, find nearest chunks, rank by cosine similarity."""
#     total = collection.count()
#     if total == 0:
#         return []
#     query_vec = embed([question], "RETRIEVAL_QUERY")[0]
#     res = collection.query(
#         query_embeddings=[query_vec],
#         n_results=min(top_k, total),
#         where={"source": source} if source else None,
#         include=["documents", "metadatas", "distances"],
#     )
#     hits = [
#         {
#             "text": text,
#             "source": meta["source"],
#             "page": meta["page"],
#             "similarity": round(1 - dist, 4),
#         }
#         for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
#     ]
#     hits.sort(key=lambda h: h["similarity"], reverse=True)
#     for rank, hit in enumerate(hits, start=1):
#         hit["rank"] = rank
#     return hits

def search(question: str, top_k: int, source: str | None = None, log: dict | None = None) -> list[dict]:
    log = log if log is not None else {}
    total = collection.count()
    if total == 0:
        return []

    with timer("1 embed question", log):
        query_vec = embed([question], "RETRIEVAL_QUERY")[0]

    with timer("2 cosine search (Chroma)", log):
        res = collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, total),
            where={"source": source} if source else None,
            include=["documents", "metadatas", "distances"],
        )

    hits = [
        {
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "similarity": round(1 - dist, 4),
        }
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
    hits.sort(key=lambda h: h["similarity"], reverse=True)
    for rank, hit in enumerate(hits, start=1):
        hit["rank"] = rank
    return hits


def rerank(question: str, hits: list[dict]) -> list[dict]:
    """Ask the LLM to score each chunk 0-10 for how well it answers the question."""
    passages = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits))
    prompt = (
        "You are a relevance judge. Rate each passage from 0 to 10 for how well it "
        "answers the question (0 = unrelated, 10 = fully answers it).\n"
        'Return only JSON like [{"id": 0, "score": 7}, ...] with one entry per passage.\n\n'
        f"Question: {question}\n\nPassages:\n{passages}"
    )
    try:
        resp = client.models.generate_content(
            model=GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(resp.text)
        if isinstance(data, dict):  # some replies wrap the list in an object
            data = next(v for v in data.values() if isinstance(v, list))
        scores = {int(item["id"]): float(item["score"]) for item in data}
    except Exception:
        return hits  # reranking failed: keep cosine order

    for i, h in enumerate(hits):
        h["cosine_rank"] = h["rank"]
        h["rerank_score"] = scores.get(i, 0.0)
    hits.sort(key=lambda h: (h["rerank_score"], h["similarity"]), reverse=True)
    for rank, h in enumerate(hits, start=1):
        h["rank"] = rank
    return hits


# ---------- routes ----------
@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/documents")
def documents():
    metas = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF file.")
    try:
        reader = PdfReader(file.file)
        pages = [(n, p.extract_text() or "") for n, p in enumerate(reader.pages, start=1)]
    except Exception:
        raise HTTPException(400, "Could not read this PDF.")

    ids, docs, metas = [], [], []
    for page_no, text in pages:
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{file.filename}-p{page_no}-c{i}")
            docs.append(chunk)
            metas.append({"source": file.filename, "page": page_no})
    if not docs:
        raise HTTPException(400, "No text found. Scanned PDFs need OCR first.")

    try:
        vectors = embed(docs, "RETRIEVAL_DOCUMENT")
    except Exception as e:
        raise HTTPException(502, f"Embedding failed: {e}")

    collection.delete(where={"source": file.filename})  # re-upload replaces the old version
    collection.add(ids=ids, documents=docs, embeddings=vectors, metadatas=metas)
    return {"filename": file.filename, "pages": len(pages), "chunks": len(docs)}


class AskRequest(BaseModel):
    question: str
    top_k: int = RETRIEVE_K   # used by /search; /ask always uses RETRIEVE_K
    source: str | None = None


@app.post("/search")
def search_route(req: AskRequest):
    """Ranked chunks only, no LLM."""
    return search(req.question, req.top_k, req.source)


# @app.post("/ask")
# def ask(req: AskRequest):
#     not_found = "I couldn't find anything relevant in your documents."

#     # 1. semantic search + cosine similarity -> top 5 chunks
#     try:
#         hits = search(req.question, RETRIEVE_K, req.source)
#     except Exception as e:
#         raise HTTPException(502, f"Search failed: {e}")
#     if not hits:
#         return {"answer": not_found, "sources": []}

#     # 2. reranker + relevance evaluation
#     hits = rerank(req.question, hits)
#     best = hits[0]
#     if "rerank_score" in best:
#         relevant = best["rerank_score"] >= MIN_RELEVANCE
#     else:
#         relevant = best["similarity"] >= MIN_SIMILARITY   # reranker failed
#     if not relevant:
#         return {"answer": not_found, "sources": hits}

#     # 3. one answer from the best chunk
#     prompt = (
#         "Answer the question using only the passage below. "
#         "If the answer is not in the passage, say so.\n\n"
#         f"Passage (page {best['page']} of {best['source']}):\n{best['text']}\n\n"
#         f"Question: {req.question}"
#     )
#     try:
#         answer = client.models.generate_content(model=GEN_MODEL, contents=prompt).text
#     except Exception as e:
#         raise HTTPException(502, f"Answer generation failed: {e}")
#     return {"answer": answer, "sources": hits}

@app.post("/ask")
def ask(req: AskRequest):
    not_found = "I couldn't find anything relevant in your documents."
    log = {}
    start = time.perf_counter()

    def finish(answer, sources):
        log["TOTAL (server)"] = round((time.perf_counter() - start) * 1000)
        print("\n--- timing (ms) ---")
        for k, v in log.items():
            print(f"{k:28}{v:7}")
        return {"answer": answer, "sources": sources}

    try:
        hits = search(req.question, RETRIEVE_K, req.source, log)
    except Exception as e:
        raise HTTPException(502, f"Search failed: {e}")
    if not hits:
        return finish(not_found, [])

    with timer("3 rerank", log):
        hits = rerank(req.question, hits)

    best = hits[0]
    if "rerank_score" in best:
        relevant = best["rerank_score"] >= MIN_RELEVANCE
    else:
        relevant = best["similarity"] >= MIN_SIMILARITY
    if not relevant:
        return finish(not_found, hits)

    prompt = (
        "Answer the question using only the passage below. "
        "If the answer is not in the passage, say so.\n\n"
        f"Passage (page {best['page']} of {best['source']}):\n{best['text']}\n\n"
        f"Question: {req.question}"
    )
    try:
        with timer("4 generate answer", log):
            answer = client.models.generate_content(model=GEN_MODEL, contents=prompt).text
    except Exception as e:
        raise HTTPException(502, f"Answer generation failed: {e}")
    return finish(answer, hits)