from google import genai
client=genai.Client()

embed_model="gemini-embedding-001"


chunks = [
    "RAG stands for Retrieval-Augmented Generation.",
    "Embeddings turn text into vectors.",
    "Chroma and FAISS are vector stores.",
]

result = client.models.embed_content(model=embed_model, contents=chunks)
vectors = [e.values for e in result.embeddings]

print(len(vectors))     
print(len(vectors[0])) 
print(vectors)