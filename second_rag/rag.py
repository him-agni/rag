# Step 1: Load the knowledge base from Wikipedia
import wikipedia

topic = "Apple Inc."
try:
    page = wikipedia.page(topic, auto_suggest=False)
    document = page.content
except wikipedia.DisambiguationError as e:
    print("Too many matches, be more specific. Options:", e.options[:10])
    raise SystemExit
except wikipedia.PageError:
    print("No Wikipedia page found for:", topic)
    raise SystemExit

print("Title:", page.title)
print("Characters loaded:", len(document))
print(document[:500])

# Step 2: Split the document into token-based chunks
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-mpnet-base-v2")


def chunk_text(text, chunk_size=256, overlap=20):
    tokens = tokenizer.tokenize(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(tokenizer.convert_tokens_to_string(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


chunks = chunk_text(document)

print("\nTotal tokens:", len(tokenizer.tokenize(document)))
print("Number of chunks:", len(chunks))
print("--- Chunk 0 ---")
print(chunks[0])
print("--- Chunk 1 ---")
print(chunks[1])

# Step 3: Embed the chunks and build a FAISS index
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
embeddings = embedding_model.encode(chunks)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

print("\nEmbeddings shape:", embeddings.shape)
print("Vectors in index:", index.ntotal)

# Step 4: Retrieve the top 3 chunks for a question
query = "Legal Cases Against Apple Computers"
query_embedding = embedding_model.encode([query])

k = 3
distances, indices = index.search(np.array(query_embedding), k)
retrieved_chunks = [chunks[i] for i in indices[0]]

print("\nQuestion:", query)
for rank, (i, d) in enumerate(zip(indices[0], distances[0]), start=1):
    print(f"\n--- Rank {rank}: chunk {i}, distance {d:.3f} ---")
    print(chunks[i])

