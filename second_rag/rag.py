# Step 1: Load the knowledge base from Wikipedia
# The article is fetched once and saved to data/apple_inc.txt. Later runs read the
# saved file, so they don't depend on Wikipedia and always use the same text.
# Delete the file to fetch a fresh copy.
import os
import wikipedia

topic = "Apple Inc."
article_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "apple_inc.txt")

if os.path.exists(article_file):
    with open(article_file, encoding="utf-8") as f:
        document = f.read()
    print("Loaded saved article:", article_file)
else:
    try:
        page = wikipedia.page(topic, auto_suggest=False)
        document = page.content
    except wikipedia.DisambiguationError as e:
        print("Too many matches, be more specific. Options:", e.options[:10])
        raise SystemExit
    except wikipedia.PageError:
        print("No Wikipedia page found for:", topic)
        raise SystemExit
    except ValueError:
        # Wikipedia sometimes sends back an error page instead of data (JSONDecodeError)
        print("Wikipedia didn't send the article. Wait a minute and run again.")
        raise SystemExit

    os.makedirs(os.path.dirname(article_file), exist_ok=True)
    with open(article_file, "w", encoding="utf-8") as f:
        f.write(document)
    print("Fetched", page.title, "from Wikipedia and saved it to:", article_file)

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

# Step 5: Answer the question with an extractive QA model
# transformers 5.x removed pipeline("question-answering"), so this does its job by hand.
import torch
from transformers import AutoModelForQuestionAnswering

qa_model_name = "deepset/roberta-base-squad2"
qa_tokenizer = AutoTokenizer.from_pretrained(qa_model_name)
qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_model_name)


def answer_question(question, context, max_answer_tokens=30):
    # Split question + context into windows of at most 384 tokens (128 overlap)
    inputs = qa_tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    offsets = inputs.pop("offset_mapping")
    inputs.pop("overflow_to_sample_mapping")
    with torch.no_grad():
        outputs = qa_model(**inputs)

    # For each window, find the most likely start/end pair inside the context
    best_answer, best_score = "", 0.0
    for w in range(len(offsets)):
        in_context = torch.tensor([s == 1 for s in inputs.sequence_ids(w)])
        start_probs = torch.softmax(outputs.start_logits[w].masked_fill(~in_context, float("-inf")), dim=-1)
        end_probs = torch.softmax(outputs.end_logits[w].masked_fill(~in_context, float("-inf")), dim=-1)
        for s in torch.topk(start_probs, 20).indices.tolist():
            for e in torch.topk(end_probs, 20).indices.tolist():
                if not in_context[s] or not in_context[e] or e < s or e - s + 1 > max_answer_tokens:
                    continue
                score = (start_probs[s] * end_probs[e]).item()
                if score > best_score:
                    best_score = score
                    best_answer = context[offsets[w][s][0]:offsets[w][e][1]]
    return best_answer, best_score


context = " ".join(retrieved_chunks)
answer, score = answer_question(query, context)
print("\nAnswer:", answer)
print(f"Score: {score:.3f}")