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


def chunk_text(text, chunk_size=96, overlap=20):
    # chunk_size was 256 (tutorial). 96 put the answer's chunk in the top 3 more often (Step 9).
    tokens = tokenizer.tokenize(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        # Whole words only: a token starting with "##" continues the previous word,
        # so move the edge back until it isn't one (avoids fragments like "##nus").
        while end < len(tokens) and tokens[end].startswith("##"):
            end -= 1
        chunks.append(tokenizer.convert_tokens_to_string(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
        while tokens[start].startswith("##"):
            start -= 1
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
def retrieve(question, k=3):
    query_embedding = embedding_model.encode([question])
    distances, indices = index.search(np.array(query_embedding), k)
    return indices[0], distances[0]


query = "Legal Cases Against Apple Computers"
indices, distances = retrieve(query)
retrieved_chunks = [chunks[i] for i in indices]

print("\nQuestion:", query)
for rank, (i, d) in enumerate(zip(indices, distances), start=1):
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
    # No-answer check (Step 7): SQuAD2 models say "no answer" by pointing start and end
    # at the first token. Compare that raw score (logit) with the best real span's.
    best_span_logit, null_logit = float("-inf"), float("inf")
    for w in range(len(offsets)):
        start_logits, end_logits = outputs.start_logits[w], outputs.end_logits[w]
        null_logit = min(null_logit, (start_logits[0] + end_logits[0]).item())
        in_context = torch.tensor([s == 1 for s in inputs.sequence_ids(w)])
        start_probs = torch.softmax(start_logits.masked_fill(~in_context, float("-inf")), dim=-1)
        end_probs = torch.softmax(end_logits.masked_fill(~in_context, float("-inf")), dim=-1)
        for s in torch.topk(start_probs, 20).indices.tolist():
            for e in torch.topk(end_probs, 20).indices.tolist():
                if not in_context[s] or not in_context[e] or e < s or e - s + 1 > max_answer_tokens:
                    continue
                best_span_logit = max(best_span_logit, (start_logits[s] + end_logits[e]).item())
                score = (start_probs[s] * end_probs[e]).item()
                if score > best_score:
                    best_score = score
                    best_answer = context[offsets[w][s][0]:offsets[w][e][1]]
    # margin > 0: the model prefers a real answer; margin < 0: it prefers "no answer"
    margin = best_span_logit - null_logit
    return best_answer, best_score, margin


context = " ".join(retrieved_chunks)
answer, score, margin = answer_question(query, context)
print("\nAnswer:", answer)
print(f"Score: {score:.3f}")

# Step 6: Test with a set of questions
# Answerable: the article contains the answer (expected answer in the comment).
# Unanswerable: the article does not contain the answer, or the question is off-topic.
answerable = [
    "Who founded Apple?",  # Steve Jobs, Steve Wozniak, and Ronald Wayne
    "Where is Apple headquartered?",  # Cupertino, California
    "When was the original Macintosh launched?",  # January 24, 1984
    "Who designed Apple's first logo?",  # Ron Wayne
    "Who filed a lawsuit against Apple in August 2020?",  # Epic Games
    "When did Tim Cook step down as CEO?",  # September 1, 2026
    "Who succeeded Tim Cook as CEO?",  # John Ternus
]
unanswerable = [
    "What is Apple's dress code?",  # not in the article, but sounds like a company question
    "How many vacation days do Apple employees get?",  # not in the article
    "Who won the 2022 FIFA World Cup?",  # off-topic
    "What is the boiling point of water?",  # off-topic
]

print("\n=== Test set ===")
for label, questions in [("ANSWERABLE", answerable), ("UNANSWERABLE", unanswerable)]:
    print(f"\n--- {label} ---")
    for question in questions:
        idx, dist = retrieve(question)
        answer, score, margin = answer_question(question, " ".join(chunks[i] for i in idx))
        print(f"\nQ: {question}")
        print(f"   chunks {[int(i) for i in idx]}, distances {', '.join(f'{d:.3f}' for d in dist)}")
        print(f"   answer: {answer}  (score {score:.3f})")

# Step 7: Three ways to avoid wrong answers, compared on the same test set
# A. No-answer check: trust the answer only if margin > 0 (model prefers a real span).
# B. Guard: answer only if best distance < MAX_DISTANCE and score > MIN_SCORE.
#    Both numbers were picked from the Step 6 results, so they need testing on new questions.
# C. Per-chunk: ask each retrieved chunk on its own and keep the highest-scoring answer,
#    instead of one joined context (fixes answers that lose to a near-miss in the same window).
MAX_DISTANCE = 1.0
MIN_SCORE = 0.3


def answer_per_chunk(question, idx):
    results = []
    for i in idx:
        answer, score, margin = answer_question(question, chunks[i])
        results.append((answer, score, margin, int(i)))
    return max(results, key=lambda r: r[1]), results


def show(answer, ok):
    return answer if ok else "I don't know"


# D (added in Step 8, rule fixed before testing on fresh questions):
#    use C; if C says "I don't know" but the joined margin is > 0, use the joined answer.
def compare(title, groups):
    print(f"\n=== {title} ===")
    for label, questions in groups:
        print(f"\n--- {label} ---")
        for question in questions:
            idx, dist = retrieve(question)
            answer, score, margin = answer_question(question, " ".join(chunks[i] for i in idx))
            (c_answer, c_score, c_margin, c_chunk), per_chunk = answer_per_chunk(question, idx)
            guard_ok = dist[0] < MAX_DISTANCE and score > MIN_SCORE
            if c_margin > 0:
                d_answer = c_answer
            else:
                d_answer = show(answer, margin > 0)

            print(f"\nQ: {question}")
            print(f"   joined:    {answer!r}  score {score:.3f}  margin {margin:+.2f}  best distance {dist[0]:.3f}")
            print("   per chunk: " + " | ".join(f"{c}: {a!r} {s:.3f} {m:+.2f}" for a, s, m, c in per_chunk))
            print(f"   A no-answer check -> {show(answer, margin > 0)}")
            print(f"   B guard           -> {show(answer, guard_ok)}")
            print(f"   C per-chunk       -> {show(c_answer, c_margin > 0)}  (chunk {c_chunk}, with no-answer check)")
            print(f"   D C + fallback    -> {d_answer}")


compare("Step 7: no-answer check, guard, per-chunk",
        [("ANSWERABLE", answerable), ("UNANSWERABLE", unanswerable)])

# Step 8: Fresh questions, written after Step 7 and never used to choose any rule or number.
# Expected answers come from the saved article.
fresh_answerable = [
    "When did Apple introduce the Apple Watch?",  # September 9, 2014
    "When did Apple become a public company?",  # December 12, 1980
    "Who replaced John Sculley as CEO?",  # Michael Spindler (1993)
    "How much did Apple pay for Beats Electronics?",  # US$3 billion
    "What mixed-reality headset did Apple announce in June 2023?",  # Vision Pro
    "Where are Apple's European headquarters?",  # Cork, Ireland (Hollyhill campus)
    "How much did Microsoft invest in Apple in 1997?",  # $150 million
    "Which company did Apple acquire in 1997?",  # NeXT
    "When did the first Apple Stores open?",  # May 2001
    "When was the Apple II introduced?",  # April 16, 1977
]
fresh_unanswerable = [
    "What is Apple's parental leave policy?",  # near-topic, not in the article
    "What is the price of the iPhone 17?",  # near-topic, not in the article
    "What is Apple's stock ticker symbol?",  # near-topic, not in the article (no "AAPL")
    "When did Apple acquire Microsoft?",  # false premise: never happened, but Microsoft is mentioned
    "Who is the CEO of Tesla?",  # off-topic
    "How tall is Mount Everest?",  # off-topic
]

compare("Step 8: fresh questions",
        [("ANSWERABLE", fresh_answerable), ("UNANSWERABLE", fresh_unanswerable)])