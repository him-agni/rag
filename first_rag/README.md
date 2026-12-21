# first_rag: my first RAG system

A very small RAG (Retrieval-Augmented Generation) system built step by step to learn how it works.
It answers questions about a tiny company policy file, using only free models that run on my laptop. No API keys.

Tutorial followed: https://amanxai.com/2025/10/21/build-your-first-rag-system-from-scratch/

## What RAG is, in one line

A language model only knows what it was trained on. RAG finds the parts of *your* document that match the question and hands them to the model, so it answers from your document instead of its memory.

## The knowledge base

`my_knowledge.txt`: a made-up "Company Policy Manual", 421 characters, 3 sections:
- Work From Home (office on Tuesday, Wednesday, Thursday)
- Paid Time Off (20 days a year, accrues monthly)
- Tech Stack (Python, React, React Native)

## The pipeline

```
my_knowledge.txt
   -> split into chunks          (RecursiveCharacterTextSplitter, 190 chars, 20 overlap)
   -> turn chunks into vectors   (all-MiniLM-L6-v2, 384 numbers per chunk)
   -> store vectors              (FAISS IndexFlatL2)

question
   -> turn into a vector         (same MiniLM model)
   -> find the 2 closest chunks  (FAISS search, with distances)
   -> drop chunks that are too far away (distance > 1.4)
        -> none left? answer "I don't know" without calling the model
   -> build a prompt             (instruction + chunks + question)
   -> write the answer           (google/flan-t5-small)
```

## Tools used at each stage

| Stage | Tool | Settings | Uses AI? |
|---|---|---|---|
| Load | Python `open()` | plain text file | no |
| Chunking | `RecursiveCharacterTextSplitter` (langchain-text-splitters) | chunk_size 190 characters, overlap 20 | no, just rules |
| Embedding | `all-MiniLM-L6-v2` (sentence-transformers) | 384 numbers per chunk | yes |
| Vector store / search | FAISS `IndexFlatL2` | exact search, L2 distance | no, just maths |
| Retrieval | `retrieve(question, k=2)` | top 2 chunks + their distances | no |
| Guard | distance threshold | `MAX_DISTANCE = 1.4` | no |
| Augment | `augment()` | prompt says "use only the context, else reply I don't know" | no |
| Generation | `google/flan-t5-small` (transformers) | max 512 input tokens, 50 new tokens | yes |

Two AI models in total: MiniLM *finds* the right text, flan-t5-small *writes* the answer.

## How to run

```powershell
cd first_rag
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install sentence-transformers faiss-cpu langchain-text-splitters transformers torch numpy
python rag.py
```

Run it from inside `first_rag` (the file is opened by a relative path). The models download from Hugging Face on the first run.
Versions used: Python 3.10.2, transformers 5.20.2, sentence-transformers 6.1.0, faiss-cpu 1.15.1, langchain-text-splitters 1.1.3, torch 2.14.1.
`rag.py` prints every step and ends with one question: `ask("Is there free lunch?")`. Change that line to ask something else.

## What I changed or added along the way

1. **Picked the chunk size by testing.** Tried 80, 150, 190 and 250 characters (see table below) and chose 190, which gives exactly one chunk per policy section.
2. **Loaded flan-t5-small directly** (`AutoTokenizer` + `AutoModelForSeq2SeqLM` + `.generate()`) instead of a `pipeline(...)` call, because transformers 5.x has dropped some pipeline names. (The pipeline itself was not tried.)
3. **Printed distances** with every search, so I could see how close each chunk really was.
4. **Added an "I don't know" line to the prompt.** It didn't work (see learnings).
5. **Added a distance threshold (1.4)** in code, between retrieval and generation. This did work.

## Results

Chunk size test (overlap 20):

| chunk_size | Chunks | What happened |
|---|---|---|
| 80 | 10 | sentences cut in the middle |
| 150 | 6 | a heading got separated from its text; an orphan chunk "Friday are optional work-from-home days." |
| 250 | 2 | unrelated sections (PTO + Tech Stack) merged into one chunk |
| **190** | **4** | **one chunk per section: best for this file** |

Questions (chunk size 190, top 2, threshold 1.4):

| Question | Best distance | Answer | Verdict |
|---|---|---|---|
| How many vacation days do I get? | 1.221 | 20 | correct |
| Which days must I be in the office? | 0.925 | Tuesday, Wednesday, and Thursday | correct |
| What programming language do we use? | 1.178 | Python | correct but incomplete (also React, React Native) |
| Does PTO accrue monthly? | 0.783 | yes | correct |
| What is the dress code? | 1.553 | before the threshold: "a hybrid work model" (made up); after: I don't know | fixed by threshold |
| What is the CEO's name? | 1.504 | I don't know | correct |
| Is there free lunch? | 1.514 | I don't know | correct |

(The answers for the four answerable questions were recorded in a run with the threshold switched off, set to 99. Their distances are all under 1.4, so they should pass, but that run hasn't been repeated with 1.4 on.)

## What I learned

**Chunking**
- Chunk size matters even for a tiny file. Too small cuts sentences; too big mixes topics into one vector.
- A bad chunk can beat the right one. At size 150, the orphan chunk "Friday are optional work-from-home days." scored *higher* than the Paid Time Off chunk for "How many vacation days do I get?" (0.394 vs 0.390). Fixing the chunk size fixed the ranking.
- `chunk_size` is a maximum, not a target. The splitter cuts at paragraph, then line, then word breaks.
- Overlap only appears where text had to be cut. At 190, nothing was cut, so there was no overlap.

**Embeddings and search**
- An embedding is a list of numbers that captures meaning, so "vacation" can match "paid time off" with no shared words.
- Chunks and questions must be embedded with the same model.
- Similarity scores are rankings, not percentages. Look at the gap between 1st and 2nd place.
- FAISS L2 distance and cosine similarity give the same ranking here: distance = 2 - 2 x cosine (0.390 -> 1.22).
- FAISS stores only vectors, not text. You map result ids back to `chunks[i]` yourself.
- Top-k *always* returns k chunks, even when none are relevant. Often the 2nd chunk was filler ("Company Policy Manual").

**Generation**
- flan-t5-small gives very short answers ("20", "yes", "Python") and often only the first item of a list.
- Always look at what was retrieved before judging the answer: right chunk + wrong answer = generator problem; wrong chunk = chunking/embedding problem.

**Saying "I don't know"**
- The dress-code question got a confident made-up answer, "a hybrid work model", taken from the wrong chunk. This is what a RAG hallucination looks like.
- Telling the model in the prompt to say "I don't know" did nothing: flan-t5-small ignored it.
- A distance threshold in code fixed it. Off-topic questions sit far from every chunk (1.50 to 1.55) while answerable ones are closer (0.78 to 1.22), so 1.4 separates them, and the model isn't called at all.
- Lesson: enforce rules in code; treat the prompt as a hint.

## Shortcomings

- **Tiny test.** 4 answerable and 3 unanswerable questions. The 1.4 threshold is tuned to them.
- **Thin margin.** The closest unanswerable question (1.504) is only 0.10 above the threshold.
- **The threshold measures topic, not answers.** A question on a covered topic that the file can't answer (e.g. "How many sick days do I get?") would probably land under 1.4 and get a made-up answer. Not tested.
- **The threshold must be re-measured** whenever the document, chunk size or embedding model changes.
- **Tiny generator.** flan-t5-small gives terse, sometimes incomplete answers and won't refuse on its own.
- **Not done:** re-running the answerable questions with the threshold on, testing a tricky same-topic unanswerable question, and a hit-rate test across chunk sizes.

## Files

- `rag.py`: the whole pipeline, Steps 1 to 6.
- `my_knowledge.txt`: the knowledge base.
- `results/progress_notes.md`: what was run at each step and the results.
- `results/study_notes.md`: longer explanations of each concept.
- `results/*.png`, `results/screenshots/`: screenshots of each run.

Next project: [second_rag](../second_rag/README.md), the same idea on a real Wikipedia article, 176 times larger.
