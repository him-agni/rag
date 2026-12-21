# Second RAG - progress notes

Tutorial: https://amanxai.com/2025/02/25/building-a-rag-pipeline-for-llms/
No API keys. Knowledge source is a live Wikipedia article. Reuses the venv in first_rag/venv (Python 3.10.2).

## How this differs from first_rag

| Stage | first_rag | second_rag (this tutorial) |
|---|---|---|
| Source | local my_knowledge.txt (421 chars) | one Wikipedia article (`wikipedia` library) |
| Chunking | characters, RecursiveCharacterTextSplitter 190/20 | tokens, 256-token windows, 20-token overlap |
| Embedding | all-MiniLM-L6-v2 (384 dims) | sentence-transformers/all-mpnet-base-v2 (768 dims) |
| Index | FAISS IndexFlatL2, top 2 | FAISS IndexFlatL2, top 3 |
| Prompt | instruction + context + question | none; chunks joined into one context string |
| Answer | flan-t5-small (generative) | deepset/roberta-base-squad2 (extractive QA) |

## Step 0 - Setup (done)
- Activated the shared venv from second_rag: `..\first_rag\venv\Scripts\Activate.ps1`; ran `pip install wikipedia`.
- Import check printed `all good`: wikipedia, faiss, numpy, sentence-transformers, and `AutoTokenizer, AutoModelForQuestionAnswering, pipeline` from transformers 5.20.2 all import fine. Screenshot: screenshots/step0_import_check.png
- Still untested: actually calling the "question-answering" pipeline on transformers 5.x (importing `pipeline` only proves the import works). If it fails in Step 5, load model + tokenizer directly.

## Step 1 - Load Wikipedia article (done)
- topic = "Apple Inc.", `wikipedia.page(topic, auto_suggest=False)`.
- Title: Apple Inc. | Characters loaded: 74,017 (from a separate run of the same code; the screenshot only shows the end of the output, so title and count were scrolled off).
- First 500 chars start "Apple Inc. is an American multinational technology company headquartered in Cupertino..." and end mid-word at "Apple is one of the Big" (the `[:500]` slice cuts there). Screenshot: screenshots/step1_load_wikipedia.png
- Scale check: first_rag's file was 421 characters (4 chunks). This article is about 176x larger, so expect dozens of chunks (rough estimate 60 to 80; to be confirmed in Step 2).

## Step 2 - Token-based chunking (done)
Code: `chunk_text(text, chunk_size=256, overlap=20)`, same logic as the tutorial's `split_text` (tutorial puts this inside its Step 1).
Run needs the venv active first: without it, `python rag.py` failed with `ModuleNotFoundError: No module named 'wikipedia'` (system Python, not the venv).

| Measure | Result |
|---|---|
| Characters loaded (this run) | 74,185 (was 74,017 in Step 1: the article was edited in between) |
| Total tokens | 15,083 |
| Number of chunks | 64 (inside the 60 to 80 estimate) |
| Overlap chunk 0 -> chunk 1 | exactly 20 tokens (checked separately with the same tokenizer) |

Screenshots: screenshots/step2_run_title_and_count.png, step2_token_and_chunk_count.png, step2_chunk0.png, step2_chunk1.png

Findings:
- Chunk count checks out on paper: each new chunk starts 236 tokens later (256 - 20). Chunks 0 to 62 start at 0, 236, ..., 14,632 and chunk 63 starts at 14,868 and runs to 15,083. That gives 64 chunks, and the last one is shorter (215 tokens).
- Overlap confirmed: chunk 0 ends and chunk 1 starts with ", which brought jobs back to the company. under his leadership, apple returned to profitability through the". That is 20 tokens because "profitability" is 2 tokens (profit + ##ability).
- Chunks are lowercased ("apple inc. is an american..."): the mpnet tokenizer lowercases text. The extractive QA answers in Step 5 will be lowercase too (the tutorial's answer "siri assistant violated user privacy" is lowercase for the same reason).
- Detokenizing adds spaces around punctuation: "wozniak ' s", "mass - produced", "$ 1 trillion". Harmless for embeddings, but it will show up in answers.
- Chunk boundaries ignore sentences: chunk 1 starts with a bare comma. The overlap is what keeps a sentence that is cut at a boundary readable.
- Warning "Token indices sequence length is longer than the specified maximum (15083 > 512)" is harmless here: the whole article is only tokenized, never fed to a model. Each 256-token chunk is under the limit.
- Warning about unauthenticated HF Hub requests (no HF_TOKEN) is also harmless: it only affects download speed and rate limits.

## Step 3 - Embeddings + FAISS index (done)
Code: `SentenceTransformer("sentence-transformers/all-mpnet-base-v2")`, `encode(chunks)`, `faiss.IndexFlatL2(768)`, `index.add(...)` (tutorial's Step 2).

| Check | Expected | Result |
|---|---|---|
| Embeddings shape | (64, 768) | (64, 768) |
| Vectors in index | 64 | 64 |

Screenshot: screenshots/step3_embeddings_index.png

Findings:
- One 768-number vector per chunk, all 64 chunks stored in the index. Twice the size of first_rag's MiniLM vectors (384).
- First run downloaded the mpnet model: model.safetensors is 438 MB (the tokenizer files from Step 2 were under 1 MB). Later runs load it from the local Hugging Face cache.
- The same HF_TOKEN warning appeared again: harmless.
- IndexFlatL2 compares the question against every one of the 64 vectors (exact search, no approximation). Fine at this size.

## Step 4 - Retrieval, top 3 (done)
Code: `query = "Legal Cases Against Apple Computers"` (the tutorial's example, set in code instead of `input()`), `index.search(..., k=3)`. Added over the tutorial: prints chunk number and distance for each result.

| Rank | Chunk | Distance | What the chunk covers |
|---|---|---|---|
| 1 | 45 | 0.718 | Start of the "Litigation" section: Apple v. Samsung, Apple v. Microsoft, patent trolls, Nokia suit (2016) |
| 2 | 46 | 0.736 | Rest of "Litigation": ITC investigation (2017), Epic Games (2020), Ericsson (2022), EU Digital Markets Act fine (2025), UK £2 billion claim (2026) |
| 3 | 43 | 0.740 | "Criticism and controversies": anti-competitive behaviour, PRISM, $250 million shareholder lawsuit over delays to Siri AI upgrades (settled May 2026) |

Screenshots: screenshots/step4_legal_rank1_chunk45.png, step4_legal_rank2_chunk46.png, step4_legal_rank3_chunk43.png

Findings:
- Retrieval works: all 3 chunks are about lawsuits or legal disputes. None is off-topic.
- Chunks 45 and 46 are neighbours: chunk 46 starts with the 20-token overlap from the end of chunk 45 ("...the latter ' s products infringe on nokia ' s patents. most recently, in november"). The litigation section crossed a chunk boundary, and top 3 caught both halves.
- The three distances are very close (0.718 to 0.740, spread 0.022). The model sees them as about equally relevant. That gives no information yet about where a threshold should go: an off-topic question is needed for comparison.
- Rank 3 mentions a Siri lawsuit, but it is about delayed AI upgrades, not the tutorial's "siri assistant violated user privacy". The article has changed since the tutorial was written (Feb 2025), so the Step 5 answer may differ.
- Chunk text still includes Wikipedia section markers ("= = = litigation = = =", "= = = offices = = ="). They come from the article's "=== Heading ===" lines. Chunk 43 runs past its section into "Offices", so part of it is off-topic.
- Run note: one earlier attempt crashed at `wikipedia.page(...)` with `JSONDecodeError: Expecting value` because Wikipedia returned an error page instead of JSON (most likely rate limiting from repeated runs). Re-running worked. Not a code bug.

## Step 5 - Extractive question answering (done)
Code: `deepset/roberta-base-squad2` loaded with `AutoTokenizer` + `AutoModelForQuestionAnswering`, and a hand-written `answer_question(question, context)` in place of the tutorial's pipeline (tutorial's Step 4).

Why not the tutorial's code: transformers 5.20.2 no longer has `pipeline("question-answering")`. "question-answering" is missing from `SUPPORTED_TASKS` and `QuestionAnsweringPipeline` can't be imported. This was the risk flagged in Step 0. `answer_question` does the pipeline's job by hand:
1. Tokenize question + context into windows of at most 384 tokens, 128-token overlap (`truncation="only_second"`, `return_overflowing_tokens=True`). The 3 joined chunks made 3 windows.
2. The model gives every token a start score and an end score.
3. Ignore tokens outside the context (question, special tokens, padding), turn scores into probabilities (softmax).
4. Try the top 20 starts x top 20 ends, keep pairs with end >= start and at most 30 tokens; score = start prob x end prob.
5. Return the highest-scoring span, cut from the original context using the character offsets.

| Question | Answer | Score |
|---|---|---|
| Legal Cases Against Apple Computers | epic games | 0.393 |

Screenshot: screenshots/step5_legal_answer.png

Findings:
- The pipeline runs end to end: load -> chunk -> embed -> index -> retrieve -> answer.
- Same answer and score as the test run before adding the code to rag.py, so the result is repeatable (as long as the article doesn't change).
- "epic games" is correct but partial: chunk 46 says Epic Games filed a lawsuit against Apple in 2020. The retrieved chunks name many other cases (Samsung, Microsoft, Nokia, Ericsson, EU fine). An extractive model can only return one short span, so it can't list them.
- The question is really a topic phrase, not a question. The model has to guess what kind of span is wanted; a direct question ("Who filed a lawsuit against Apple in 2020?") should give a clearer answer and score.
- Different from the tutorial's "siri assistant violated user privacy": the article has changed since February 2025, so the retrieved chunks are different.
- Score 0.393 = the model's confidence in this span compared with other spans in the same window. Moderate, not high.
- The answer is lowercase because the chunks are lowercase (Step 2).


## Next
- Tutorial complete. Next: ask several real questions (answerable and off-topic) and record answer, score and top-3 distances for each.
- Consider saving the article to a local file after the first fetch, so runs don't depend on Wikipedia and the text stays fixed between runs.
- Ideas for later: try handle_impossible_answer for unanswerable questions; re-measure distances for mpnet before reusing any threshold; compare answers with first_rag.
