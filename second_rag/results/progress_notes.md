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

## Step 3 - Embeddings + FAISS index (to do)
## Step 4 - Retrieval, top 3 (to do)
## Step 5 - Extractive question answering (to do)

## Next
- Step 3: embed the 64 chunks with all-mpnet-base-v2 and build a FAISS IndexFlatL2. Check the embeddings shape is (64, 768) and index.ntotal is 64.
- Ideas for later: try handle_impossible_answer for unanswerable questions; re-measure distances for mpnet before reusing any threshold; compare answers with first_rag.
