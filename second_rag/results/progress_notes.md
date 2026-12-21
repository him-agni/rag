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
## Step 2 - Token-based chunking (to do)
## Step 3 - Embeddings + FAISS index (to do)
## Step 4 - Retrieval, top 3 (to do)
## Step 5 - Extractive question answering (to do)

## Next
- Step 2: token-based chunking with the mpnet tokenizer (256 tokens, 20 overlap). Check total tokens, number of chunks, and that the last 20 tokens of chunk 0 equal the first 20 of chunk 1.
- Ideas for later: try handle_impossible_answer for unanswerable questions; re-measure distances for mpnet before reusing any threshold; compare answers with first_rag.
