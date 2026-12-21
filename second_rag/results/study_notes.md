# RAG study notes - second_rag (concepts)

Companion to progress_notes.md (which holds results). This file holds explanations. Updated as we go.
General RAG concepts (what RAG is, embeddings, FAISS, thresholds) are in ../../first_rag/results/study_notes.md. This file only covers what is new here.

## 1. RAG vs a RAG pipeline
- RAG = the idea: give the model relevant text from your own documents at question time.
- RAG pipeline = the concrete chain of stages that implements it: load -> chunk -> embed -> index -> retrieve -> (guard) -> augment -> generate.
- Many different pipelines can implement the same RAG idea (other chunkers, vector stores, rerankers, models). To fix a bad answer, find the failing stage.

## 2. Wikipedia as a knowledge source
- `wikipedia.page(topic).content` returns the whole article as plain text (no HTML). The `wikipedia` library is a wrapper around Wikipedia's public API: no account, no API key.
- auto_suggest=False stops the library "correcting" the title to a different page.
- DisambiguationError: the title is ambiguous (e.g. "Mercury"); the exception carries a list of options. PageError: no such page.
- Scale: "Apple Inc." = 74,017 characters versus 421 in first_rag. Real documents are big, so chunking, top-k and any threshold matter far more than they did on the toy file.
- The `print(document[:500])` slice ends mid-word ("Apple is one of the Big"). That is just the slice, not a loading problem.
- The knowledge base is whatever the article says today. Wikipedia changes, so the character count and some facts can differ between runs.

## 3. Token-based chunking (to be filled in)
## 4. Embeddings with all-mpnet-base-v2 (to be filled in)
## 5. Extractive QA vs generative answers (to be filled in)
- Generative (first_rag, flan-t5-small): writes new text, can make things up.
- Extractive (this tutorial, roberta-base-squad2): can only select a span from the context, cannot invent, but cannot write a full sentence.
- SQuAD2 models were trained on unanswerable questions, so they can return "no answer". The Hugging Face pipeline has a handle_impossible_answer option (not used by the tutorial; untested here).

## Next
- Fill in sections 2 to 5 as each step is completed.
