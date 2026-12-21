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

## 3. Token-based chunking
- A token is the unit a model reads: a whole word, a piece of a word ("profitability" -> "profit" + "##ability"), or punctuation. The "##" marks a piece that continues the previous word.
- Why chunk by tokens, not characters: models have a token limit (all-mpnet-base-v2 embeds up to 384 tokens; the tokenizer reports 512). Counting tokens guarantees each chunk fits. A character count can't, because the number of tokens per character varies.
- The sliding window: take 256 tokens, then step forward 236 (256 - 20), so neighbouring chunks share 20 tokens. Number of chunks is about (total - 256) / 236 + 1, rounded up: 15,083 tokens -> 64 chunks.
- Overlap is a safety net: a sentence cut at a chunk boundary still appears whole (or nearly) in one of the two chunks.
- Trade-off vs first_rag's RecursiveCharacterTextSplitter: that one tries to split at paragraph/sentence/word breaks. This one cuts blindly at token 256, so chunks can start mid-sentence (chunk 1 starts with a comma).
- tokenize -> convert_tokens_to_string is not a perfect round trip: text comes back lowercased (this tokenizer lowercases) and with spaces around punctuation ("wozniak ' s"). The original capitalisation is lost from the chunks.
- The "sequence length is longer than ... 512" warning appears because the whole article is tokenized in one go. It only matters if that whole sequence is sent to the model, which never happens here.
## 4. Embeddings with all-mpnet-base-v2
- An embedding turns a chunk of text into a list of numbers (a vector) so that texts with similar meaning get vectors that are close together.
- all-mpnet-base-v2 gives 768 numbers per text; first_rag's all-MiniLM-L6-v2 gave 384. mpnet is bigger (438 MB vs about 90 MB), slower, and usually better at matching meaning.
- `encode(chunks)` returns a 2-D array: one row per chunk, one column per dimension -> shape (64, 768).
- The tokenizer from Step 2 and this model come from the same Hugging Face repo, so the 256-token chunks are measured in the model's own tokens and fit under its 384-token input limit.
- IndexFlatL2 = "flat" (no clever structure, checks every vector) + "L2" (Euclidean distance: smaller = more similar). Exact and fast enough for a few thousand vectors.
- Distances from mpnet are on a different scale than MiniLM's, so first_rag's threshold of 1.4 can't be reused without measuring again.
## 4b. Retrieval (top-k search)
- The question goes through the same embedding model as the chunks, so it becomes a 768-number vector in the same space.
- `index.search(query_vector, k)` returns two arrays: `distances` (how far each match is, smallest first) and `indices` (which chunk number it is).
- Top-k is fixed: you always get k chunks back, even if none of them is relevant. That's why first_rag needed a distance threshold.
- Neighbouring chunks often come back together (here 45 and 46) when the answer sits in one section that crossed a chunk boundary.
- Close distances (0.718 to 0.740) mean the model can't tell the results apart much. A threshold can only be chosen by comparing these with distances for off-topic questions.

## 5. Extractive QA vs generative answers
- Generative (first_rag, flan-t5-small): writes new text, can make things up.
- Extractive (this tutorial, roberta-base-squad2): can only select a span from the context, cannot invent, but cannot write a full sentence.
- SQuAD2 models were trained on unanswerable questions, so they can return "no answer". The Hugging Face pipeline had a handle_impossible_answer option for this; with the pipeline gone (transformers 5.x), it would have to be added to `answer_question` by hand (compare the span score with the score of the special start token, which is how the model says "no answer").
- How an extractive model answers: it reads question + context together and gives every context token two scores, "answer starts here" and "answer ends here". The answer is the span between the best start and end. It never writes new words.
- Context longer than the model's limit (384 tokens here, 512 max for roberta) is split into overlapping windows; each window is scored and the best span overall wins. 3 chunks of 256 mpnet tokens -> 3 windows.
- The score (0 to 1) is start probability x end probability. It compares spans with each other; it is not a guarantee the answer is right.
- Limits seen in Step 5: one short span only (can't list several lawsuits), lowercase output, and a vague topic-style question gives a partial answer.
- Pipelines are convenience wrappers. When a library removes one (as transformers 5.x did here), the same steps can be written with the tokenizer and model directly.

## 6. Testing a RAG pipeline with a question set
- Use two groups: answerable (the answer is in the document; write the expected answer down first) and unanswerable. Split unanswerable into near-topic ("What is Apple's dress code?") and off-topic ("Who won the World Cup?"). Near-topic ones are the hard ones.
- Record, for every question: retrieved chunk numbers, distances, answer, score, verdict. Then check which stage failed: retrieval (right chunk not in the top k) or extraction (right chunk retrieved, wrong span picked).
- Keep the document fixed (saved file) so a change in results comes from a code change, not from Wikipedia being edited.
- Two signals for "don't answer": retrieval distance (is anything in the document close to the question?) and QA score (how sure is the model about the span?). Off-topic questions are far in distance; near-topic ones can be as close as real questions, so distance alone isn't enough.
- A QA score is relative: softmax over the spans inside one window. A wrong answer alone in a window can look confident, and a right answer next to a near-miss can look unsure. So a score threshold helps but can't catch every wrong answer.
- Any threshold picked from a small test set is tuned to those questions. Check it on new questions before trusting it.

## 7. Saying "I don't know": no-answer check, guard, per-chunk
- Logit = the model's raw score for a token before softmax turns scores into probabilities. Logits from different windows or chunks are more comparable than probabilities, because softmax rescales each window separately.
- SQuAD2 models were trained to point both start and end at the first token (`<s>`) when the context has no answer. So "no answer" has its own score: start logit + end logit at position 0.
- Margin = best real span's score minus the no-answer score. Positive: the model prefers an answer. Negative: it prefers "no answer". The cut-off (0) comes from training, so it isn't tuned to my test questions. That's its big advantage over a hand-picked guard.
- A margin close to 0 (Tim Cook: +0.10) means a near-tie: the answer may be wrong even though it passes.
- Guard (distance + score thresholds) is the first_rag approach. It worked equally well here, but its numbers came from the same 11 questions, so it may not generalise.
- Joined context vs per-chunk:
  - Joined: chunks can help each other (Ternus is only answered when chunk 24 is read with its neighbours), but a near-miss in the same window can steal probability from the right answer (Tim Cook).
  - Per-chunk: each chunk answers alone, so a strong answer isn't diluted; but each chunk loses context, and wrong spans get higher scores because there is less competition.
- Two kinds of mistakes: a wrong answer (bad: the user trusts it) and a wrong "I don't know" (annoying but safe). Per-chunk traded one wrong answer for one wrong refusal.
- Any rule designed after seeing the results (like "per-chunk, fall back to joined") must be checked on fresh questions.

## 8. Fresh questions and overfitting
- A test set used to choose rules becomes part of the tuning. Results on it look better than they really are. Here D went from 11/11 on the questions it was designed from to 5/10 on fresh ones.
- Fix the rule before running the fresh set and write expected answers first. Otherwise it's easy to explain away failures.
- Two failure stages, two different fixes:
  - Retrieval miss: the chunk with the answer isn't in the top k (here ranks 8 and 10). Answering tricks can't help; fix chunking, the embedding model or k.
  - Extraction miss: the right chunk is retrieved but the model picks another span (Cork -> "china", May 2001 -> "2002"). Fix how the answer is chosen.
- Retrieval can be "fooled" by a chunk that shares the question's words but not its meaning: "public company" matched "first publicly traded us company valued at over $1 trillion".
- Confident wrong answers exist: "jean - louis gassee" scored 0.852 with margin +3.07. Score and margin measure how sure the model is, not whether it's right.
- Token-window chunking can cut words in half ("ter" + "##nus"). The "##" piece then shows up as text in the chunk and can even become an answer.

## Next
- All tutorial steps covered. Add sections for new experiments (more questions, "no answer" handling, threshold for mpnet) as they happen.
