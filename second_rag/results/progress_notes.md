# Second RAG - progress notes

Tutorial: https://amanxai.com/2025/02/25/building-a-rag-pipeline-for-llms/
No API keys. Knowledge source is a live Wikipedia article. Reuses the venv in first_rag/venv (Python 3.10.2).

## How this differs from first_rag

| Stage | first_rag | second_rag (this tutorial) |
|---|---|---|
| Source | local my_knowledge.txt (421 chars) | one Wikipedia article (`wikipedia` library), saved to data/apple_inc.txt after the first fetch |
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

## Saved article (done)
- Step 1 now reads `data/apple_inc.txt` if it exists; otherwise it fetches from Wikipedia and saves the file. Delete the file to get a fresh copy.
- Why: Wikipedia failed twice with `JSONDecodeError` (error page instead of data), and the article had already changed once (74,017 -> 74,185 chars). With a saved copy, runs don't depend on Wikipedia and results stay comparable.
- Saved copy: revision 1392411556, 74,185 characters, the same text as Steps 2 to 5. Re-run gave the same 15,083 tokens, 64 chunks, chunks 45/46/43 at 0.718/0.736/0.740, and "epic games" at 0.393.
- The fetch branch now also catches `ValueError` (JSONDecodeError) and prints "Wait a minute and run again" instead of a traceback.
- Text is Wikipedia content (CC BY-SA 4.0), source: https://en.wikipedia.org/wiki/Apple_Inc.

## Step 6 - Test set of questions (done)
Code: Step 4 is now a `retrieve(question, k=3)` function. Step 6 loops over 7 answerable and 4 unanswerable questions and prints chunks, distances, answer and score.
Full output: results/step6_test_set_output.txt

| Question | Expected | Chunks | Distances | Answer | Score | Verdict |
|---|---|---|---|---|---|---|
| Who founded Apple? | Jobs, Wozniak, Wayne | 0, 2, 3 | 0.668, 0.892, 0.895 | steve jobs, steve wozniak, and ronald wayne | 0.725 | correct |
| Where is Apple headquartered? | Cupertino, California | 44, 43, 45 | 0.582, 0.650, 0.735 | cupertino | 0.328 | correct |
| When was the original Macintosh launched? | January 24, 1984 | 0, 4, 5 | 0.753, 0.800, 0.839 | 1984 | 0.897 | correct, partial (year only) |
| Who designed Apple's first logo? | Ron Wayne | 29, 0, 2 | 0.783, 0.828, 0.970 | ron wayne | 0.992 | correct |
| Who filed a lawsuit against Apple in August 2020? | Epic Games | 46, 45, 43 | 0.688, 0.734, 0.846 | epic games | 0.991 | correct |
| When did Tim Cook step down as CEO? | September 1, 2026 | 39, 24, 41 | 0.943, 0.961, 1.095 | november 1, 2011 | 0.408 | WRONG |
| Who succeeded Tim Cook as CEO? | John Ternus | 39, 41, 24 | 0.777, 1.000, 1.030 | john ternus | 0.716 | correct |
| What is Apple's dress code? | (not in article) | 42, 41, 32 | 1.078, 1.082, 1.105 | corporate secrecy | 0.103 | made-up answer |
| How many vacation days do Apple employees get? | (not in article) | 41, 62, 42 | 0.936, 0.999, 1.057 | half | 0.086 | made-up answer |
| Who won the 2022 FIFA World Cup? | (off-topic) | 53, 23, 52 | 1.749, 1.755, 1.792 | apple tv | 0.261 | made-up answer |
| What is the boiling point of water? | (off-topic) | 22, 54, 59 | 1.817, 1.865, 1.880 | apple energy, llc is a wholly owned subsidiary... | 0.002 | made-up answer |

Findings:
- Answerable: 6 of 7 correct (one partial: "1984" instead of "January 24, 1984").
- Unanswerable: 0 of 4 handled. The model always returns some span, because `answer_question` has no "no answer" option yet.
- The Tim Cook miss is an extraction problem, not a retrieval problem. Chunk 24 holds "on september 1, 2026, tim cook stepped down as ceo" and was retrieved (rank 2). Asked against each chunk alone: chunk 24 -> "september 1, 2026" (0.910), chunk 39 -> "2011 - 2026" (0.548), chunk 41 -> "november 1, 2011" (0.397, Ron Johnson leaving his role). Joined together, the wrong one won. Likely cause: the score is a softmax inside each 384-token window, so the correct span shares its window with the "2011 - 2026" near-miss and loses probability, while the wrong span sits in a window with less competition. Scores from different windows aren't truly comparable.
- Distances: answerable best = 0.582 to 0.943. Off-topic best = 1.749 and 1.817 (far away, easy to block). Near-topic unanswerable: dress code 1.078, but vacation 0.936, which is closer than the answerable Tim Cook question (0.943). Distance alone can't separate questions that sound like they belong to the company.
- QA scores: correct answers 0.328 to 0.992; unanswerable 0.002 to 0.261. They don't overlap here, but the gap is small: FIFA (0.261) vs Cupertino (0.328). The wrong Tim Cook answer (0.408) scored higher than the correct Cupertino one, so score alone can't catch wrong answers.
- On these 11 questions, "best distance < 1.0 AND score > 0.3" would accept all 7 answerable and reject all 4 unanswerable (vacation fails on score, FIFA fails on distance). Only 11 questions, so this is tuned to them, like first_rag's 1.4. NOT implemented yet.
- Distances are on a different scale from first_rag's (different model and documents, so only a rough comparison): answerable best here 0.58 to 0.94 vs 0.78 to 1.22 there. first_rag's 1.4 would let the near-topic unanswerable questions through (dress code 1.078, vacation 0.936).


## Step 7 - No-answer check, guard, per-chunk answering (done)
Code changes:
- `answer_question` now also returns a margin = best span's raw score (start logit + end logit) minus the "no answer" raw score (start and end both on the first token). Margin > 0: the model prefers a real answer. Answers and scores are unchanged (Step 5 still "epic games" 0.393; Step 6 output identical).
- A. No-answer check: answer only if margin > 0 (no tuning; 0 is the model's own cut-off).
- B. Guard: answer only if best distance < 1.0 and score > 0.3 (numbers picked from Step 6).
- C. Per-chunk: `answer_per_chunk` asks each of the 3 chunks alone, keeps the highest score, then applies the no-answer check.
Full output: results/step7_comparison_output.txt

| Question | A. no-answer check | B. guard | C. per-chunk |
|---|---|---|---|
| Who founded Apple? | jobs, wozniak, wayne (+8.05) | same | same (chunk 2, +9.14) |
| Where is Apple headquartered? | cupertino (+6.46) | same | apple park in cupertino (chunk 43, +5.25) |
| When was the original Macintosh launched? | 1984 (+6.27) | same | 1984 (chunk 0, +7.49) |
| Who designed Apple's first logo? | ron wayne (+12.92) | same | ron wayne (chunk 29, +12.96) |
| Who filed a lawsuit against Apple in August 2020? | epic games (+7.65) | same | epic games (chunk 46, +8.06) |
| When did Tim Cook step down as CEO? | november 1, 2011 (+0.10) WRONG | WRONG (same) | september 1, 2026 (chunk 24, +6.22) correct |
| Who succeeded Tim Cook as CEO? | john ternus (+6.06) | same | I don't know (best: arthur levinson, -4.41) |
| What is Apple's dress code? | I don't know (-9.21) | I don't know | I don't know |
| How many vacation days do Apple employees get? | I don't know (-9.94) | I don't know | I don't know |
| Who won the 2022 FIFA World Cup? | I don't know (-3.84) | I don't know | I don't know |
| What is the boiling point of water? | I don't know (-15.83) | I don't know | I don't know |

| Method | Answerable correct | Wrong answer given | Answerable refused | Unanswerable refused |
|---|---|---|---|---|
| Step 6 (no check) | 6/7 | 1 | 0 | 0/4 |
| A. no-answer check | 6/7 | 1 (Tim Cook) | 0 | 4/4 |
| B. guard | 6/7 | 1 (Tim Cook) | 0 | 4/4 |
| C. per-chunk | 6/7 | 0 | 1 (Ternus) | 4/4 |

Findings:
- The no-answer check alone fixes all 4 unanswerable questions, with no tuning. Margins: answerable +6.06 to +12.92 (except the wrong Tim Cook answer, +0.10); unanswerable -3.84 to -15.83.
- The guard gives exactly the same result as the no-answer check here, but its numbers were tuned on these questions. The no-answer check is preferred: it isn't fitted to this test set.
- Neither A nor B catches the wrong Tim Cook answer. Its margin (+0.10) is just above 0, so it's a near-tie. A small positive margin is a warning sign.
- Per-chunk fixes Tim Cook ("september 1, 2026", +6.22 from chunk 24) but loses Ternus: chunk 24 alone gives "john ternus" with only 0.336 and margin -0.99, so the model isn't sure without the surrounding chunks. C swaps a wrong answer for an "I don't know", which is the safer mistake.
- Per-chunk scores are higher for wrong spans too (vacation: "110, 000" 0.390 per-chunk vs "half" 0.086 joined), because each chunk has fewer competing spans. So B's score > 0.3 can't be reused with per-chunk answers; C relies on the margin instead.
- On these 11 questions, a combination would get everything right: use C, and if C says "I don't know" but the joined margin is clearly positive, use the joined answer (Tim Cook: C answers; Ternus: C refuses, joined +6.06 answers). This rule was designed after seeing the results, so it must be tested on new questions first. NOT implemented.

## Step 8 - Fresh questions (done)
Code: Step 7's loop is now a `compare(title, groups)` function, used for both question sets. Added method D, with its rule fixed before the fresh run: use C; if C says "I don't know" but the joined margin is > 0, use the joined answer. 10 new answerable questions (expected answers in comments, taken from the saved article) and 6 new unanswerable ones (3 near-topic, 1 false premise, 2 off-topic). None were used to choose any rule or number.
Check: the Step 7 part of the output is unchanged; D gets 11/11 on the Step 7 set (as designed).
Full output: results/step8_fresh_questions_output.txt

| Question | Expected | A. no-answer | B. guard | C. per-chunk | D. C + fallback |
|---|---|---|---|---|---|
| When did Apple introduce the Apple Watch? | September 9, 2014 | correct | correct | correct | correct |
| When did Apple become a public company? | December 12, 1980 | 2018 WRONG | 2018 WRONG | 2018 WRONG | 2018 WRONG |
| Who replaced John Sculley as CEO? | Michael Spindler | jean - louis gassee WRONG | WRONG | WRONG | WRONG |
| How much did Apple pay for Beats Electronics? | US$3 billion | correct | correct | correct | correct |
| What mixed-reality headset did Apple announce in June 2023? | Vision Pro | correct | correct | correct | correct |
| Where are Apple's European headquarters? | Cork, Ireland | china WRONG | china WRONG | I don't know | china WRONG |
| How much did Microsoft invest in Apple in 1997? | $150 million | I don't know (-9.31) | $ 150 million correct | I don't know | I don't know |
| Which company did Apple acquire in 1997? | NeXT | correct | correct | correct | correct |
| When did the first Apple Stores open? | May 2001 | 2002 WRONG | 2002 WRONG | may (no year) WRONG | may WRONG |
| When was the Apple II introduced? | April 16, 1977 | 1977 (year only) | I don't know (score 0.277) | I don't know | 1977 |
| What is Apple's parental leave policy? | (not in article) | I don't know | I don't know | I don't know | I don't know |
| What is the price of the iPhone 17? | (not in article) | I don't know | I don't know | I don't know | I don't know |
| What is Apple's stock ticker symbol? | (not in article) | I don't know | I don't know | I don't know | I don't know |
| When did Apple acquire Microsoft? | (false premise) | I don't know | I don't know | I don't know | I don't know |
| Who is the CEO of Tesla? | (off-topic) | ##nus (+3.79) WRONG | I don't know (distance 1.139) | ##nus WRONG | ##nus WRONG |
| How tall is Mount Everest? | (off-topic) | I don't know | I don't know | I don't know | I don't know |

| Method | Answerable correct | Wrong answer given | Answerable refused | Unanswerable refused |
|---|---|---|---|---|
| A. no-answer check | 5/10 | 4 | 1 | 5/6 |
| B. guard | 5/10 | 4 | 1 | 6/6 |
| C. per-chunk | 4/10 | 3 | 3 | 5/6 |
| D. C + fallback | 5/10 | 4 | 1 | 5/6 |
| (Step 7 set, for comparison: A) | 6/7 | 1 | 0 | 4/4 |

Findings:
- Much worse than on the Step 7 set: at best 5/10 answerable correct, and 4 confident wrong answers. The first 11 questions made every method look better than it is. D got 11/11 there and 5/10 here: a rule designed after seeing results didn't carry over.
- Two misses are retrieval failures, so no answering method could fix them:
  - "public company": the answer (december 12, 1980) is in chunk 4, ranked 10th (distance 0.883). The top chunk mentions "first publicly traded us company valued at over $1 trillion in 2018", so the model answered 2018.
  - "replaced John Sculley": the answer is in chunk 11, ranked 8th (distance 1.349). The top chunk (7) is about Sculley and Jean-Louis Gassée, so the model answered gassee with high confidence (0.852, +3.07).
- Two misses are extraction failures: the right chunk was ranked 1st.
  - European HQ: chunk 44 alone gives "cork in the south of ireland" (+4.43), but the joined context answers "china", and C picks chunk 43 ("china", higher score 0.432 but margin -1.90) then refuses.
  - First stores: chunk 31 alone gives "may 2001" (+10.61), but joined says "2002", and C picks chunk 16 ("may", higher score 0.742, lower margin +5.80).
  - In both, choosing the per-chunk answer by highest margin instead of highest score would have been right. Noted only: this was seen after the run, so it needs another fresh set before trusting it.
- The no-answer check refused a correct answer: Microsoft's $150 million (chunk 14 alone: 0.615 but margin -11.94). The model was sure of the span but still preferred "no answer". B (score 0.458 > 0.3) answered it.
- Chunking bug found: "Who is the CEO of Tesla?" was answered "##nus". Chunk 39 starts in the middle of the word "ternus": the token window cut it into "ter" + "##nus", and `convert_tokens_to_string` leaves the "##" piece as text. The model then picked that fragment (+3.79). Only B's distance check (1.139 > 1.0) refused it.
- B did best overall here (5/10, 6/6) even though its numbers came from Step 6. Its distance check is what caught Tesla.
- Unanswerable questions were mostly easy: 21 of 24 refusals across the four methods (the 3 misses are all Tesla). The false-premise question ("When did Apple acquire Microsoft?") was refused by all four (margins -12.4 to -15.6).

## Step 9 - Simple fix: whole-word chunks, chunk size 96 (done, not committed)
Code: in `chunk_text`, move each chunk edge back while the token there starts with "##" (2 small loops), and change chunk_size from 256 to 96. Nothing else changed (k = 3, overlap 20).

Retrieval check first: for the 17 answerable questions, is the chunk holding the expected answer in the top 3?

| Chunk size | Whole words | Chunks | Chunks starting with "##" | Answer chunk in top 3 |
|---|---|---|---|---|
| 256 | no (before) | 64 | 3 | 13/17 |
| 256 | yes | 64 | 0 | 13/17 |
| 192 | yes | 88 | 0 | 13/17 |
| 128 | yes | 140 | 0 | 14/17 |
| 96 | yes | 199 | 0 | 14/17 (12 at rank 1) |
| 64 | yes | 344 | 0 | 12/17 |

Picked 96. Bonus: 3 chunks x 96 tokens fit in one 384-token QA window, so the right answer can't lose to a span in another window.

End-to-end, all 27 questions, method A (no-answer check), k = 3. Full output: results/step9_chunk96_output.txt

| | Answerable correct | Wrong answers | Answerable refused | Unanswerable refused |
|---|---|---|---|---|
| Before (256) | 11/17 | 5 | 1 | 9/10 |
| After (96, whole words) | 11/17 | 3 | 3 | 9/10 |

Changes per question (A):
- Fixed: European HQ ("cork in the south of ireland"), first stores ("may 2001"), Apple II now full date ("april 16, 1977"), Macintosh now full date ("january 24, 1984"), Tesla "##nus" gone (now "I don't know").
- Now refused (were correct): Tim Cook stepped down, Ternus. The joined answer was right ("september 1, 2026", "john ternus") but the margin went negative.
- New wrong answers: "Which company did Apple acquire in 1997?" -> "power computing" (was "next"); "What is Apple's stock ticker symbol?" -> "ipo".
- Still wrong (retrieval misses): public company -> "2018", replaced Sculley -> "jean - louis gassee".
- Small artefact: "patents. epic games" (span runs across a sentence end).

Also tried k = 5 with 96: public company fixed ("december 12, 1980"), but more new wrong answers (founded -> "wozniak", Tim Cook -> "august 24, 2011", Sculley -> "john ternus", European HQ -> "europe", and unanswerable Tesla -> "john ternus"). Total 11/17 correct, 4 wrong, 2 refused, 9/10 unanswerable refused. Kept k = 3.

Findings:
- The simple fix doesn't raise the number of correct answers (11/17 both ways), but it turns 2 wrong answers into "I don't know" and removes the "##" fragment bug. Fewer confident wrong answers = a safer system.
- Better retrieval (14/17 in top 3) doesn't fully carry through: smaller chunks give the QA model less surrounding context, so some answers become less certain (Tim Cook, Ternus).
- B's guard numbers (distance < 1.0, score > 0.3) were picked at chunk size 256. Distances change with chunk size, so B isn't valid at 96 without re-measuring.
- Step 5's tutorial question now answers "apple corps v. apple computer" (0.083) instead of "epic games": the question is a vague topic phrase, so the answer depends a lot on which small chunks come back.

## Next
- Commit Step 8 and Step 9 (not committed yet).
- Remaining failures are limits of this small extractive model and plain top-3 retrieval. Next real step up would be a reranker (re-score the top 10 chunks with a cross-encoder) or a generative model.
- Test "pick per-chunk answer by highest margin" on another fresh set before adopting it.
- Ideas for later: compare answers with first_rag; try a larger top k (5) for per-chunk answering.
