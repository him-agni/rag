# second_rag: RAG on a real Wikipedia article

My second RAG project. It answers questions about the Wikipedia article "Apple Inc." (74,185 characters, about 176 times bigger than [first_rag](../first_rag/README.md)'s file).
It started from a tutorial and then went further: testing with real questions, teaching it to say "I don't know", and fixing problems the tests found.
Everything is free and runs locally. No API keys.

Tutorial followed: https://amanxai.com/2025/02/25/building-a-rag-pipeline-for-llms/

## The pipeline (current version)

```
Wikipedia "Apple Inc."   (wikipedia library, fetched once, saved to data/apple_inc.txt)
   -> split into chunks          (mpnet tokenizer, 96 tokens, 20 overlap, whole words only)  -> 199 chunks
   -> turn chunks into vectors   (all-mpnet-base-v2, 768 numbers per chunk)
   -> store vectors              (FAISS IndexFlatL2)

question
   -> turn into a vector         (same mpnet model)
   -> find the 3 closest chunks  (FAISS search)
   -> pick the answer span       (deepset/roberta-base-squad2, extractive QA)
   -> no-answer check            (if the model prefers "no answer", reply "I don't know")
```

## Tools used at each stage

| Stage | Tool | Settings | Uses AI? |
|---|---|---|---|
| Load | `wikipedia` library (1.4.0) | `wikipedia.page("Apple Inc.", auto_suggest=False)`, then saved to a file | no |
| Chunking | tokenizer of `sentence-transformers/all-mpnet-base-v2` | 96 tokens per chunk, 20 overlap, never cut inside a word | no, just counting tokens |
| Embedding | `all-mpnet-base-v2` (sentence-transformers) | 768 numbers per chunk, 438 MB model | yes |
| Vector store / search | FAISS `IndexFlatL2` | exact search, L2 distance | no, just maths |
| Retrieval | `retrieve(question, k=3)` | top 3 chunks + distances | no |
| Answering | `deepset/roberta-base-squad2` (transformers) | copies a span (max 30 tokens) from the chunks | yes |
| "I don't know" | no-answer margin | answer only if margin > 0 | uses the same QA model |

## How to run

This project reuses first_rag's virtual environment.

```powershell
cd second_rag
..\first_rag\venv\Scripts\Activate.ps1
pip install wikipedia
python rag.py
```

- Your prompt must start with `(venv)`. Without it you get `ModuleNotFoundError: No module named 'wikipedia'`.
- The first run downloads the models (mpnet about 438 MB, roberta about 500 MB).
- The article is read from `data/apple_inc.txt`. Delete that file to fetch a fresh copy from Wikipedia.
- The output is long: it prints each step, then runs all 27 test questions through 4 answering methods (Steps 7 and 8).

## What I changed compared with the tutorial

| Tutorial | Now | Why |
|---|---|---|
| Topic typed in with `input()` | `"Apple Inc."` set in the code, `auto_suggest=False` | repeatable runs; stops the library from "correcting" the title to a different page |
| Fetches Wikipedia every run | fetched once, saved to `data/apple_inc.txt` | Wikipedia twice sent back an error page (`JSONDecodeError`), and the article changed between runs (74,017 -> 74,185 characters) |
| Chunks of 256 tokens | 96 tokens, whole words only | tested sizes 256 to 64 (see below); the old cut left word pieces like "##nus" in chunks |
| `pipeline("question-answering")` | `answer_question()` written by hand | transformers 5.20.2 no longer has that pipeline |
| Only prints the answer | prints chunk numbers, distances, score and margin | needed to see why an answer was right or wrong |
| Always gives an answer | "I don't know" when the no-answer margin is negative | the model always picked *some* span, even for off-topic questions |
| One example question | 27 test questions with expected answers | one question tells you nothing |

## Results

**The tutorial's question** ("Legal Cases Against Apple Computers"): with 256-token chunks the answer was "epic games" (score 0.393); with 96-token chunks it is "apple corps v. apple computer" (0.083). The tutorial got "siri assistant violated user privacy", but the article has changed since it was written. The question is a vague topic phrase, so the answer changes a lot with which chunks come back.

**First test set: 7 answerable + 4 unanswerable questions** (256-token chunks)

| Version | Answerable correct | Wrong answers | Unanswerable caught |
|---|---|---|---|
| No check (Step 6) | 6/7 | 1 | 0/4 (all got made-up answers, e.g. dress code -> "corporate secrecy") |
| With the no-answer check (Step 7) | 6/7 | 1 | 4/4 |

**Fresh test set: 10 answerable + 6 unanswerable questions**, written after the rules were chosen (256-token chunks)

| Method | Answerable correct | Wrong answers | Unanswerable caught |
|---|---|---|---|
| A. no-answer check | 5/10 | 4 | 5/6 |
| B. guard (distance < 1.0 and score > 0.3) | 5/10 | 4 | 6/6 |
| C. ask each chunk separately | 4/10 | 3 | 5/6 |
| D. C, falling back to the joined answer | 5/10 | 4 | 5/6 |

**After the chunking fix: all 27 questions, method A**

| Chunks | Right chunk in the top 3 | Answerable correct | Wrong answers | Said "I don't know" to an answerable question | Unanswerable caught |
|---|---|---|---|---|---|
| 256 tokens | 13/17 | 11/17 | 5 | 1 | 9/10 |
| 96 tokens, whole words | 14/17 | 11/17 | 3 | 3 | 9/10 |

Full outputs are in `results/step6_test_set_output.txt` to `results/step9_chunk96_output.txt`.

## What I learned

**Real documents are different from toy ones**
- 74,000 characters became 15,083 tokens and 64 chunks at 256 tokens (199 at 96). Chunk size, top-k and thresholds matter far more than in first_rag.
- A live source changes: the Wikipedia article was edited during the project. Saving a copy makes results comparable.

**Chunking**
- Counting *tokens* (not characters) guarantees each chunk fits the model's input limit.
- The token chunker cuts blindly, so chunks start mid-sentence and come back lowercase with odd spacing ("wozniak ' s", "$ 1 trillion"). Answers come out lowercase too.
- It can also cut inside a word. "ternus" became "ter" + "##nus", and the model then answered "Who is the CEO of Tesla?" with "##nus". Moving the chunk edge back to a word boundary fixed it.
- Smaller chunks (96) put the right chunk in the top 3 more often, but each chunk carries less context, so the answer model sometimes becomes unsure. Better retrieval did not automatically mean better answers.

**Extractive vs generative answers**
- roberta-base-squad2 can only copy a span from the text. It never invents words, but it can copy the *wrong* span, and it can't list several things or write a sentence.
- How it picks: every token gets an "answer starts here" and an "answer ends here" score; the best start/end pair is the answer.
- The score (0 to 1) shows how sure the model is compared with other spans, not whether it's right. "jean - louis gassee" scored 0.852 and was wrong.

**Saying "I don't know"**
- SQuAD2 models were trained to point at the first token when there's no answer. Comparing that "no answer" score with the best span's score (the margin) is a built-in "I don't know" check with no tuning needed. It caught 4/4 unanswerable questions in the first set.
- It isn't perfect: it refused a correct answer ("$ 150 million") and passed a wrong one with a margin of only +0.10. A margin close to 0 is a warning sign.
- In first_rag a distance threshold did this job. Here distance alone wasn't enough: "How many vacation days do Apple employees get?" (not in the article) was *closer* (0.936) than a real question (0.943). Questions that sound like they belong to the company land close to real chunks.

**Testing**
- Write the expected answer *before* running a question.
- Use unanswerable questions too: near-topic ("dress code"), false premise ("When did Apple acquire Microsoft?") and off-topic ("boiling point of water").
- When an answer is wrong, find the failing stage. Retrieval miss: the right chunk isn't in the top k. Extraction miss: the right chunk was there but the model picked another span. They need different fixes.
- A rule designed after looking at results will look great on those results. Method D got 11/11 on the questions it was designed from, and 5/10 on fresh ones. Always re-test on questions you haven't seen.
- A wrong answer is worse than "I don't know". The chunking fix kept the same number of correct answers but turned 2 wrong answers into refusals.

**Libraries change**
- transformers 5.x removed `pipeline("question-answering")`. A pipeline is only a shortcut; the same steps (tokenize, run the model, pick the span) can be written by hand.
- Wikipedia blocks clients it can't identify and sometimes refuses requests, so a cached copy is safer.

## Shortcomings

- **Only 11 of 17 answerable questions are answered correctly.**
- **Retrieval still misses some answers.** "When did Apple become a public company?" retrieves a chunk about being the "first publicly traded US company valued at over $1 trillion" and answers "2018" (the real answer, December 12, 1980, is in a chunk ranked 5th). "Who replaced John Sculley as CEO?" answers "jean - louis gassee" (the answer chunk is ranked 7th).
- **Wrong answers still happen.** 3 answerable questions get confident wrong answers, and 1 of the 10 unanswerable questions too ("stock ticker" -> "ipo").
- **Extractive answers are rough.** Only one span, lowercase, sometimes partial (with 256-token chunks, "1984" instead of "January 24, 1984") or with extra words ("patents. epic games").
- **The guard (method B) is out of date.** Its numbers were picked at chunk size 256; distances change with chunk size, so it isn't valid at 96.
- **Small test set.** 27 questions; every number here could shift with more.
- **Slow and noisy output.** Each run re-embeds all chunks and runs all 27 questions through 4 methods.

## Ideas not done yet

- Add a reranker: re-score the top 10 chunks with a cross-encoder model before answering. This is the most likely fix for the retrieval misses.
- Try a generative model (like first_rag) on the retrieved chunks, for full-sentence answers.
- Test "pick the per-chunk answer with the highest margin" on another fresh question set.

## first_rag vs second_rag

| | first_rag | second_rag |
|---|---|---|
| Source | 421-character text file I wrote | 74,185-character Wikipedia article |
| Chunking | characters, `RecursiveCharacterTextSplitter` 190/20 | tokens, 96/20, whole words |
| Embedding | all-MiniLM-L6-v2 (384 numbers) | all-mpnet-base-v2 (768 numbers) |
| Search | FAISS IndexFlatL2, top 2 | FAISS IndexFlatL2, top 3 |
| Answer model | flan-t5-small: *writes* an answer, can invent | roberta-base-squad2: *copies* a span, can't invent |
| "I don't know" | distance threshold 1.4 | the QA model's own no-answer margin |
| Test questions | 7 | 27 |

## Files

- `rag.py`: the whole pipeline (Steps 1 to 5), plus the test sets and comparisons (Steps 6 to 8).
- `data/apple_inc.txt`: saved copy of the article (Wikipedia revision 1392411556, CC BY-SA 4.0, https://en.wikipedia.org/wiki/Apple_Inc.).
- `results/progress_notes.md`: what was run at each step, with full result tables.
- `results/study_notes.md`: longer explanations of each concept.
- `results/step*_output.txt`: full program output for Steps 6 to 9.
- `results/screenshots/`: screenshots of Steps 0 to 5.
