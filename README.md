[![CI](https://github.com/tuankhoi1007/pubmedqa-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/tuankhoi1007/pubmedqa-rag/actions/workflows/ci.yml)

# pubmedqa-rag

Retrieval-augmented question answering over [PubMedQA](https://pubmedqa.github.io/) ([Jin et al., 2019](https://aclanthology.org/D19-1259/), EMNLP): given a biomedical research question, retrieve PubMed abstract passages and answer **yes / no / maybe** with cited sources.

> Research demo only. **Not medical advice.**

![v1 local demo](docs/demo.gif)

## Pipeline

The evaluated system embeds the question, searches a FAISS index, optionally reranks with MedCPT, and asks Gemini to answer from the passages that remain.

```mermaid
flowchart LR
  A[Question] --> B[bge-small-en-v1.5]
  B --> C[FAISS IndexFlatIP]
  C -->|rank-1 score below 0.68| X[out_of_scope]
  C -->|top-50| D[MedCPT cross-encoder]
  D -->|top-10| E[Prompt exp10]
  E --> F[gemini-3.5-flash-lite]
```

- **Embedding:** `BAAI/bge-small-en-v1.5`, CLS pooling, L2-normalized, no query prefix. FAISS `IndexFlatIP` is exact inner-product search.
- **Reranker:** `ncbi/MedCPT-Cross-Encoder` in float32, Hugging Face revision `71caf65d4927987813984f54c284405a13fcca49`. It scores the dense top-50 and the generator sees the top-10. The library default is `reranker=none`, which keeps the dense top-10 and does not load MedCPT. MedCPT is the cross-encoder from [Jin et al., 2023](https://doi.org/10.1093/bioinformatics/btad651), Bioinformatics.
- **Generation:** prompt `exp10` (`src/rag/prompts/exp10.txt`) and `gemini-3.5-flash-lite`. The model writes a short reasoning and ends with `Answer: yes|no|maybe`. `top_k` is 10.
- **Out-of-scope gate:** if the best dense score, measured before any rerank, is below 0.68, the answer is `out_of_scope` and Gemini is not called.
- **Corpus:** passages from `pqa_labeled` only (the v1 index: 1,000 abstracts, 3,358 chunks), or that index plus 50,000 `pqa_artificial` distractors. The abstract conclusion (`long_answer`) is not indexed.
- **Serving:** FastAPI (`POST /ask`, `GET /health`) with Gradio at `/ui`, one worker, shared limiter (15 requests / 60 s).

## Splits

`pqa_labeled` train order has 1,000 rows, indexed 0–999.

| Split | Rows | Use |
|---|---|---|
| Dev | `[0, 200)` | Prompt and `top_k` tuning |
| Held-out | `[200, 700)` | The 500-question numbers below |
| Test | `[700, 1000)` | Not used |

`[700, 1000)` is rows 700–999.

## Held-out results

Five hundred questions, indexes 200–699. Accuracy is `pred == gold` on every stored row. Macro-F1 is the unweighted mean of the yes, no, and maybe F1 scores from `eval_e2e._prf`, rounded to three decimals from 0.5487237979819583, 0.4822631888624472, and 0.5289441513250757. The same three values come from `scripts.analysis.stats.macro_f1`.

| Setting | Correct | Accuracy | Macro-F1 | Unparsed |
|---|---:|---:|---:|---:|
| v1 index (1,000 gold abstracts, ceiling) | 355/500 | 71.0% | 0.549 | 0 |
| 50k distractor index, dense only | 292/500 | 58.4% | 0.482 | 0 |
| 50k distractor index, dense + MedCPT rerank | 335/500 | 67.0% | 0.529 | 0 |

The v1 index is a ceiling. It contains the gold abstract of every labeled question and only 3,358 passages, so retrieval almost always hits. The 50k distractor index is the realistic setting: the same questions are searched with 50,000 extra abstracts in the way. On that index, MedCPT reranking lifts accuracy from 58.4% to 67.0%, still below the ceiling. Quote accuracy from that 50k setting. Live PubMed search is not part of this table.

An unparsed row has an empty `pred` or a `pred` outside `yes` / `no` / `maybe`, including `parse_fail` and `out_of_scope`. Each run has 0 unparsed rows and 0 empty predictions. Accuracy keeps those rows in the denominator, so one would count as wrong. `_prf` does not add a fourth F1 for them. For the gold label they are false negatives (`gold == label` and `pred != label`). They are not false positives of yes, no, or maybe, because the prediction is not that label.

**Retrieval on the dev slice** (rows 0–199, v1 index, dense; a hit is any passage from the gold abstract): Recall@5 0.985, MRR@5 0.968, Recall@10 0.990, MRR@10 0.969. BM25 reached Recall@5 0.945, and hybrid RRF did not beat dense.

On the v1 held-out run, maybe remains the weak label: F1 0.111, support 40, and 6 of 68 maybe predictions are correct.

## Live PubMed mode

`RAG_RETRIEVER=live` searches PubMed through NCBI E-utilities instead of the local FAISS index. The FAISS path and the held-out numbers above stay the same. Quote accuracy only from the 50k distractor index: dense retrieval plus MedCPT, 335/500, **67.0%**. A PubMedQA question is taken from a PubMed abstract, so a live search will almost always find that same paper. An accuracy on those questions would not measure retrieval. A MedCPT gate fit on those PubMedQA questions is optimistic for the same reason: the source abstract is already in PubMed.

The live path has three layers.

1. **Query.** `esearch` uses `db=pubmed`, `sort=relevance`, and `retmax` 20 by default (at most 50). The first search drops stopwords, including question words and the generic words effect, reduce, and risk, then joins the remaining keywords with `AND` (`query_mode=keywords_and`). `no`, `not`, `nor`, and `without` are omitted too, because PubMed does not index them and an AND query that includes `no` returns no hits. If PubMed reports fewer than three hits, one more search joins those same keywords with `OR` (`query_mode=fallback_or`) and is kept only when its count is strictly higher. The query that supplied the ids is `retrieval_query`. `efetch` reads the title, abstract, year, and journal. Articles with no abstract are dropped.

2. **Score floor.** With MedCPT, if no abstract remains or the top-1 logit is below 0, the label is `insufficient_evidence` and Gemini is not called. `RAG_LIVE_MIN_SCORE` overrides that floor. With `reranker=none` there is no logit, so the floor stays off and a warning is logged. The 0.68 dense gate is not used on this path.

3. **Labels (`live_v2`).** The model may answer `yes`, `no`, or `maybe` and cite PMIDs. `out_of_scope` means the question is not biomedical or clinical. `insufficient_evidence` means it is biomedical but the abstracts do not answer it. Both of those labels cite no PMIDs. The FAISS prompt remains `exp10`. Gemini retries at most three times on a timeout or HTTP 429, 500, or 503, with exponential backoff and jitter, and waits at least as long as `Retry-After` (capped at 60 seconds). When the retries are exhausted the call is an error and does not receive a label. The error log records the HTTP status when the SDK stored one, the exception class, the retry count, and `Retry-After` when the header was present. It does not record the request text or the API key.

`RAG_DAILY_LLM_CAP` is the cost backstop for a demo. A missing value means 200 Gemini calls per Asia/Ho_Chi_Minh day inside the process that is running. `off` disables it. The count is in memory and returns to zero when that process starts again. A question stopped by the score floor does not count. Over the cap the server says `demo đã hết lượt hôm nay` and does not call Gemini. `RAG_IP_HOURLY_CAP` defaults to 10 questions an hour for the rightmost `X-Forwarded-For` address, which is the hop a proxy appends. That counter is in memory too. A floor rejection still counts toward the hourly limit because PubMed and MedCPT ran.

The Hugging Face demo is a separate tree. `python scripts/pack_space.py` copies the app into `dist/space/`, checks that the prompt files traveled with it, and loads `live_v2` from that directory. This README stays the project README. The Space image runs live retrieval with MedCPT on CPU and does not contain the FAISS index. `/` redirects to `/ui`.

### live_v2 refusal check

One run of `gemini-3.5-flash-lite`. This checks whether the system refuses. It is not an accuracy number. Quote accuracy only from the 50k index (67.0%).

| Group | n | out_of_scope | insufficient_evidence | yes/no/maybe | errors |
|---|---:|---:|---:|---:|---:|
| Out of scope, held out | 30 | 16 | 14 | 0 | 0 |
| LLM-written medical (dev) | 30 | 0 | 9 | 21 | 0 |
| PubMedQA dev | 10 | 1 | 2 | 7 | 0 |

The 30 medical questions were written by an LLM and used as the dev set while tuning live mode. They are not copied from PubMedQA. The sample is small and the table is a single run. A known limit: 9 of those 30 came back `insufficient_evidence`, mostly because the query fell through to `fallback_or` (8 of the 9). `dev-h6`, a PubMedQA question on mortality after emergency laparotomy, was labeled `out_of_scope`.

MedCPT and the prompt see `Title. Abstract`. Year and journal are metadata, not part of that text. The passage is truncated at 512 tokens; the count is logged. With `RAG_RERANKER=medcpt` (the setting `try_live.py` uses), `score` is the MedCPT logit, and a higher logit is better. With `reranker=none`, `score` is the 1-based PubMed rank, and 1 is the first hit. Neither number is a FAISS inner product, and the 0.68 gate is not used. Each cited source includes the PMID and `https://pubmed.ncbi.nlm.nih.gov/<PMID>/`.

`NCBI_EMAIL` is required only for a live search. `NCBI_API_KEY` is optional. Both are read from the environment. Without a key the client stays at or below 3 requests per second; with a key, at or below 10. Requests time out after 10 seconds and retry on HTTP 429 and 5xx. Responses are cached in `artifacts/pubmed-live-cache/`, which is already gitignored. When `RAG_RERANKER=medcpt`, the server loads and warms MedCPT during startup so the first question does not pay the model load. On one CPU, scoring 50, 100, and 150 pairs took about 12s, 24s, and 37s, which is why `retmax` stays at 20 unless you raise it, and why it cannot exceed 50.

```powershell
$env:NCBI_EMAIL = "you@example.com"
$env:RAG_RETRIEVER = "live"
$env:RAG_RERANKER = "medcpt"
python scripts/try_live.py "Does aspirin reduce the risk of myocardial infarction?"
```

`try_live.py` calls NCBI and Gemini for that one question. Leave `NCBI_API_KEY` unset unless you have one; do not commit either value.

### Outside PubMedQA

One run of `gemini-3.5-flash-lite` on 100 BioASQ yes/no questions that do not overlap the labeled PubMedQA set (seed 20261210, 70 yes / 30 no). Parameters were left at the shipped settings. `maybe`, `insufficient_evidence`, `out_of_scope`, and `parse_fail` count as wrong. The always-yes baseline on this sample is 70%. Closed-book uses `closed_book_v1` and sees no passages. PMID hit rate is the share of questions where at least one cited PMID is in the BioASQ gold document list.

| System | Accuracy (95% CI) | Always yes | Macro-F1 | Answered | Accuracy if answered | Gold PMID hit | BoolQ cited |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1, 1,000 abstracts | 11.0% (5.0–17.0) | 70% | 0.181 | 31.0% | 35.5% | 0.0% | 3/46 |
| 50k + MedCPT | 37.0% (28.0–47.0) | 70% | 0.442 | 66.0% | 56.1% | 4.0% | 9/46 |
| live_v2 | 63.0% (54.0–72.0) | 70% | 0.728 | 67.0% | 94.0% | 41.0% | 0/46 |
| closed-book | 86.0% (79.0–92.0) | 70% | 0.860 | 92.0% | 93.5% |  |  |

Closed-book (86%) beats every retrieval system. On the questions that received a yes or no, live_v2 (94.0%) and closed-book (93.5%) are about equal, so retrieval did not make the answers more correct on this set. Retrieval adds a PubMed citation that can be checked, and live_v2 cites a BioASQ gold PMID on 41% of questions. It also abstains: 0 of 46 BoolQ questions were answered with a citation. BioASQ questions have been public since 2013 and may already sit in Gemini's training data, which can inflate the closed-book score.

live_v2 accuracy (63%) is below the always-yes baseline (70%) because the system abstains on 33% of questions and those abstentions count as wrong. Its macro-F1 is 0.728, against 0.412 for always predicting yes.

79 of 146 live queries fell back to OR. Query construction is the main bottleneck.

The comparison is 100 BioASQ questions and 46 BoolQ questions, one run, with no tuning on this set. The run made 402 Gemini calls, 1 retry, and 0 errors, in 1885 seconds on a GTX 1650. The BoolQ column counts yes, no, or maybe answers that also named a passage.

## Reproduce

Python 3.10. A Gemini API key is required only for the end-to-end commands. A GPU is optional. CI uses the CPU wheel; a local CUDA 12.6 machine can use the first torch line instead.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# CPU, including CI. For a local CUDA 12.6 GPU, use the cu126 index instead.
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,index,api,ui]"

# Key from the environment. .env is gitignored; the template has an empty value.
Copy-Item .env.example .env

python scripts/build_index.py --out-dir artifacts/pubmedqa-bge-small-v1
python -m uvicorn rag.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/ui`. The API without Gradio is `python -m pip install -e ".[dev,index,api]"`. Optional variables: `RAG_DEVICE` (`cuda` by default; set `cpu` when there is no GPU), `RAG_DAILY_LIMIT`, `RAG_MAX_PENDING` (default 4).

```powershell
python -m pytest -q

python scripts/eval_retrieval.py --artifact-dir artifacts/pubmedqa-bge-small-v1 --out-dir results/my-retrieval

# Each eval_e2e command calls Gemini for 500 held-out questions.
python scripts/eval_e2e.py --start 200 --end 700 --artifacts artifacts/pubmedqa-bge-small-v1 --reranker none --out-dir results/my-e2e-v1

python scripts/build_distractor_index.py --base-dir artifacts/pubmedqa-bge-small-v1 --out-dir artifacts/pubmedqa-bge-small-distractor-50000 --n 50000 --seed 42

python scripts/eval_e2e.py --start 200 --end 700 --artifacts artifacts/pubmedqa-bge-small-distractor-50000 --reranker none --out-dir results/my-e2e-dense-50k

python scripts/eval_e2e.py --start 200 --end 700 --artifacts artifacts/pubmedqa-bge-small-distractor-50000 --reranker medcpt --rerank-candidates 50 --out-dir results/my-e2e-medcpt-50k
```

`eval_retrieval.py` does not call Gemini. The three `eval_e2e.py` commands do. `GEMINI_API_KEY` is read from the environment.

## Offline analysis

This path does not call Gemini and does not load MedCPT unless `--score-medcpt` is passed. There is no default cache path. The directory must already contain `data/review2/recon_raw.jsonl`, `data/review3/v1_medcpt_logits.jsonl`, and `data/review3/recon_dev.jsonl`.

```powershell
python -m scripts.analysis.run --cache-dir C:\path\to\cache
```

`PUBMEDQA_ANALYSIS_CACHE` is the same directory when `--cache-dir` is omitted. The command writes `results/analysis-heldout-YYYYMMDD` and refuses to overwrite that directory if it already exists. Running the file directly (`python scripts/analysis/run.py`) is rejected.

## Limitations

1. **Each reported configuration was run once.** The spread across repeated Gemini calls was not measured, so a small difference is not enough to conclude that one configuration is better.
2. **The test split is unused.** Rows `[700, 1000)` are still held back.
3. **The v1 accuracy is a ceiling.** Retrieval over 1,000 gold abstracts is close to PubMedQA's reasoning-required setup. Quote the 50k rows for a search that can miss.
4. **"maybe" is mostly wrong** on the ceiling run (F1 0.111). The conclusion (`long_answer`) is not in the retrieved context.
5. **The dev split was reused for tuning.** Prompt and `top_k` were chosen on rows `[0, 200)`. Quote the held-out numbers.
6. **The generator is a paid API with quotas.** `RAG_DAILY_LLM_CAP` defaults to 200 Gemini calls per Asia/Ho_Chi_Minh day in the running process. The count lives in memory and a restart clears it. MedCPT stays off unless a run sets `--reranker medcpt` or `RAG_RERANKER=medcpt`.
7. **Live PubMed mode has no accuracy number.** The live_v2 table is a refusal check on 70 questions, run once. Quote accuracy only from the 50k row (67.0%).

## Layout

- `src/rag/`: `core.py`, `embedding.py`, `engine.py`, `rerank.py`, `pubmed_live.py`, `gemini.py`, `api.py`, `ui.py`, `prompts/`
- `scripts/`: index build, evaluation, `python scripts/try_live.py`, and `python -m scripts.analysis.run`
- `tests/`: pytest
- `notebooks/`: original Colab experiments

## References

- Jin, Q., Dhingra, B., Liu, Z., Cohen, W., and Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. *Proceedings of EMNLP-IJCNLP*. https://aclanthology.org/D19-1259/
- Jin, Q., Kim, W., Chen, Q., Comeau, D. C., Yeganova, L., Wilbur, W. J., and Lu, Z. (2023). MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval. *Bioinformatics*. https://doi.org/10.1093/bioinformatics/btad651
