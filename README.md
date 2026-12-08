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

`RAG_RETRIEVER=live` searches PubMed through NCBI E-utilities instead of the local FAISS index. The FAISS path, including the held-out numbers above, stays the same. This mode has **not** been evaluated for accuracy. A PubMedQA question is taken from a PubMed abstract, so a live search will almost always find that same paper. An accuracy on those questions would not measure retrieval. Quote accuracy only from the 50k distractor index.

The live path sends `esearch` (`db=pubmed`, `sort=relevance`, `retmax` 20 by default, at most 50). If PubMed reports fewer than three hits, it searches once more with stopwords removed and the remaining words joined by `OR`, still sorted by relevance. The query that supplied the ids is returned as `retrieval_query`. `efetch` reads the title, abstract, year, and journal. Articles with no abstract are dropped. If none remain, the label is `out_of_scope` and Gemini is not called.

MedCPT and the prompt see `Title. Abstract`. Year and journal are metadata, not part of that text. The passage is truncated at 512 tokens; the count is logged. With `RAG_RERANKER=medcpt` (the setting `try_live.py` uses), `score` is the MedCPT logit, and a higher logit is better. With `reranker=none`, `score` is the 1-based PubMed rank, and 1 is the first hit. Neither number is a FAISS inner product, and the 0.68 gate is not used. Each cited source includes the PMID and `https://pubmed.ncbi.nlm.nih.gov/<PMID>/`.

`NCBI_EMAIL` is required only for a live search. `NCBI_API_KEY` is optional. Both are read from the environment. Without a key the client stays at or below 3 requests per second; with a key, at or below 10. Requests time out after 10 seconds and retry on HTTP 429 and 5xx. Responses are cached in `artifacts/pubmed-live-cache/`, which is already gitignored. When `RAG_RERANKER=medcpt`, the server loads and warms MedCPT during startup so the first question does not pay the model load. On one CPU, scoring 50, 100, and 150 pairs took about 12s, 24s, and 37s, which is why `retmax` stays at 20 unless you raise it, and why it cannot exceed 50.

```powershell
$env:NCBI_EMAIL = "you@example.com"
$env:RAG_RETRIEVER = "live"
$env:RAG_RERANKER = "medcpt"
python scripts/try_live.py "Does aspirin reduce the risk of myocardial infarction?"
```

`try_live.py` calls NCBI and Gemini for that one question. Leave `NCBI_API_KEY` unset unless you have one; do not commit either value.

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
6. **The generator is a paid API with quotas.** The demo is a local server, not a public deployment. MedCPT stays off unless a run sets `--reranker medcpt` or `RAG_RERANKER=medcpt`.
7. **Live PubMed mode has no accuracy number.** It is a search demo. The evaluated comparison is the 50k table above.

## Layout

- `src/rag/`: `core.py`, `embedding.py`, `engine.py`, `rerank.py`, `pubmed_live.py`, `gemini.py`, `api.py`, `ui.py`, `prompts/`
- `scripts/`: index build, evaluation, `python scripts/try_live.py`, and `python -m scripts.analysis.run`
- `tests/`: pytest
- `notebooks/`: original Colab experiments

## References

- Jin, Q., Dhingra, B., Liu, Z., Cohen, W., and Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. *Proceedings of EMNLP-IJCNLP*. https://aclanthology.org/D19-1259/
- Jin, Q., Kim, W., Chen, Q., Comeau, D. C., Yeganova, L., Wilbur, W. J., and Lu, Z. (2023). MedCPT: Contrastive Pre-trained Transformers with large-scale PubMed search logs for zero-shot biomedical information retrieval. *Bioinformatics*. https://doi.org/10.1093/bioinformatics/btad651
