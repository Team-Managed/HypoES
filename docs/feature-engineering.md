# Feature Engineering (QEP for BM25 / Block-Max MaxScore)

Implementation: [experiments/qep/features.py](../experiments/qep/features.py)

> **Core rule:** Zero query execution is performed during feature extraction. Every feature is computed offline from tokenized corpus statistics and index configuration metadata.

---

## 1. Offline Corpus & Term Statistics

Built once per dataset by `CorpusIndexStats.from_documents(...)` using a lowercase alphanumeric tokenizer (`[A-Za-z0-9]+`) and standard Lucene BM25 defaults (`k1 = 1.2`, `b = 0.75`, `EPS = 1e-9`).

For each term $t$ in the corpus with posting list `[(doc_id, tf, doc_len), ...]`:

| Stat | Formula | Meaning |
| :--- | :--- | :--- |
| `df` | `len(postings[t])` | Number of documents containing term $t$ |
| `idf` | $\log\left(1 + \frac{N - df + 0.5}{df + 0.5}\right)$ | Lucene BM25 inverse document frequency |
| `bm25(t, d)` | $\text{idf} \cdot \frac{tf \cdot (k_1 + 1)}{tf + k_1 \cdot \left(1 - b + b \cdot \frac{dl}{\text{avgdl}}\right)}$ | Per-document BM25 contribution |
| `max_score` | $\max_{d} \text{bm25}(t, d)$ | Upper-bound contribution of term $t$ |
| `score_var` | $\text{Var}_{d}\bigl(\text{bm25}(t, d)\bigr)$ | Score dispersion across matching documents (`0.0` if `df <= 1`) |
| `topk_doc_ids` | Top-10 `doc_id`s by `bm25(t, d)` | High-impact documents for term $t$ |

---

## 2. Nested Feature Sets (Ablation Study)

### Set A — `df_only` (5 features, sanity baseline)

| Feature | Definition | Why it matters |
| :--- | :--- | :--- |
| `query_len` | Number of tokens in the query | Number of posting lists to traverse/merge |
| `sum_df` | $\sum df_i$ | Total posting entries across query terms |
| `max_df` | $\max df_i$ | Largest single posting list |
| `min_df` | $\min df_i$ | Most selective term |
| `df_ratio_max_min` | `max_df / (min_df + EPS)` *(edge cases below)* | Skew between common and rare terms |

### Set B — `tonellotto_2011` (10 features, Set A + 5)

Adapted from Tonellotto, Macdonald & Ounis (2011), *Query Efficiency Prediction for Dynamic Pruning*:

| Feature | Definition | Why it matters |
| :--- | :--- | :--- |
| `sum_max_score` | $\sum \text{max\_score}_i$ | Combined upper-bound score ceiling |
| `max_term_max_score` | $\max \text{max\_score}_i$ | Strongest single term driving top-$k$ threshold |
| `min_term_max_score` | $\min \text{max\_score}_i$ | Weakest term contribution |
| `mean_score_var` | $\text{mean}(\text{score\_var}_i)$ | How peaked vs. uniform each term's scores are |
| `mean_topk_overlap` | Mean pairwise Jaccard of terms' `topk_doc_ids` | Whether terms surface the same top documents |

### Set C — `tonellotto_plus_flatness` (19 features, Set B + 9)

Adds **score-flatness features** (targeting slow block-max MaxScore pruning tails) plus **index configuration flags**:

| Feature | Definition | Why it matters |
| :--- | :--- | :--- |
| `max_score_cv` | $\sigma(\text{max\_score}) / (\mu(\text{max\_score}) + \text{EPS})$ | Low CV = flat term scores = slow threshold climb = weak pruning |
| `top1_top2_ratio` | $s_{(1)} / (s_{(2)} + \text{EPS})$ | Ratio between the strongest and second-strongest query term |
| `max_score_range_norm` | $(\max s - \min s) / (\sum s + \text{EPS})$ | Normalized spread of term upper bounds |
| `doc_values_enabled` | `1.0` if `doc_values=True` else `0.0` | Drives sort/aggregation execution path |
| `norms_enabled` | `1.0` if `norms=True` else `0.0` | Controls BM25 length-normalization storage & scoring |
| `index_options_ord` | `docs=0`, `freqs=1`, `positions=2` | Reflects inverted-index stream depth |
| `num_segments` | `max(num_segments, 0)` | Per-segment traversal overhead |
| `top_k` | `max(top_k, 0)` | Larger $k$ loosens the pruning threshold |
| `log_cardinality` | $\log(1 + \max(\text{cardinality}, 0))$ | Scales field-cardinality cost smoothly |

---

## 3. Edge-Case Handling & Validation

Every returned feature dict passes `_sanitize_features(...)`, which raises `ValueError` on any non-finite value (`NaN`, `inf`).

| Edge Case | Behavior |
| :--- | :--- |
| **Empty query (0 tokens)** | All Set A/B counts and flatness features return `0.0` |
| **Out-of-vocabulary (OOV) term** | Returns zeroed `TermStats(df=0, idf=0.0, max_score=0.0, score_var=0.0, topk_doc_ids=∅)` |
| **1-term query** | `max_score_cv = 0.0`, `top1_top2_ratio = 1.0`, `max_score_range_norm = 0.0`, `mean_topk_overlap = 0.0` |
| **All terms have identical `max_score`** | `max_score_cv = 0.0`, `max_score_range_norm = 0.0`, `top1_top2_ratio = 1.0` (`0.0` if all scores are `0.0`) |
| **`max_df == 0` and `min_df == 0`** | `df_ratio_max_min = 0.0` |
| **`max_df == min_df` (> 0)** | `df_ratio_max_min = 1.0` |

---

## 4. Important Research Caveat

Tonellotto, Macdonald & Ounis (2011) validated their predictor correlations against **WAND** dynamic pruning. Modern Elasticsearch 9.x / Lucene uses **block-max MaxScore**. Feature Set **A → B → C** is explicitly designed as an **ablation test** to measure—not assume—whether each group improves `log1p(p50_ms)` and `log1p(p95_ms)` prediction on real Lucene execution.
