# Question routing (Issues #6, #18 and #23)

[Quick start](../README.md) · [Documentation index](../../README.md#documentation)

Classical routers predict a question's scope (`simple`, `multi_source` or `corpus_wide`) and return a `RouterResult`. The label describes the scope of evidence needed for a complete answer, not which research strategy is best or how difficult a question is. A `simple` question is answered by one filing/section; `multi_source` needs multiple named sources or sections; `corpus_wide` leaves the relevant filers open and requires searching across the collection.

## Components and model architecture

| File | Purpose |
| --- | --- |
| `Code/src/evidenceroute/routing/baselines.py` | scikit-learn pipelines, `BaselineRouter` and CSV split loader |
| `Code/scripts/make_splits.py` | Assigns train/eval groups by `template_id` within each scope, using seed 42 by default |
| `Code/scripts/train_routers.py` | Trains both classifiers, evaluates the supplied eval split and writes metrics and confusion matrices |
| `Code/tests/test_routing_baselines.py` | Offline schema, confidence-range, determinism and invalid-model tests |
| `Code/src/evidenceroute/routing/transformer.py` | `TransformerConfig` and `TransformerRouter` (fine-tuned DistilBERT, same interface as `BaselineRouter`) |
| `Code/scripts/train_transformer_router.py` | Trains DistilBERT (3 seeds) and both baselines on the routing dataset and compares them |
| `Code/scripts/explain_router.py` | Integrated Gradients for the trained DistilBERT routers |
| `Code/tests/test_routing_transformer.py` | Offline tests with a tiny random DistilBERT, plus routing dataset and leakage checks |

Both classifiers use `TfidfVectorizer(lowercase=True, ngram_range=(1, 2))`: words and two-word phrases become features. The `logreg` pipeline uses `LogisticRegression(max_iter=1000, random_state=seed)`. The `naive_bayes` pipeline uses `MultinomialNB(alpha=1.0)`, with add-one smoothing. `BaselineRouter.fit(questions, scopes)` trains the pipeline; `predict` and `predict_many` select the class with the highest `predict_proba` value and return its probability as `RouterResult.confidence`.

These are classical baselines. Their confidence is the classifier's probability, not a guarantee of answer correctness, and the scope prediction alone does not prove which downstream strategy will deliver the best quality for its cost.

## Training data and procedure

Supply a reviewed annotation CSV for the canonical corpus. Training reads `question`, `scope` and `split` (`train` or `eval`); split assignment additionally needs `template_id`. The reviewed full-corpus annotation set is `data/benchmark/questions.csv` (Issue #18); its `split` column is the router split and matches `router_split`. Results from that set are in `Code/results/routing_full/` (see below).

```bash
# Assign splits only when annotations are added or changed; this rewrites the CSV.
python Code/scripts/make_splits.py --questions /path/to/annotations.csv --eval-fraction 0.25 --seed 42

# Fit both classifiers and evaluate the explicit eval split.
PYTHONPATH=Code/src python Code/scripts/train_routers.py --questions /path/to/annotations.csv --out-dir /path/to/results --seed 42

# Test the router implementations without external data or model downloads.
PYTHONPATH=Code/src python -m pytest Code/tests/test_routing_baselines.py -q
```

`make_splits.py` sorts and shuffles templates deterministically within each scope, then assigns whole template groups to eval until the target fraction is reached. Group sizes can make the realized fraction differ from 25%. Keep a template's scope consistent and verify that no template appears in both splits, so a classifier is never evaluated on a rewording of a training question. Fit features and classifiers on the training split only; reserve eval questions for reporting.

`train_routers.py` writes `metrics.json`, `confusion_logreg.csv` and `confusion_naive_bayes.csv` to the requested output directory. The report records the annotation path, seed, train/eval counts and model configurations, plus accuracy, macro F1, per-class precision, recall, F1 and support, and latency (`train_seconds` and `inference_ms_per_question`, measured with `time.perf_counter`; these vary by machine and run, unlike the accuracy metrics). Confusion-matrix rows are true labels and columns are predictions in the order `simple`, `multi_source`, `corpus_wide`.

Review wording for shortcuts such as associating every corpus-wide question with "which companies" or "in the collection". Keep scope and answerability separate: a question can have an identifiable scope while lacking supporting evidence. An absence claim must be checked against the full canonical corpus before it is used as an abstention label.

## Full-corpus results (Issue #18)

Trained on the 44 `train` questions and evaluated on the 21 `eval` questions of `data/benchmark/questions.csv` (seed 42, settings as above, no tuning).

```bash
PYTHONPATH=Code/src python Code/scripts/train_routers.py --questions data/benchmark/questions.csv --out-dir Code/results/routing_full --seed 42
```

| Model | Accuracy | Macro F1 | Training | Inference |
| --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.857 (18/21) | 0.859 | about 0.004 s | about 0.02 ms per question |
| TF-IDF + Multinomial Naive Bayes | 0.762 (16/21) | 0.760 | about 0.002 s | about 0.02 ms per question |

Per-class precision / recall (support):

| Scope | Logistic Regression | Naive Bayes |
| --- | --- | --- |
| simple | 0.89 / 0.89 (9) | 0.88 / 0.78 (9) |
| multi_source | 0.75 / 0.86 (7) | 0.60 / 0.86 (7) |
| corpus_wide | 1.00 / 0.80 (5) | 1.00 / 0.60 (5) |

Logistic Regression confusion matrix (rows are true labels):

| True / Predicted | simple | multi_source | corpus_wide |
| --- | --- | --- | --- |
| simple | 8 | 1 | 0 |
| multi_source | 1 | 6 | 0 |
| corpus_wide | 0 | 1 | 4 |

Error analysis:

- Corpus-wide questions without "companies" or "collection" are the main failure. "Does anyone in these filings describe a manufacturing relationship with UMC" was predicted `multi_source` by both models, and "Who buys wafers from GLOBALFOUNDRIES?" by Naive Bayes. Both held-out corpus-wide questions that use "companies" or "collection" were classified correctly, which supports the shortcut concern above.
- Lexical cues mislead in both directions: a one-filing question about Microsoft's headcount "split between the U.S. and other countries" was predicted `multi_source`, and "How do Caterpillar and Deere describe..." (no "compare") was predicted `simple`.
- Confidence on the errors is about 0.4, close to the 1/3 baseline for three classes.

With 21 evaluation questions, one question is about five accuracy points, so the gap between the two models is not statistically meaningful. These are baselines for the planned larger routing dataset and fine-tuned transformer router.


## Transformer router (Issue #23)

A fine-tuned `distilbert-base-uncased` classifier with the same `fit`, `predict` and `predict_many` interface as `BaselineRouter`, returning `RouterResult` with the softmax probability as confidence. Settings: max 64 tokens, learning rate 2e-5, batch size 16, AdamW, up to 5 epochs, seeds 42, 43 and 44, trained on Apple MPS (about 12 to 18 s per seed). `torch` and `transformers` are imported only when a `TransformerRouter` is created.

### Routing dataset

`data/routing/questions.csv` has 399 generated questions (simple 126, multi_source 147, corpus_wide 126) from 57 reviewed templates filled with the 25 companies, fiscal years 2022 to 2024, topics and sectors. Labels come from the templates, which were reviewed one by one, so every filled question inherits its template's label. Several templates deliberately contain words the TF-IDF baselines associate with another scope (simple questions with "and", "which", "who" or "list"; multi-source questions with "which" or "who"; corpus-wide questions without "companies").

Labeling rules used in addition to the benchmark guidelines in `evaluation.md`:

- Two explicit fiscal years are `multi_source`; a "prior year" comparison stated inside one filing is `simple`.
- One company with no fiscal year (for example "What does Visa say about competitive risks?") is `multi_source`, because it spans all three of the company's filings.
- In multi-year templates the earlier year comes first, and "after {year}" never uses the last corpus year.

`make_splits.py --eval-fraction 0.25 --seed 42` splits by template: 287 train and 112 test questions, with no template in both. No generated question matches a benchmark question after normalization (lowercase, punctuation removed), and the highest TF-IDF cosine similarity to any benchmark question is 0.38. Some generated questions are grammatically awkward (for example "Is competitive risks discussed..."); labels are unaffected. The generator script is not committed; the CSV is the record.

### Data roles

| Set | Size | Used for |
| --- | --- | --- |
| Routing train | 287 | Training all models |
| Routing test | 112 | Clean result on unseen templates |
| Benchmark dev | 44 | DistilBERT epoch selection only; never reported as a result |
| Benchmark heldout | 21 | Clean final comparison with #18 |

Baselines keep their fixed #6/#18 settings with no tuning. DistilBERT's only tuned setting is the epoch count.

```bash
pip install -r Code/requirements.txt
PYTHONPATH=Code/src python Code/scripts/train_transformer_router.py            # main run
PYTHONPATH=Code/src python Code/scripts/train_transformer_router.py --add-dev  # follow-up
PYTHONPATH=Code/src python Code/scripts/explain_router.py                      # Integrated Gradients
PYTHONPATH=Code/src python -m pytest Code/tests/test_routing_transformer.py -q
```

Results are written to `Code/results/routing_transformer/` and `Code/results/routing_transformer_plus_dev/`. Trained models go to `data/models/` (ignored by Git). Latency and MPS training are not bit-for-bit reproducible across machines.

### Main result (routing train only)

| Model | Routing test accuracy | Routing test ECE | Heldout errors |
| --- | --- | --- | --- |
| LogReg | 0.723 | 0.223 | 7/21 |
| Naive Bayes | 0.643 | 0.151 | 8/21 |
| DistilBERT (3 seeds) | 0.768 ± 0.056 | 0.056 / 0.111 / 0.184 | 6/21, 5/21, 7/21 |
| LogReg trained on the 44 dev questions (#18) | | | 3/21 |

Best epochs per seed: 4, 5, 4. On the routing test, DistilBERT and LogReg are comparable within seed variance (DistilBERT ranges 0.705 to 0.812). On heldout, every model trained on generated questions is worse in this test (n=21) than LogReg trained on the 44 real dev questions. All DistilBERT seeds route the 5 heldout corpus-wide questions correctly; most errors are multi-source questions phrased with "each" or "at NVIDIA and at AMD" that are predicted `simple`. Inference takes about 2 ms per question for DistilBERT and 0.02 ms for the baselines.

### Follow-up (routing train + dev)

Decided after seeing the main result: all models also train on the 44 dev questions (331 total), so DistilBERT trains for a fixed 5 epochs with no selection set. The success bar was committed before running: mean heldout errors at or below 3/21.

| Model | Routing test accuracy | Heldout errors |
| --- | --- | --- |
| LogReg | 0.705 | 5/21 |
| Naive Bayes | 0.652 | 6/21 |
| DistilBERT (3 seeds) | 0.765 ± 0.081 | 4/21, 2/21, 4/21 (mean 3.33) |

The bar was not met. Adding the generated questions to the 44 real ones made LogReg worse on heldout (3/21 to 5/21). After this run all models were frozen; no further training, template or setting changes were made.

### Integrated Gradients

`explain_router.py` runs captum `LayerIntegratedGradients` on the word-embedding layer of the three main-run models (50 steps). The baseline keeps `[CLS]` and `[SEP]`, replaces every other token with `[PAD]`, and uses the input's attention mask. Word-piece scores are summed into words, then divided by the question's total absolute attribution (signs kept). Questions analyzed: routing test and dev toward each of the three scopes; on heldout, only each seed's own main-run errors, explained with that seed's model. DistilBERT and LogReg are compared by sign and rank only, because an attribution is per question while a LogReg weight is fixed per word. The cue words "each" and the heldout selection were chosen after seeing results. Output: `Code/results/routing_transformer/attributions.json`.

- Corpus-wide cue words still drive predictions in both models. Toward `corpus_wide`, "which", "any", "companies" and "filings" rank 5, 2, 8 and 22 of 135 words for DistilBERT and 1, 10, 8 and 3 of 216 for LogReg. Correct corpus-wide predictions on heldout therefore do not show that the cue dependence is gone. "Which" is also the top word sending the simple question q013 ("Into which segments has Amazon organized its operations?") to `corpus_wide` in all three seeds.
- "And" pushes DistilBERT toward `multi_source` and away from `simple`, while LogReg pushes it toward both `simple` and `multi_source`.
- DistilBERT learned a template artifact: the five words pushing most toward `simple` are year tokens (fy2024, fy2023, 2023, 2022, 2024), because every simple template contains exactly one year. "fy2024" is the largest push toward `simple` in the misrouted multi-source questions q030 and q031 for seeds 43 and 44.
- "Each" pushes toward `corpus_wide` (rank 27), not `multi_source`, which matches q039 and q040 being predicted `corpus_wide` by seeds 43 and 44.
- Other template phrasing also carries weight ("summarize", "similar", "vs", "track").

Limits: 6.7% of 1,440 explanations exceed a relative convergence delta of 0.05 (median 0.007); seeds share 0.65 of their top-5 words per question on average; "these", "who", "compare" and "across" are too rare in the analyzed questions to interpret.

### Limitations and next steps

Template-generated training data transferred poorly to the real benchmark questions, and DistilBERT replaced some lexical shortcuts with template-specific ones. Heldout has only 21 questions, so one question changes accuracy by about 5 points. A larger set of real, varied routing questions is the most likely improvement; it is left as future work because the models are frozen after the follow-up.
