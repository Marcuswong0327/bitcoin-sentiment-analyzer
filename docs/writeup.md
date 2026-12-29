# Full production run: verified results write-up (for Canva deck DAHY_-kGy_o)

Student: Wong Shi Quan (24004617), Universiti Malaya · Supervisor: Prof. Ts. Dr. Vimala a/p Balakrishnan
Project: Parallel Hybrid Neural Network (Conv1D + LSTM + GRU) for Bitcoin Sentiment Analysis | Twitter/X Data
Prepared: Fri 11 Dec 2026, ~18:30 MYT. Source: Drive `bitcoin_sentiment/results_v2_full` (tables, figures) and `models_v2_full/config_full.json`, downloaded read-only.
Local copies: `/workspace/fyp/full_run/tables/` (34 files), `/workspace/fyp/full_run/figures/` (14 PNG), `/workspace/fyp/full_run/models/config_full.json`.
Pipeline code checked for definitions: `/workspace/fyp/run/fyp_full_pipeline.py`.

Conventions: numbers are copied from the Drive tables. Where a table gives more decimals, values are rounded to 4 d.p. as in `tbl_model_benchmark_pretty.csv`. Anything I calculated myself is marked "(derived)".
Framing (approved by the user): the Parallel Hybrid is **competitive, not superior**.

---------------------------------------------------------------------------------------------------
## 0. Headline
- Full data: **1,000,025 raw rows → 671,304 cleaned, de-duplicated tweets**. Stratified split 70/10/20: **469,912 / 67,131 / 134,261**.
- VADER labels: Positive 355,940 (53.0%), Neutral 200,850 (29.9%), Negative 114,514 (17.1%). Agreement with the dataset's own binary sentiment: **Cohen's κ = 0.425** (moderate).
- Every deep-learning model reaches about 0.90 accuracy and 0.885–0.894 macro-F1. The classical models reach 0.63–0.67 accuracy and 0.57–0.63 macro-F1.
- **Parallel Hybrid (5-seed mean): Accuracy 0.9039 ± 0.0016, Macro-F1 0.8872 ± 0.0017, Precision 0.8757 ± 0.0022, Recall 0.9029 ± 0.0007, ROC-AUC 0.9691 ± 0.0004, PR-AUC 0.9343 ± 0.0013.**
- Paired bootstrap: the hybrid is significantly better than LR, linear SVM, RF and Conv1D. It is significantly worse than both ensembles, Bi-LSTM+Conv1D and LSTM, by small margins (0.16–0.42 macro-F1 points). It ties GRU and the random-init hybrid.
- Metadata: univariate MI is similar to that of the best text terms. Even so, adding metadata does not help (ablation Δ −0.0010 mean over seeds; bootstrap −0.0015, p ≈ 0). Shuffling the whole text block drops macro-F1 by 0.553, while shuffling any metadata feature changes it by ≤ 0.00015.

---------------------------------------------------------------------------------------------------
## 1. Dataset, data quality, preprocessing
| Step (tbl_preprocessing_log.csv) | Rows |
|---|---|
| Raw rows in file | 1,000,025 |
| After malformed-row removal | 999,991 |
| Keep tweets with ≥ 3 words | 976,139 |
| Remove duplicate cleaned tweets | **671,304** |

tbl_raw_overview.csv: malformed rows dropped 34 · duplicate raw text 17,132 · duplicate cleanText 230,535.
Data quality (tbl_data_quality.csv, raw file): user_location missing 463,364 (46.34%); user_description 110,775 (11.08%); source 3,359 (0.34%); user_name 20; date 6; text 4; cleanText 10; Polarity Score 9; sentiment 11; all other columns 0.
Cleaning (code): lowercase, remove URLs/mentions, strip '#', keep letters only, drop English stop-words except no/not/nor/against, WordNet lemmatisation, drop 1-character tokens.
Top hashtags (tbl_top_hashtags.csv, from a 100k-tweet sample of the raw file): bitcoin 82,324 · btc 40,111 · crypto 21,704 · cryptocurrency 15,383 · ethereum 10,577 · eth 9,969 · bnb 8,309 · bsc 7,857 · binance 7,696 · airdrop 7,608 · blockchain 7,583 · dogecoin 5,362 · defi 5,065 · doge 4,747 · airdrops 4,408.

EDA figures (viewed):
- `figures/fig_eda_tweet_length.png`: words per tweet (raw). The mode is about 15–20 words, with a tail to 60.
- `figures/fig_eda_metadata.png`: log1p(followers/friends/favourites) are roughly bell-shaped, with spikes at 0 (accounts with no followers, friends or favourites).
- `figures/fig_eda_hashtags.png`: "#bitcoin" and "#btc" dominate.
- `figures/fig_eda_timeline.png`: tweets per day, Feb–Aug 2021. There are long near-zero gaps (Mar–Jun) and spikes up to about 53k/day in late June, July and August, so collection was uneven.

## 2. Labelling and split
Labels come from VADER compound scores on the raw text (URLs and mentions removed): Positive ≥ 0.05, Negative ≤ −0.05, otherwise Neutral (code, lines 186–187).
| Label (tbl_label_distribution.csv) | Count | % |
|---|---|---|
| Negative | 114,514 | 17.1 |
| Neutral | 200,850 | 29.9 |
| Positive | 355,940 | 53.0 |
| Total | 671,304 | 100 |

Figure: `figures/fig_label_distribution.png` (matches the table).

**Cohen's κ (tbl_label_agreement.csv) = 0.4250.** The metric is "Cohen's kappa (VADER Positive vs dataset binary sentiment)": VADER-Positive vs not, compared with the dataset's binary `sentiment` column (1 = positive).
Crosstab (tbl_label_crosstab.csv; 671,299 rows, because 5 rows have no `sentiment` value):
| VADER label | sentiment 0 | sentiment 1 | share with sentiment = 1 |
|---|---|---|---|
| Negative | 82,378 | 32,134 | 28.1% (derived) |
| Neutral | 155,757 | 45,092 | 22.5% (derived) |
| Positive | 116,413 | 239,525 | 67.3% (derived) |
Raw agreement (derived): 477,660 / 671,299 = **71.2%**. Interpretation: moderate agreement (Landis & Koch 0.41–0.60).

Split (tbl_split.csv), stratified:
| Split | Rows | Neg % | Neu % | Pos % |
|---|---|---|---|---|
| Train 70% | 469,912 | 17.1 | 29.9 | 53.0 |
| Validation 10% | 67,131 | 17.1 | 29.9 | 53.0 |
| Test 20% | 134,261 | 17.1 | 29.9 | 53.0 |
Check (derived): 469,912 + 67,131 + 134,261 = 671,304 ✓. Class weights are balanced (code).

## 3. Word2Vec
tbl_word2vec.csv: trained on the **training split only** (469,912 tweets) · Word2Vec vocabulary (min_count 3) 44,298 · model vocabulary incl. PAD/UNK 50,000 · vocabulary covered by Word2Vec 44,298 (**88.6%** of the 49,998 word slots, derived) · MAXLEN 27 (95th percentile of train length) · vector size 100 · window 5 · 5 epochs · training time 21.3 s.
The Word2Vec vectors initialise the trainable embedding of every DL model, and the embedding is fine-tuned. Words without a vector get N(0, 0.05). The classical models use the mean Word2Vec vector plus the 5 metadata features.
Nearest neighbours (tbl_word2vec_neighbours.csv): moon → moooon, rocket, parabolic, roobee, mar · dump → pump, dumping, dumped, pumped, nuke · bullish → bearish, reversal, cautious, bullishness, upward · scam → scammer, beware, fraud, ponzi, rugpull · hodl → hodling, buythedip, diamondhands, btfd, ing.
Word2Vec vs random initialisation (hybrid): Word2Vec 0.8872 ± 0.0017 vs random 0.8872 ± 0.0027 macro-F1. Bootstrap difference −0.0004, 95% CI [−0.0014, 0.0006], p = 0.404, **not significant**. So Word2Vec was implemented and used, but it gives no measurable gain over random initialisation on this data.

## 4. Mutual information (RO1)
Method (code): `mutual_info_classif` on the first 100,000 training rows. Text uses binary presence of the top 3,000 unigrams/bigrams (min_df 10). Metadata is continuous.
Metadata MI (tbl_mutual_information.csv): user_followers **0.0367** · user_favourites 0.0359 · user_friends 0.0274 · n_hashtags 0.0162 · user_verified 0.0045.
Top text n-grams (tbl_mi_text_terms.csv): project **0.0363** · airdrop 0.0235 · good 0.0233 · great 0.0199 · best 0.0141 · like 0.0131 · bsc 0.0130 · join 0.0098 · no 0.0098 · free 0.0090 · team 0.0089 · good project 0.0087 · hope 0.0086 · opportunity 0.0082 · thanks 0.0077 · … "not" does not appear in the top 50.
tbl_mi_summary.csv: best metadata feature user_followers 0.0367 vs best text n-gram "project" 0.0363. **They are essentially equal; the best metadata feature is marginally higher.**
Figure: `figures/fig_mutual_information.png` (both panels on the same 0–0.037 scale; matches the tables).
Note: the old dev chart showed "bitcoin 0.81". That was the TF-IDF bug. The corrected full-run MI is much lower and comparable across feature types, because binary presence of very common topic words such as bitcoin/btc carries little information about sentiment.

## 5. Tuning and training setup
Search grid (code): {units 64/128} × {dropout 0.3 + lr 0.001, dropout 0.5 + lr 0.0005}, 4 trials per DL model, selected by validation macro-F1.
| Model | Best params | Best validation macro-F1 (tuning) |
|---|---|---|
| Conv1D | units 128, dropout 0.3, lr 0.001 | 0.8833 |
| LSTM | units 128, dropout 0.3, lr 0.001 | 0.8843 |
| GRU | units 128, dropout 0.3, lr 0.001 | 0.8897 |
| Bi-LSTM + Conv1D | units 128, dropout 0.3, lr 0.001 | 0.8935 |
| Parallel Hybrid | units 128, dropout 0.3, lr 0.001 | 0.8884 |
| Logistic Regression | C = 10 | 0.5964 (3-fold CV on 30k) |
| Linear SVM | C = 1 | 0.5655 (3-fold CV on 30k) |
| Random Forest | max_depth 20, min_samples_leaf 10 | 0.5919 (3-fold CV on 30k) |
Sources: best_params.json, tbl_hyperparameters.csv, tbl_dl_tuning_trials_*.csv. Every DL model chose the same configuration.
Training: max 8 epochs, early stopping on val_loss (patience 2, restore best weights), batch 512, Adam, sparse categorical cross-entropy, class weights. Seeds [42, 7, 123, 2024, 31]. Epochs run (tbl_all_runs): Conv1D 6–8, LSTM 4–6, GRU 4–5, Bi-LSTM+Conv1D 4, Hybrid 4–5.
Parameters: Conv1D 5,039,059 · LSTM 5,117,779 · GRU 5,088,851 · Bi-LSTM+Conv1D 5,333,459 · Hybrid **5,245,395**.
Architecture (code `make_model`): token ids (27) → Embedding 50,000 × 100 (Word2Vec-initialised, trainable) → three parallel branches: Conv1D(128, kernel 3, ReLU) + GlobalMaxPooling ‖ LSTM(128) ‖ GRU(128) → concatenate (384) ⊕ metadata branch (5 → Dense 16 ReLU) → Dropout 0.3 → Dense 3 softmax.
Ensembles: per-seed soft voting (mean of predicted probabilities). One ensemble uses Conv1D+LSTM+GRU, the other all 5 DL models (which include the hybrid and Bi-LSTM+Conv1D).
Classical models: each seed fits on a random subsample of **250,000 of the 469,912 training tweets** (CLASSICAL_CAP, code line 337). They are class-balanced.

## 6. Benchmark (test set, mean ± SD over 5 seeds)
Source: tbl_model_benchmark_pretty.csv / tbl_model_benchmark_mean_sd.csv. Sorted by macro-F1.
| Model | Accuracy | Macro-F1 | Precision | Recall | ROC-AUC | PR-AUC | Train time (s) |
|---|---|---|---|---|---|---|---|
| Ensemble: all 5 DL models (soft vote) | 0.9097 ± 0.0008 | **0.8936 ± 0.0009** | 0.8828 ± 0.0012 | 0.9076 ± 0.0003 | **0.9717 ± 0.0003** | 0.9393 ± 0.0007 | – |
| Ensemble: Conv1D+LSTM+GRU (soft vote) | 0.9088 ± 0.0006 | 0.8926 ± 0.0007 | 0.8818 ± 0.0009 | 0.9066 ± 0.0004 | 0.9711 ± 0.0002 | 0.9377 ± 0.0007 | – |
| Bi-LSTM + Conv1D | 0.9084 ± 0.0029 | 0.8920 ± 0.0030 | 0.8821 ± 0.0045 | 0.9046 ± 0.0004 | 0.9705 ± 0.0002 | 0.9361 ± 0.0004 | 88.9 |
| LSTM | 0.9047 ± 0.0019 | 0.8880 ± 0.0020 | 0.8770 ± 0.0027 | 0.9028 ± 0.0009 | 0.9689 ± 0.0004 | 0.9335 ± 0.0010 | 52.8 |
| GRU | 0.9046 ± 0.0026 | 0.8878 ± 0.0028 | 0.8766 ± 0.0035 | 0.9030 ± 0.0014 | 0.9690 ± 0.0004 | 0.9335 ± 0.0010 | 44.2 |
| **Parallel Hybrid NN (proposed)** | **0.9039 ± 0.0016** | **0.8872 ± 0.0017** | **0.8757 ± 0.0022** | **0.9029 ± 0.0007** | **0.9691 ± 0.0004** | **0.9343 ± 0.0013** | 82.8 |
| Parallel Hybrid NN [random init] | 0.9037 ± 0.0025 | 0.8872 ± 0.0027 | 0.8753 ± 0.0034 | 0.9038 ± 0.0012 | 0.9690 ± 0.0006 | 0.9341 ± 0.0005 | 72.5 |
| Conv1D | 0.9017 ± 0.0017 | 0.8846 ± 0.0018 | 0.8743 ± 0.0024 | 0.8980 ± 0.0014 | 0.9664 ± 0.0005 | 0.9273 ± 0.0007 | 45.3 |
| Random Forest | 0.6670 ± 0.0003 | 0.6320 ± 0.0005 | 0.6262 ± 0.0004 | 0.6495 ± 0.0007 | 0.8343 ± 0.0003 | 0.6904 ± 0.0004 | 154.2 |
| Linear SVM | 0.6650 ± 0.0004 | 0.5726 ± 0.0003 | 0.6166 ± 0.0006 | 0.5633 ± 0.0004 | 0.8156 ± 0.0001 | 0.6493 ± 0.0002 | 66.3 |
| Logistic Regression | 0.6334 ± 0.0004 | 0.6039 ± 0.0004 | 0.6041 ± 0.0003 | 0.6313 ± 0.0003 | 0.8137 ± 0.0001 | 0.6480 ± 0.0001 | 12.7 |

⚠ **Do not use the "Text-Only (Parallel Hybrid)" row of the benchmark tables.** It shows n_seeds = 4 (0.9052 ± 0.0034 accuracy, 0.8886 ± 0.0037 macro-F1). The benchmark summary was written (17:17 MYT) before the 5th text-only seed finished (17:32 MYT). The 5-seed value in tbl_ablation_study.csv is **0.9048 ± 0.0031 accuracy, 0.8882 ± 0.0033 macro-F1**. The pretty table also lists Metadata-Only (0.3799 ± 0.0056 / 0.3655 ± 0.0047), which is fine to use.
Cross-check: every other benchmark mean and SD equals the mean and SD of the per-seed rows in tbl_all_runs.csv (checked programmatically; no other mismatches). All 17 model entries have 5 seeds each.
Hybrid rank by macro-F1 (derived): 6th of the 10 main benchmark models (behind both ensembles, Bi-LSTM+Conv1D, LSTM and GRU); 4th of the 5 single DL models.
Figure: `figures/fig_model_benchmark_errorbars.png`. It shows the 10 main models, labels rounded to 3 d.p. (hybrid 0.887 / 0.969), and matches the table.

Seed-averaged-probability metrics (tbl_seed_averaged_probability_metrics.csv). These average the 5 seeds' probabilities per tweet before scoring, so they are slightly higher than the per-seed means:
| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Bi-LSTM + Conv1D | 0.9122 | 0.8963 | 0.9724 |
| Ensemble: all 5 DL | 0.9118 | 0.8960 | 0.9726 |
| Ensemble: Conv1D+LSTM+GRU | 0.9111 | 0.8952 | 0.9721 |
| LSTM | 0.9097 | 0.8937 | 0.9714 |
| Text-Only (Parallel Hybrid) | 0.9096 | 0.8935 | 0.9714 |
| GRU | 0.9088 | 0.8925 | 0.9710 |
| Hybrid [random init] | 0.9083 | 0.8924 | 0.9713 |
| **Hybrid (proposed)** | **0.9083** | **0.8920** | **0.9715** |
| Conv1D | 0.9055 | 0.8890 | 0.9687 |
Use the 5-seed mean ± SD as the headline. Quote the seed-averaged numbers only when describing the confusion matrix or classification report, and label them "seed-averaged probabilities".

## 7. Significance
### 7a. Paired bootstrap on test macro-F1 (tbl_paired_bootstrap.csv)
Uses 5-seed-averaged probabilities and 1,000 resamples of the 134,261 test tweets. Difference = hybrid − comparator.
| Hybrid vs | Mean diff | 95% CI | p≈ | Significant | Verdict |
|---|---|---|---|---|---|
| Bi-LSTM + Conv1D | −0.0042 | [−0.0051, −0.0033] | 0.0 | Yes | hybrid lower |
| Ensemble: all 5 DL models | −0.0040 | [−0.0046, −0.0033] | 0.0 | Yes | hybrid lower |
| Ensemble: Conv1D+LSTM+GRU | −0.0032 | [−0.0039, −0.0024] | 0.0 | Yes | hybrid lower |
| LSTM | −0.0016 | [−0.0023, −0.0010] | 0.0 | Yes | hybrid lower |
| Text-Only (Parallel Hybrid) | −0.0014 | [−0.0021, −0.0008] | 0.0 | Yes | hybrid lower (metadata does not help) |
| GRU | −0.0004 | [−0.0011, +0.0003] | 0.226 | No | tie |
| Hybrid [random init] | −0.0004 | [−0.0014, +0.0006] | 0.404 | No | tie (Word2Vec gives no gain) |
| Conv1D | +0.0031 | [+0.0019, +0.0042] | 0.0 | Yes | hybrid higher |
| Random Forest | +0.2571 | [+0.2543, +0.2599] | 0.0 | Yes | hybrid higher |
| Logistic Regression | +0.2880 | [+0.2853, +0.2908] | 0.0 | Yes | hybrid higher |
| Linear SVM | +0.3191 | [+0.3159, +0.3223] | 0.0 | Yes | hybrid higher |
| Metadata-Only | +0.5271 | [+0.5240, +0.5302] | 0.0 | Yes | hybrid higher |

### 7b. Seed-level paired test (tbl_seed_paired_test.csv), macro-F1 paired by seed, n = 5
| Hybrid vs | Mean diff | Hybrid wins (of 5 seeds) | Paired t p |
|---|---|---|---|
| Bi-LSTM + Conv1D | −0.0048 | 1 | 0.0472 |
| Conv1D | +0.0026 | 5 | 0.0014 |
| Ensemble: Conv1D+LSTM+GRU | −0.0054 | 0 | 0.0015 |
| Ensemble: all 5 DL models | −0.0064 | 0 | 0.0011 |
| GRU | −0.0006 | 2 | 0.7021 |
| LSTM | −0.0008 | 1 | 0.3790 |
The seed-level test agrees on direction. Unlike the bootstrap, it does **not** find the LSTM difference significant (p = 0.379), because 5 seeds give it little power. I recomputed these values and they match. With the Wilcoxon signed-rank test (derived), none of the 5-seed comparisons can reach p < 0.05: the minimum two-sided p with n = 5 is 0.0625.

## 8. Hybrid per-class results (seed-averaged probabilities)
tbl_classification_report_hybrid.csv:
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.7644 | 0.8931 | 0.8237 | 22,903 |
| Neutral | 0.9164 | 0.9260 | 0.9212 | 40,170 |
| Positive | 0.9609 | 0.9032 | 0.9312 | 71,188 |
| Accuracy | | | 0.9083 | 134,261 |
| Macro avg | 0.8806 | 0.9074 | 0.8920 | 134,261 |
| Weighted avg | 0.9141 | 0.9083 | 0.9099 | 134,261 |
Confusion matrix `figures/fig_confusion_matrix_hybrid.png` (row-normalised): Negative → 89.3% Neg / 4.7% Neu / 6.0% Pos · Neutral → 4.3% / 92.6% / 3.1% · Positive → 6.4% / 3.3% / 90.3%. The diagonal equals the per-class recall ✓.
Best ensemble `figures/fig_confusion_matrix_best_ensemble.png` ("Ensemble: all 5 DL models"): Negative 89.2% · Neutral 92.9% · Positive 90.9%.
Takeaway: Negative is the weakest class on precision (0.764). Many tweets predicted Negative are actually Neutral or Positive.
Learning curves `figures/fig_learning_curves.png` (seed 42; Bi-LSTM+Conv1D, Hybrid, GRU). From histories.json, the hybrid has train loss 0.544 → 0.243 and val loss 0.352 → 0.311 (epoch 2) → 0.327 (epoch 4). Val accuracy peaks at 0.9069 (epoch 3) while train accuracy reaches 0.9256. Best weights are restored from epoch 2. This is mild overfitting after epoch 2–3, and early stopping handles it.

## 9. Ablation (RO1/RO3), 5 seeds each
tbl_ablation_study.csv:
| Variant | Accuracy | Macro-F1 | Precision | Recall | ROC-AUC | PR-AUC | Δ Macro-F1 vs Text-Only |
|---|---|---|---|---|---|---|---|
| Metadata-Only | 0.3799 ± 0.0056 | 0.3655 ± 0.0047 | 0.4178 ± 0.0017 | 0.4160 ± 0.0015 | 0.5938 ± 0.0014 | 0.4130 ± 0.0016 | −0.5227 |
| Text-Only (Parallel Hybrid) | 0.9048 ± 0.0031 | **0.8882 ± 0.0033** | 0.8772 ± 0.0046 | 0.9032 ± 0.0008 | 0.9691 ± 0.0003 | 0.9345 ± 0.0009 | 0 |
| Full Multi-Modal (Proposed) | 0.9039 ± 0.0016 | 0.8872 ± 0.0017 | 0.8757 ± 0.0022 | 0.9029 ± 0.0007 | 0.9691 ± 0.0004 | 0.9343 ± 0.0013 | −0.0010 |
| Conv1D-Only + Meta | 0.9012 ± 0.0020 | 0.8841 ± 0.0020 | 0.8732 ± 0.0030 | 0.8984 ± 0.0010 | 0.9666 ± 0.0005 | 0.9276 ± 0.0008 | −0.0041 |
| LSTM-Only + Meta | 0.9055 ± 0.0012 | 0.8888 ± 0.0014 | 0.8781 ± 0.0021 | 0.9031 ± 0.0008 | 0.9693 ± 0.0001 | 0.9345 ± 0.0004 | +0.0006 |
| GRU-Only + Meta | 0.9038 ± 0.0019 | 0.8871 ± 0.0020 | 0.8755 ± 0.0026 | 0.9030 ± 0.0012 | 0.9689 ± 0.0005 | 0.9333 ± 0.0010 | −0.0011 |
"Full Multi-Modal" reuses the main hybrid runs (identical per-seed values ✓).
Ablation bootstrap (tbl_ablation_bootstrap.csv), Full vs Text-Only, seed-averaged probabilities: mean diff **−0.0015**, 95% CI [−0.0022, −0.0009], p ≈ 0.0. Adding metadata gives a tiny but statistically significant **decrease**.
Figure `figures/fig_ablation_study.png` matches the table.
Per-seed Full − Text-Only macro-F1 (derived): 42: −0.0055 · 7: −0.0010 · 123: −0.0006 · 2024: +0.0030 · 31: −0.0008. A seed-level paired t-test gives p = 0.50 (derived), i.e. no detectable difference across seeds. The fair summary is "metadata adds nothing", not "metadata hurts".

## 10. Interpretability (RO3)
Model explained: hybrid, seed 42.
Permutation importance (tbl_permutation_importance.csv), macro-F1 drop when shuffled:
| Feature | Mean drop | SD |
|---|---|---|
| user_favourites | −0.000093 | 0.000029 |
| n_hashtags | −0.000078 | 0.000034 |
| user_verified | −0.000012 | 0.000010 |
| user_followers | +0.000099 | 0.000039 |
| user_friends | +0.000152 | 0.000048 |
| **TEXT (all tokens, block)** | **+0.5533** | 0.0008 |
`figures/fig_permutation_importance.png` shows only the metadata bars (values around ±0.0001) and leaves out the text block. Show the text-block value from the table next to it.

SHAP on metadata (tbl_shap_metadata.csv), mean |SHAP|:
| Feature | Neg | Neu | Pos | All |
|---|---|---|---|---|
| user_favourites | 0.00146 | 0.00218 | 0.00088 | 0.00151 |
| n_hashtags | 0.00043 | 0.00093 | 0.00091 | 0.00076 |
| user_followers | 0.00071 | 0.00027 | 0.00084 | 0.00061 |
| user_friends | 0.00037 | 0.00083 | 0.00048 | 0.00056 |
| user_verified | 0.000048 | 0.000053 | 0.000017 | 0.000039 |
Settings: KernelExplainer, 50 background and 100 explained test tweets, nsamples 64.
`figures/fig_shap_metadata_beeswarm.png` (Positive class): almost all points are within ±0.005, with a few outliers to about −0.014 / +0.014. user_verified is ≈ 0.

Token occlusion (tbl_token_occlusion_top.csv, `figures/fig_token_occlusion.png`): 300 test tweets, leave-one-word-out, tokens seen at least 3 times.
- Negative: bad 0.861 · no 0.407 · low 0.296 · not 0.249 · another 0.058 · pay 0.045 · last 0.020 · getting 0.013 · xrpcommunity 0.012 · news 0.009
- Neutral: not 0.065 · btcusd 0.029 · via 0.029 · nft 0.021 · hour 0.018 · market 0.015 · finance 0.013 · check 0.012 · bullish 0.012 · get 0.010
- Positive: exciting 0.622 · chance 0.594 · play 0.540 · nice 0.529 · worth 0.484 · help 0.450 · happy 0.440 · like 0.405 · smart 0.394 · profit 0.382
Caveat: the top tokens rest on only 3–9 occurrences, so treat them as illustrative. "bullish" appearing under Neutral is odd but possible.

## 11. Run info
tbl_run_info.csv: MODE full · GPU present (device string only, no model name) · **"Total runtime (min)" 37.2** · seeds [42, 7, 123, 2024, 31] · max 8 epochs (patience 2) · batch 512.
⚠ The 37.2 min covers only the **last resumed Colab session**. The run was disconnected several times and resumed from saved predictions. The Drive timestamps run from 10:32 MYT (folders created) to 17:47 MYT, with gaps. Do not present 37.2 min as the total runtime. From the parent conversation, the GPU was a **T4 with High-RAM**. The run-info file does not record the GPU model.
models_v2_full: config_full.json (MAXLEN 27, metadata columns, seeds, best params, MODE full), hybrid_w2v_s42_full.keras, scaler_full.pkl, vocab_full.pkl, word2vec_full.model.

---------------------------------------------------------------------------------------------------
## 12. Answers to the research objectives
**RO1: Which features and mutual information matter for 3-class sentiment?**
- At the univariate level, user metadata and text terms carry **similar** mutual information. The best metadata feature is user_followers (MI 0.0367), and the best text n-gram is "project" (0.0363). Next come user_favourites 0.0359 and user_friends 0.0274, then airdrop 0.0235, good 0.0233 and great 0.0199. n_hashtags scores 0.0162 and user_verified 0.0045.
- Predictive value tells a different story. The ablation shows metadata alone gives macro-F1 0.3655, while text alone gives 0.8882. Text + metadata gives 0.8872 (Δ −0.0010 over seeds; bootstrap −0.0015, p ≈ 0).
- Answer: **tweet text is the informative feature group for 3-class sentiment. The metadata features carry some univariate association but add no predictive value once the text is used.** MI alone would be misleading here, which is why the ablation is needed.

**RO2: How does the Parallel Hybrid compare with LR/RF/SVM and Conv1D/LSTM/GRU/Bi-LSTM+Conv1D (and ensembles)?**
- Hybrid: accuracy 0.9039 ± 0.0016, macro-F1 0.8872 ± 0.0017, ROC-AUC 0.9691 ± 0.0004 (5-seed mean).
- vs classical: +0.255 macro-F1 over RF, +0.283 over LR, +0.315 over linear SVM (5-seed means, derived). All significant (bootstrap p ≈ 0).
- vs Conv1D: +0.0026 (bootstrap +0.0031), significant; the hybrid won all 5 seeds.
- vs GRU: −0.0006, not significant (bootstrap p = 0.226), a tie.
- vs LSTM: −0.0008. Significant in the bootstrap (p ≈ 0) but not in the seed-level test (p = 0.379).
- vs Bi-LSTM+Conv1D: −0.0048, significant (bootstrap p ≈ 0; seed test p = 0.047).
- vs ensembles: −0.0054 (Conv1D+LSTM+GRU) and −0.0064 (all 5), both significant; the hybrid won 0 of 5 seeds.
- Word2Vec vs random init: no significant difference (p = 0.404).
- Answer: **the Parallel Hybrid is competitive, not superior.** It is far better than the classical baselines and better than Conv1D. It is statistically tied with GRU and within about 0.1–0.5 macro-F1 points of LSTM, Bi-LSTM+Conv1D and the ensembles. The soft-voting ensembles and Bi-LSTM+Conv1D are the strongest models.

**RO3: What do SHAP and the ablation say about metadata vs text?**
- Ablation: metadata-only macro-F1 0.3655 vs text-only 0.8882. Adding metadata to text changes it by −0.0010.
- Permutation: shuffling the text block drops macro-F1 by 0.5533. Shuffling any metadata feature changes it by at most 0.00015.
- SHAP: mean |SHAP| of the metadata features is ≤ 0.0015 (largest: user_favourites).
- Token occlusion: predictions are driven by sentiment words such as bad, no, low, not (Negative) and exciting, nice, worth, happy, profit (Positive).
- Answer: **the hybrid's predictions are driven by the tweet text. User metadata has a negligible effect.**

---------------------------------------------------------------------------------------------------
## 13. Inconsistencies and suspicious points (check before building slides)
1. **Benchmark tables contain a stale 4-seed "Text-Only (Parallel Hybrid)" row** (n_seeds = 4). Use tbl_ablation_study.csv (5 seeds: macro-F1 0.8882 ± 0.0033). The fig_model_benchmark_errorbars chart does not include this row, so it is fine.
2. **Two metric conventions.** The 5-seed mean (hybrid macro-F1 0.8872) differs from the seed-averaged-probability score (0.8920), which is also what the confusion matrix and classification report use. Label which one each slide uses.
3. **Bootstrap vs seed-level test on LSTM.** The bootstrap says the hybrid is significantly below LSTM; the seed test says not significant (p = 0.379). Report the bootstrap as primary and mention the seed test, or say "slightly below LSTM (significant on the test-set bootstrap, not across seeds)".
4. **Runtime 37.2 min** is only the last session. Do not quote it as the total. The GPU model is not in the outputs (T4 High-RAM per the run log).
5. **Classical baselines trained on 250k of 469,912 training tweets**, while the DL models used all of them. This is a fairness caveat. The gap (about 0.25 macro-F1) is far too large to be explained by it, but a panel may ask.
6. **Labels are VADER-generated**, so the models partly learn to reproduce VADER's lexicon. Agreement with the dataset label is only moderate (κ 0.425). Per-class precision for Negative is 0.764.
7. **MI:** the best metadata feature (0.0367) is slightly above the best text term (0.0363). Do not claim "text has higher MI". Say "similar univariate MI; only text is predictive".
8. **The metadata effect:** the ablation bootstrap finds a tiny significant decrease (−0.0015). The per-seed differences are mixed (p = 0.50). Phrase it as "no benefit".
9. Word2Vec gives no gain over random initialisation (p = 0.404). The slides can still say Word2Vec is used, but should not claim it improves results.
10. Word2Vec neighbour lists contain odd tokens ("mar" for moon, "ing" for hodl, "roobee"). Avoid showing the neighbour table, or show only the clean rows (scam, hodl, dump).
11. fig_eda_hashtags is titled "(100k-tweet sample)". That is correct, since the hashtags were counted on a 100k sample of the raw file, but the caption should say so.
12. Tuning-trial files tbl_dl_tuning_trials_{gru,bilstm_conv1d,hybrid}.csv also contain the earlier models' trials, because rows accumulate. Harmless; best_params.json is authoritative.
13. fig_permutation_importance.png omits the text-block bar, so on its own it makes the metadata look meaningful (axis ±0.0001). Pair it with the text-block value 0.5533.
14. The timeline shows large gaps in collection (Mar–Jun 2021). This is worth a limitation line (temporal coverage).

---------------------------------------------------------------------------------------------------
## 14. Proposed slide-by-slide list (about 31 slides, UM theme, full slide area, no webcam space, full-run numbers only)
Paths are relative to `/workspace/fyp/full_run/`. Existing deck = DAHY_-kGy_o (17 slides).

| # | Slide | Content | Numbers / figures |
|---|---|---|---|
| 1 | Title (keep) | Title, name, matric, supervisor | existing |
| 2 | Outline (edit) | 1 Introduction · 2 Problem Statement · 3 Literature Review · 4 Objectives & Questions · 5 Methodology · 6 Dataset & EDA · 7 Data Preparation & Labelling · 8 Modelling · 9 Results (RO2) · 10 Interpretability (RO3) · 11 Planned Deployment · 12 Conclusion · 13 References. Remove stray "6". | – |
| 3–4 | Introduction (keep; fix numbering on p4) | existing | existing |
| 5 | Problem statements (keep) | existing | existing |
| 6–8 | Literature review ×2 + takeaways (keep) | existing | existing |
| 9 | RO & RQ (keep) | existing | existing |
| 10 | Methodology flowchart (edit p13; delete old p10, p11 duplicates; p12 may stay only if reworded) | Full dataset 1,000,025 tweets; VADER ±0.05; **Word2Vec embeddings (trained on training split only)**; metadata log1p + StandardScaler; stratified 70/10/20; tuning of units/dropout/lr; **5 seeds (42, 7, 123, 2024, 31), mean ± SD**; **soft-voting ensembles**; metrics Accuracy, Macro-F1, Precision, Recall, ROC-AUC, PR-AUC + paired bootstrap; ablation, permutation, SHAP, token occlusion; planned Streamlit deployment | existing flowchart |
| 11 | Dataset (RO1) | Kaggle Bitcoin tweets (citation still to confirm); raw 1,000,025 → 999,991 after 34 malformed rows; 671,304 after cleaning and de-duplication; Feb–Aug 2021; columns | KPI cards: 1,000,025 raw · 671,304 modelled · 3 classes · 5 metadata features · 50,000-token vocab. tables/tbl_preprocessing_log.csv, tbl_raw_overview.csv |
| 12 | EDA: data quality & tweet length | Missing: location 46.34%, description 11.08%, source 0.34%; duplicates removed | figures/fig_eda_tweet_length.png; tables/tbl_data_quality.csv |
| 13 | EDA: hashtags & timeline | #bitcoin 82,324, #btc 40,111 (100k sample); uneven collection with gaps Mar–Jun and spikes to ~53k/day in Jul–Aug | figures/fig_eda_hashtags.png, figures/fig_eda_timeline.png |
| 14 | EDA: user metadata | Heavy-tailed counts → log1p + standardisation; zeros spike | figures/fig_eda_metadata.png |
| 15 | Data preparation funnel | 1,000,025 → 999,991 → 976,139 (≥3 words) → 671,304 (duplicates removed) → VADER labels → split | tables/tbl_preprocessing_log.csv |
| 16 | Labelling & class distribution (incl. Cohen's κ) | VADER thresholds ±0.05; Pos 355,940 (53.0%), Neu 200,850 (29.9%), Neg 114,514 (17.1%); imbalanced → macro-F1 primary; **Cohen's κ = 0.425** vs dataset binary sentiment (agreement 71.2%) | figures/fig_label_distribution.png; tables/tbl_label_distribution.csv, tbl_label_agreement.csv, tbl_label_crosstab.csv |
| 17 | Stratified split | Train 469,912 · Val 67,131 · Test 134,261; each 17.1/29.9/53.0; leakage prevention: Word2Vec, vocab and scaler fitted on train only | tables/tbl_split.csv |
| 18 | Word2Vec features | 100-d, window 5, min_count 3, 5 epochs, trained on 469,912 training tweets; vocab 44,298 (88.6% coverage); MAXLEN 27; initialises the DL embeddings; classical models use the mean vector | tables/tbl_word2vec.csv; optional clean neighbour rows from tbl_word2vec_neighbours.csv |
| 19 | Feature relevance: mutual information (RO1) | Metadata vs text MI; followers 0.0367 ≈ "project" 0.0363; message: "similar univariate MI, but only text is predictive (see ablation)" | figures/fig_mutual_information.png; tables/tbl_mutual_information.csv, tbl_mi_text_terms.csv, tbl_mi_summary.csv |
| 20 | Parallel Hybrid architecture (RO2) | 27 tokens → Embedding 100-d (Word2Vec init) → Conv1D(128,k3)+GMP ‖ LSTM(128) ‖ GRU(128) → concat 384 ⊕ metadata Dense16 → Dropout 0.3 → Softmax 3; 5,245,395 params; Adam 0.001 | native diagram |
| 21 | Models, tuning & training setup (RO2) | All DL models: units 128, dropout 0.3, lr 0.001. LR C=10, SVM C=1, RF depth 20 / leaf 10. 5 seeds, early stopping, batch 512, class weights; ensembles | tables/tbl_hyperparameters.csv, best_params.json |
| 22 | Benchmark results (RO2) | 10-row table (section 6, without Text-Only/Metadata-Only), mean ± SD; hybrid row highlighted; best per column bold | tables/tbl_model_benchmark_pretty.csv; figures/fig_model_benchmark_errorbars.png |
| 23 | Proposed model at a glance + Word2Vec check | KPI strip: Acc 0.9039 · Macro-F1 0.8872 · Prec 0.8757 · Recall 0.9029 · ROC-AUC 0.9691 · PR-AUC 0.9343. Word2Vec 0.8872 vs random init 0.8872 (p = 0.404) | tables/tbl_model_benchmark_pretty.csv, tbl_paired_bootstrap.csv |
| 24 | Significance: paired bootstrap (RO2) | Hybrid vs each model with CI and verdict: better than LR/SVM/RF/Conv1D; tied with GRU; slightly below LSTM, Bi-LSTM+Conv1D and ensembles. Small seed-test note | tables/tbl_paired_bootstrap.csv, tbl_seed_paired_test.csv |
| 25 | Error analysis: confusion matrices | Hybrid diagonal 89.3 / 92.6 / 90.3%; Negative precision 0.764; ensemble diagonal 89.2 / 92.9 / 90.9% | figures/fig_confusion_matrix_hybrid.png, figures/fig_confusion_matrix_best_ensemble.png; tables/tbl_classification_report_hybrid.csv |
| 26 | Learning curves | Seed 42; val loss minimum at epoch 2; mild overfitting afterwards; early stopping | figures/fig_learning_curves.png |
| 27 | Ablation (RO1/RO3) | Metadata-only 0.3655 · Text-only 0.8882 · Full 0.8872 · Conv1D-only+meta 0.8841 · LSTM-only+meta 0.8888 · GRU-only+meta 0.8871; metadata gain −0.0015 (bootstrap) → no benefit | tables/tbl_ablation_study.csv, tbl_ablation_bootstrap.csv; figures/fig_ablation_study.png |
| 28 | SHAP & permutation importance (RO3) | mean\|SHAP\| ≤ 0.0015; permutation metadata ≤ 0.00015 vs text block 0.5533 | figures/fig_shap_metadata_beeswarm.png, figures/fig_permutation_importance.png; tables/tbl_shap_metadata.csv, tbl_permutation_importance.csv |
| 29 | Token occlusion: which words drive predictions (RO3) | Top words per class (bad/no/not; exciting/nice/profit; not/market) | figures/fig_token_occlusion.png; tables/tbl_token_occlusion_top.csv |
| 30 | Planned deployment: Streamlit app | Planned design: tweet (+ optional metadata) input → cleaned → Word2Vec/vocab → hybrid → class + probabilities → explanation (occlusion). Artefacts: hybrid_w2v_s42_full.keras, vocab_full.pkl, scaler_full.pkl, config_full.json, word2vec_full.model. **No screenshots**; wireframe boxes only | models/config_full.json |
| 31 | Limitations & future work | VADER weak labels (κ 0.425); labels learned from lexicon; metadata adds nothing; Word2Vec no gain; hybrid not best; uneven temporal coverage; classical models trained on 250k subsample. Future: human-labelled data, transformers (CryptoBERT), attention fusion, link to BTC price, build Streamlit app | – |
| 32 | Conclusion: answering RO1–RO3 (rewrite p15) | RO1 ✅ text is the informative group (MI similar, ablation decides). RO2 ⚠️ competitive, not superior (macro-F1 0.8872; +0.25–0.31 vs classical; tied with GRU; slightly below LSTM/Bi-LSTM+Conv1D/ensembles). RO3 ✅ metadata negligible (text-block permutation 0.553 vs ≤ 0.00015). Remove ">95%", "superior", "3 sequential DL models". Add a societal-impact line | tables as above |
| 33–34 | References (keep p16–17) | add dataset citation | existing |
| 35 | Thank you / Q&A | campus-photo layout | existing style |
To get closer to 30: merge 23 into 22, merge 26 into 25, or merge 14 into 12.

---------------------------------------------------------------------------------------------------
## 15. Files
- Write-up: `/workspace/fyp/full_run/writeup.md`
- Tables: `/workspace/fyp/full_run/tables/`
- Figures: `/workspace/fyp/full_run/figures/`
- Scratch views: `/workspace/fyp/full_run/all_runs_view.txt`, `rest_view.txt`, `small_view.txt`
