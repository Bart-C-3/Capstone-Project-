# Hybrid electricity theft detection: the detector decides, an LLM explains

## Summary

- **Detector (decision-maker):** a weekly CNN-LSTM averaged with LightGBM on readable features. On held-out real customers (50/50, 5 seeds) it scores **F1 0.764 ± 0.027, AUC 0.851 ± 0.014, accuracy 0.764 ± 0.021**. It beats the CNN-LSTM alone in all 5 seeds. The original v1 LSTM predicted "theft" for everyone (F1 0.667, accuracy 0.500).
- **Paper's 97%:** reproduced (F1 0.937) by copying its protocol, which oversamples *before* splitting, so most test thieves are synthetic copies of training thieves. On a fair split the same model scores F1 0.73. See "Why the paper reports 97%".
- **Explanations:** an LLM (default **Qwen2.5-1.5B-Instruct**) rewrites an evidence summary as plain English.
  - The evidence: the LSTM's most influential 4-week period, the unusual features behind LightGBM's score, and the flag's strength with its past hit rate.
  - Guardrails reject any text with wrong numbers, wrong labels, wrong more/less claims, overclaiming words or a missing on-site recommendation. A fixed template is the fallback.
  - With Qwen, 18/20 confident flags, 16/20 borderline flags and 19/20 false alarms got an LLM text. All final texts pass the checks.
  - Faithfulness tests confirm that the named features (60/60) and periods (strong flags 20/20) are what the models used.
- **Data issue found:** `02_preprocess.py` keeps the honest customers with the *fewest* missing days, so missing-day counts alone predict the label (AUC 0.96). The scripts here default to a leak-free random sample.

## Scripts

Put them in the project folder next to `repo_sync.py` and `data/data.csv`.

| Script | What it does |
|---|---|
| `11_train_lstm_detector_v2.py` | Trains the CNN-LSTM detector. Options: `--seed`, `--ablation`, `--protocol balanced/paper/full` (paper = reproduce the paper's leaky protocol). |
| `14_gbm_ensemble.py` | Trains LightGBM on readable features and averages it with an LSTM run. **This ensemble is the decision-maker.** Also saves the flag-strength hit rates. |
| `12_explain_hybrid.py` | Explains flagged customers: evidence → facts → LLM → guardrails → template fallback. Options: `--select top/borderline/false_alarms`, `--llm-id`, `--no-llm`. |
| `13_run_hybrid_pipeline.py` | Runs 11 → 14 → 12 with one command. |
| `15_multi_seed.py` | Repeats 11 + 14 over several seeds and reports mean ± std. |

All of them keep the project rules: a `--no-push` flag, `repo_sync.push_run(...)` at the end, weights never pushed, and Windows-safe data loaders.

## Quick start (Windows, VS Code terminal, project venv)

```
py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
py -m pip install pandas scikit-learn lightgbm imbalanced-learn transformers accelerate
py 13_run_hybrid_pipeline.py --no-push                     # train + ensemble + explain top 20 flags (Qwen)
py 12_explain_hybrid.py --run-dir data\lstm-hybrid-v2\raw\pipeline --select borderline --no-push
py 15_multi_seed.py --no-push                              # 5-seed error bars
py 11_train_lstm_detector_v2.py --protocol paper --no-push # reproduce the paper's 97% setup
```

- Qwen downloads about 3 GB on first use; `--no-llm` uses the template only.
- Use `--llm-id TinyLlama/TinyLlama-1.1B-Chat-v1.0` for the smaller model.
- Each `12_` run writes its results to `<run>/explanations*/`; `explanation_eval.json` has the scores.

The sections below are the development log, in order.

## Why v1 collapsed (verified on the real SGCC data)

1. **Scaling.** Column-wise Min-Max to [-1, 1] on raw kWh: some meters read up to ~515,000 kWh/day, so 99.3% of all scaled values are between -1.00 and -0.95 (median -0.999). The paper model (Dense → LSTM, no normalisation layer) sees a near-constant input.
2. **Checkpoint selection by F1.** On a 50/50 set, predicting "theft" for everyone already gives F1 = 0.667, the exact v1 result. v2 selects by validation AUC and tunes the threshold on validation MCC.

## Data leak in `02_preprocess.py`

`undersample()` drops the normal customers with the **most** missing days. After undersampling, normals average ~2 missing days and thieves ~325. The missing-day count alone separates the classes with ROC-AUC **0.963** (on the full raw data it is only 0.569).

- For the LLM classifier this matters a lot: `03_build_dataset.py` puts `n_prophet_imputed`, `frac_total_imputed`, etc. into the JSONL input, so TinyLlama can partly "detect theft" by counting imputed days.
- For the LSTM it mattered little in our test (AUC 0.830 on the leaky set vs 0.822 on the leak-free set). That test used linear interpolation in place of your RF/Prophet imputation; with RF/Prophet the gap could be different.
- `11_` therefore defaults to `--source raw`: it reads `data/data.csv`, picks normal customers **at random** down to 50/50, interpolates gaps, and gives the model a 0/1 "missing" channel.

## Detector results (leak-free raw data, 7,230 customers, 50/50, test = 1,446 real customers)

Threshold tuned on validation only. Single seed (42), CPU run, so differences of ±0.02 may be noise.

| Run | Model | Scaling | Val AUC | Test acc | Test F1 | Test AUC | Test MCC |
|---|---|---|---|---|---|---|---|
| D (default) | weekly CNN-LSTM | Min-Max (v1) | 0.818 | 0.735 | 0.729 | 0.822 | 0.471 |
| E | weekly CNN-LSTM | log1p + per-customer z | 0.792 | 0.709 | 0.694 | 0.780 | 0.420 |
| F | weekly CNN-LSTM | log1p + global z | 0.807 | 0.720 | 0.692 | 0.796 | 0.447 |
| D on imputed stand-in | weekly CNN-LSTM | Min-Max (v1) | 0.815 | 0.749 | 0.734 | 0.830 | 0.501 |
| A (v1 original), 1 epoch | paper Dense-LSTM | Min-Max (v1), LR 1e-3 | 0.634 | train loss 0.6935 = chance, predicts 0% theft | | | |
| G, 1 epoch only | paper Dense-LSTM | log1p + global z, LR 1e-4 | 0.652 | 0.613 | 0.649 | 0.686 | 0.232 |

For comparison, v1: acc 0.500, F1 0.667, specificity 0.0 (all-theft). TinyLlama (user runs): F1 ≈ 0.71–0.725 on the leaky JSONL features.

The weekly CNN-LSTM folds the 1,034 days into 148 weeks × 7 days → Conv1d + BatchNorm → BiLSTM(64) → mean/max pooling → 2 logits (~71k parameters, a few seconds per epoch even on CPU). BatchNorm re-stretches the squashed Min-Max input, which is why it learns with the v1 scaling too.

## Explanation results, first version (template writer only; superseded by the sections below)

- All 40 final texts passed the first guardrails, and the deletion test confirmed the named periods (40/40).
- Readability was low: Flesch about 49, grade 11.7 (corrected scale; measured on the saved run of this template style).
- No LLM had been run yet at this point.

## Still open

- **Paper-model ablation:** the paper Dense-LSTM rows were only run for 1 epoch on CPU. Full runs need a GPU:
  `py 11_train_lstm_detector_v2.py --ablation --only A_v1_original B_paper_logscale C_paper_logscale_lr4 G_paper_logglobal_lr4`
- **Human evaluation:** 5–10 readers rate about 10 explanations for clarity and usefulness.
- **Flag-strength hit rates** come from a 50/50 validation set. With realistic theft rates they would be lower.
- **LLM-classifier baseline:** `03_build_dataset.py` still includes imputed-day counts, which leak the label. Remove them before comparing against the LLM paper.

## Why the paper reports 97%: protocol comparison

From the paper (Elshennawy et al. 2025, Algorithm 1 and Fig. 3): missing values are filled with the mode, Min-Max scaling to [-1, 1] is fitted on all customers, LoRAS oversampling raises the 3,615 thieves to 38,757, and **only then** is the data split 80/20. About 91% of the "theft" customers are synthetic. Each synthetic thief is a blend of real thieves, and many of those real thieves are in the training set, so the test set mostly contains near-copies of training data. The paper reports no results on real customers only.

`11_train_lstm_detector_v2.py --protocol paper` reproduces this order (SMOTE as a stand-in for LoRAS, which needs terabytes of RAM; both create synthetic thieves by blending neighbouring real thieves). The sizes match the paper exactly: 77,514 rows, test set 15,503.

Same weekly CNN-LSTM, seed 42, CPU:

| Protocol | Test set | Acc | F1 | AUC | MCC |
|---|---|---|---|---|---|
| Paper (oversample, then split) | all 15,503 rows (as the paper reports) | 0.937 | 0.937 | 0.978 | 0.875 |
| Paper | real thieves + real normals, balanced 50/50 | 0.867 | 0.857 | 0.935 | 0.740 |
| Fair 50/50 (`--protocol balanced`, default) | 1,446 real customers | 0.735 | 0.729 | 0.822 | 0.471 |
| Fair, all 42k customers, SMOTE on train only (`--protocol full`) | 8,475 real customers, 8.5% theft | 0.915 | 0.447 | 0.834 | 0.404 |
| Fair 50/50, **LightGBM + CNN-LSTM average** (`14_`) | 1,446 real customers | 0.752 | **0.768** | **0.839** | 0.509 |
| Paper's own LSTM (Table 3) | 15,503 rows, ~91% of thieves synthetic | 0.970 | 0.971 | – | 0.941 |

How to read this:
- The same model goes from F1 0.73 to 0.94 just by oversampling before the split. The paper's 97% is mainly a property of its evaluation, not of the network.
- Even the *real* thieves score higher under the paper protocol (F1 0.857). Oversampling before the split puts synthetic blends of the test thieves into the training set.
- With only 8.5% thieves (`full`), F1 drops because precision drops, even though the ranking (AUC 0.834) is slightly better. Compare protocols on AUC, not F1.
- The best fair result here is the LightGBM + CNN-LSTM average: F1 0.768, AUC 0.839.
- On the first try, the paper protocol with the paper's exact Min-Max values trained unstably (val AUC jumping 0.5–0.7). Min-Max over all customers squashes ~99% of SGCC values to about -1, which breaks the BatchNorm statistics. The run above keeps the paper's fill → oversample → split order and oversamples in Min-Max space, but maps the rows back to kWh and uses log scaling for the model. Set `PAPER_KEEP_MINMAX = True` to repeat the unstable version.

Recommended for the report: give the paper-protocol number to show you reproduced the paper, and the fair numbers as the real performance.

## Ensemble as the decision-maker (`14_` + `12_ --mode ensemble`)

The hybrid system's decision is now the average of the CNN-LSTM and a LightGBM model on readable features (zero-use streaks, monthly profile, recent use vs own average, ...). The threshold is tuned on validation only. Fair 50/50 test, 1,446 real customers:

| Detector | Val AUC | Test acc | Test F1 | Test AUC | Test MCC |
|---|---|---|---|---|---|
| LightGBM alone | 0.796 | 0.687 | 0.724 | 0.784 | 0.388 |
| CNN-LSTM alone | 0.818 | 0.735 | 0.729 | 0.822 | 0.471 |
| **Ensemble (decision-maker)** | 0.844 | 0.741 | **0.763** | **0.840** | 0.490 |

The evidence JSON now contains, for each flagged customer:
- both models' probabilities and the combined one;
- the LSTM's most influential 4-week periods (occlusion, as before);
- the features that pushed LightGBM toward "theft" and toward "normal". These come from LightGBM's per-feature contributions (SHAP values computed by LightGBM itself), with the customer's value next to a typical normal customer's.

Faithfulness checks (40 most confident flags, template writer):
- All final texts pass the guardrails.
- Periods: hiding the top 3 lowers the LSTM's theft log-odds by 1.39 vs 0.02 for random periods (top wins in 39/40).
- Features: resetting the top 3 to typical normal values lowers LightGBM's log-odds by 2.56 vs 0.13 for 3 random features (top wins in 40/40).

Note for the report: many of the most confident flags are very large consumers (e.g. 156 kWh/day against 5.5 for a typical normal customer), and "high usage" is often the top feature. That is what the model learned from SGCC's labels, and the explanation shows it faithfully. It is worth discussing as a possible bias in the dataset, rather than hiding it.

## Narrator v2: plain facts in, stricter guardrails out

The first TinyLlama run (20 customers) passed the old guardrails 95% of the time, but reading the texts showed they were not usable:
- they described the JSON file ("The first section of the JSON file describes…");
- they invented facts ("a residential property located in the city of New York", "trained using data from January 2016 to March 2016", "predicts theft in the next 29 days");
- one said the LSTM predicted usage "has been normal" when it gave 0.99 theft;
- all 20 stopped mid-sentence.

The old guardrails only checked numbers, dates and a few contradiction phrases, so these errors passed.

Changes in `12_explain_hybrid.py`:
- **Input to the LLM:** short plain fact sentences built from the evidence (no JSON), plus one worked example to copy. Feature names are shortened to everyday words.
- **New guardrails**, on top of the number and date checks:
  - rejects talk of the JSON file, its sections or the "language model";
  - rejects invented locations, data collection, training details and future predictions;
  - rejects jargon (LSTM, threshold, correlation…);
  - rejects wrong "higher/lower" claims about the customer's values;
  - requires the main suspicious period, at least one warning-sign value and an on-site check;
  - requires 25–160 words ending in a full sentence. Cut-off replies are first trimmed to their last full sentence.
- **Template fallback** now writes the same plain style: readability 70 (grade 5.4), against 49 (grade 11.7) before and 41 (grade 13.7) for TinyLlama's first run.
- `explanation_eval.json` now has `llm_problem_counts`: why LLM attempts were rejected.

Re-checking the 20 first-run TinyLlama texts with the new guardrails: **20/20 rejected**. Most common reasons:
- talks about the JSON file (20)
- no suspicious period (20)
- no on-site check (19)
- jargon (18)
- no warning-sign value (18)
- mentions the language model (15)

The new prompt has not yet been run with the real TinyLlama (it can't be downloaded in the sandbox). If its pass rate stays low, try `--llm-id Qwen/Qwen2.5-1.5B-Instruct`, which fits on an 8 GB GPU.

### Narrator v2.1: second TinyLlama run

With narrator v2, TinyLlama's text was kept for 9 of 20 customers and every text read as plain English (readability 75–84, about grade 6). Reading those 9 still showed wrong statements that the checks missed, for example:
- "1012.39 kWh, which is less than … 459.97"
- "53.93 … more than twice their usual 29.62"
- "much higher than their typical daily use of 21.97 kWh" (21.97 is a typical honest customer's value, not this customer's)
- "went 7854.0 kWh in a row"
- "179.94 kWh, slightly higher than 5.41"

Changes:
- The fact sentences now carry the direction ("That is much less than their usual 156.13 kWh a day"), so the model copies it instead of guessing.
- The worked example uses kWh warning signs like the real evidence, with no "in a row" phrasing to imitate.
- New checks:
  - every "X … more/less than [twice / N times] Y" must hold for the two numbers;
  - "their usual/typical …" must be followed by the customer's own value;
  - "slightly" is only allowed for small gaps;
  - "kWh in a row" and "went N kWh" are banned.

Re-checking the 9 texts that passed v2: **all 9 are now rejected**, each for at least one of the errors above. A correct plain-English text still passes, and the template passes for all 40 test customers (readability about 74, grade 5).

### Narrator v2.2: TinyLlama vs Qwen2.5-1.5B, label checks

Two runs with narrator v2.1 on the same 20 customers:

| | TinyLlama-1.1B | Qwen2.5-1.5B-Instruct |
|---|---|---|
| Text written by LLM / template (v2.1 checks) | 19 / 1 | 12 / 8 |
| Readability of the LLM's texts (Flesch / grade) | 75 / 6.8 | 55 / 9.4 |
| Kept texts with a value under the wrong label | 14 of 19 | 1 of 12 |
| Main reason for rejection | – | period written as "December 2nd to December 29th" (no year) |

TinyLlama wrote fluent text but often put a correct number under the wrong label. For example, "In the last 90 days they used 156.13 kWh" used the overall average, not the last-90-days value. It also credited the customer's own usual use to "a typical honest customer". Qwen almost always used the right value for each label.

Changes (v2.2):
- **Label check:**
  - phrases such as "last 90 days", "highest daily use", "missing readings" or "October 2014 … %" must be followed by that feature's value from the evidence;
  - a number credited to "a typical honest customer" must be a typical value.
- **Intensifiers:** "significantly / far / much" are rejected when the two numbers differ by less than 25%.
- **Comparison check** also covers "exceeding", "above" and "below".
- **Written-out dates** ("January 1 to January 28, 2014") are accepted when the year is included.
- **Number check fix:** "29," is no longer misread.
- **Targeted retry:** the second try tells the model exactly why its first answer was rejected, and the prompt asks for dates in YYYY-MM-DD form.

Re-scoring the first tries on the 12 customers whose full evidence could be rebuilt from template texts:

| First try passes | old checks | v2.2 checks |
|---|---|---|
| TinyLlama | 10 of 12 | 2 of 12 |
| Qwen | 4 of 12 | 5 of 12 |

Correct texts still pass: the template and a correctly written LLM-style text pass for all 40 test customers.

**Recommended narrator: Qwen2.5-1.5B-Instruct** (`--llm-id Qwen/Qwen2.5-1.5B-Instruct`).

### Qwen2.5-1.5B run in the cloud sandbox (narrator v2.2, CPU)

Run on the sandbox's own trained model (run D) for its 20 most confident flags. The results are in `results/qwen_sandbox_run1/`.

- **Writers:** Qwen wrote 11 of 20 texts; the template wrote 9. All 20 flags are real thieves. Every final text passes the checks.
- **Accuracy:** all 11 kept Qwen texts were read by hand and are factually correct (right values, labels, directions and dates). Readability of the Qwen texts is about 57 (grade 9.2).
- **Targeted retry works:** for 2 customers, Qwen's first try dropped the year from the dates and its second try fixed it.
- **Why texts were rejected:**
  - "significantly / far / much" for gaps under 25% (8 customers; Qwen repeats it even when told);
  - the period written without its year;
  - one wrong "last 90 days" value.
- **Faithfulness:** the evidence tests hold. Hiding the top periods beats hiding random periods in 20/20 customers, and resetting the top features beats resetting random features in 20/20.

A second run added a prompt rule ("only use 'significantly' where the fact says 'much'"). It kept fewer texts (9 of 20) and was reverted; its results are in `results/qwen_sandbox_run2_prompt_rule/`.

**Run 3 (`results/qwen_sandbox_run3_10pct/`).** The "significantly / far / much" check was relaxed: these words are now allowed for gaps of at least 10% (before: 25%).

| Qwen2.5-1.5B, 20 flags | Run 1 (25% rule) | Run 3 (10% rule) |
|---|---|---|
| Written by Qwen / template | 11 / 9 | **16 / 4** |
| First try passes | 30% | 50% |
| Kept Qwen texts with an error (checked by hand) | 0 of 11 | 0 of 16 |
| Readability of Qwen's texts (Flesch / grade) | 57 / 9.2 | 57 / 9.2 |

The 5 newly kept texts were checked by hand against their evidence: all values, labels, dates and directions are correct. Their "significantly" describes 14–18% gaps.

The 4 template fallbacks had:
- truly small gaps (3–8%);
- the period written without its year;
- a wrong "last 90 days" value.

The faithfulness tests are unchanged: top periods beat random ones 20/20, and top features beat random ones 20/20.

## Hard cases: borderline flags and false alarms (narrator v2.3)

Until now, only the 20 most confident flags had been explained, and all were real thieves at a score of about 0.99. `12_explain_hybrid.py --select borderline|false_alarms` explains:
- **borderline:** the 20 flags closest to the decision threshold (score about 0.41);
- **false alarms:** 20 randomly chosen flagged customers who are really honest. This uses the true label, for evaluation only.

**What went wrong first (v2.2, Qwen).** The numbers were right, but the wording overstated weak cases:
- "flagged … with 41% certainty";
- trivial "warning signs" ("use on Tuesdays was 102.53% of usual vs 99.3%");
- "suspicious periods" where nothing changed ("6.34 kWh a day, more than their usual 6.08");
- invented judgements ("indicating a high risk").

For borderline flags, hiding the named periods beat hiding random periods only 55% of the time. The periods were not reliable evidence there.

**Changes (v2.3):**
- **Flag strength.** Each flag is called weak (score < 0.6), moderate (0.6–0.8) or strong (≥ 0.8), with how often such flags were real theft on the validation customers (`14_` saves this):
  - weak: 53%
  - moderate: 74%
  - strong: 90%
  The text says, e.g., "only a weak flag with a score of 42%. In past checks, about 5 in 10 flags this weak were real theft." The validation set is 50/50; in real use, with fewer thieves, these rates would be lower.
- **Warning signs** are only values outside the middle 80% of honest customers. If there are none, the text says no single measurement stands out.
- **The suspicious period** is only named if hiding it moves the LSTM's score clearly (log-odds ≥ 0.3) and at least 3× more than a typical 4-week window. Otherwise the text says no single time period stands out.
- **New checks:**
  - the text must state the flag's strength, and must not call it a different strength;
  - overclaiming words are rejected ("high risk", "clearly", "certainty", "proves", …);
  - months need their year;
  - an actual on-site check must be recommended (a bug let "In past checks…" count as one).

**Results (Qwen2.5-1.5B, 20 customers per group, CPU):**

| Group | Real thieves | Written by Qwen | First try passes | Readability of Qwen's texts (Flesch / grade) | Periods: top > random | Features: top > random |
|---|---|---|---|---|---|---|
| Most confident | 20/20 | 18/20 | 90% | 67 / 8.1 | 20/20 | 20/20 |
| Borderline | 5/20 | 16/20 | 75% | 70 / 7.5 | 11/20 | 20/20 |
| False alarms | 0/20 | 19/20 | 95% | 69 / 7.7 | 14/20 | 20/20 |

Every kept text ends with a full sentence, states the flag strength and recommends an on-site check. Results are in `results/hard_cases_qwen/`.

**Limitation.** A false alarm with a strong score (e.g. 0.92) is still described as a strong flag, because the explanation can only report what the detector saw. It does say that about 1 in 10 strong flags is not theft, and that the warning signs are not proof.

## Error bars: 5 seeds (`15_multi_seed.py`)

Each seed (42–46) changes three things, so the spread covers data sampling as well as training noise:
- which honest customers are sampled for the 50/50 set;
- the train/validation/test split;
- the CNN-LSTM's start weights.

Each test set has 1,446 real customers, and the threshold is tuned on validation only. Run on CPU in the sandbox.

| Model | Accuracy | F1 | Precision | Recall | AUC | MCC |
|---|---|---|---|---|---|---|
| CNN-LSTM | 0.746 ± 0.019 | 0.740 ± 0.020 | 0.760 ± 0.039 | 0.723 ± 0.046 | 0.832 ± 0.017 | 0.494 ± 0.040 |
| LightGBM | 0.706 ± 0.018 | 0.693 ± 0.027 | 0.733 ± 0.060 | 0.669 ± 0.095 | 0.795 ± 0.013 | 0.421 ± 0.036 |
| **Ensemble (decision-maker)** | **0.764 ± 0.021** | **0.764 ± 0.027** | 0.766 ± 0.038 | 0.767 ± 0.073 | **0.851 ± 0.014** | **0.532 ± 0.039** |

(mean ± standard deviation)

- Single seeds range from F1 0.726 to 0.795, so one run can be off by ±0.03. Report the mean ± std.
- The ensemble beats the CNN-LSTM alone on F1, AUC and MCC in **all 5 seeds** (F1 +0.009 to +0.049; AUC +0.011 to +0.024).
- Seed 42 reproduces the earlier single run exactly (LSTM F1 0.729, ensemble F1 0.763).

`11_` and `14_` now take `--seed`; `15_multi_seed.py --seeds 42 43 44 45 46` repeats the whole detector. On a GPU this takes a few minutes.

## Correction: readability scores

The readability scores reported earlier were too high. The scorer counted every "." as a sentence end, including decimal points ("64.04 kWh"), so sentences looked shorter and the text easier than it was. The `textstat` library has the same flaw. `12_explain_hybrid.py` now ends a sentence only at ". ", "! ", "? " or the end of the text, and also reports the Flesch-Kincaid grade level. All saved runs in `results/` were recomputed, and the numbers above are corrected.

| Explanations | Flesch reading ease | Grade level |
|---|---|---|
| First TinyLlama run (raw JSON input) | 41 | 13.7 |
| Template, first version | 49 | 11.7 |
| TinyLlama, narrator v2 / v2.1 | 79 / 75 | 6.1 / 6.8 |
| Qwen, narrator v2.2 (sandbox runs) | 57 | 9.2 |
| **Qwen, final version v2.3** (all 53 texts) | **69** | **7.8** |
| Template, final version | 80 | 4.4 |

(Flesch 60–70 = plain English; 70–80 = fairly easy; below 50 = university level.)

The final explanations read at about 8th-grade level. TinyLlama's later texts scored easier, but most of them had wrong labels (see narrator v2.2).
