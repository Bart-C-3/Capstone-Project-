# Report outline: Explainable LLM-Based Electricity Theft Detection

A guide for writing the ~10-page capstone report. It follows the required sections and the style of the sample report (Lingen, Spring 2024):
- numbered sections (I, II, III…) with lettered subsections (A, B, C…);
- one-paragraph abstract;
- a literature review that covers one paper per subsection and ends in a comparison table;
- results that open with the testing environment and metric formulas;
- IEEE-style numbered references.

Every number below comes from this project's runs. The **Source** lines say where to find it in the repo (`README_hybrid.md`, `results/`), so you can check it before using it.

**Suggested page budget (about 10 pages plus references)**

| Section | Pages |
|---|---|
| Title page | own page, not counted |
| Abstract | 0.3 |
| I. Introduction | 1.25 |
| II. Related Work | 1.5 (including a comparison table) |
| III. Methodology | 2.5 (1–2 figures) |
| IV. Experiments and Results | 3.5 (4–5 tables, 2–3 figures) |
| V. Conclusion | 0.5 |
| VI. References | about 1 (not counted) |

---

## Title page

Pick one title, or adapt one:
1. *Explainable Electricity Theft Detection: A Hybrid Deep Learning Detector with a Guardrailed LLM Narrator*
2. *Detect, Then Explain: Combining a CNN-LSTM Ensemble and a Small Language Model for Transparent Electricity Theft Detection*
3. *Hybrid LSTM–LLM Electricity Theft Detection with Faithful Plain-English Explanations*

Below the title: name, SUNY Poly email, institution and city, as in the sample.

---

## Abstract (about 150–200 words, one paragraph)

Write it last. One or two sentences per point, in this order:

1. **Problem.** Electricity theft (non-technical loss) costs utilities money. Machine-learning detectors flag suspicious customers but are black boxes, so inspectors cannot see *why* a customer was flagged.
2. **Approach.** A hybrid system on the SGCC smart-meter dataset (42,372 customers, 1,034 days):
   - a weekly CNN-LSTM averaged with a LightGBM model makes every theft decision;
   - a small LLM (Qwen2.5-1.5B-Instruct) only turns the models' evidence into plain English;
   - guardrails reject any text with wrong numbers, wrong labels or overclaiming.
3. **Key results:**
   - F1 0.764 ± 0.027 and AUC 0.851 ± 0.014 over 5 seeds on held-out real customers;
   - the ensemble beats the LSTM alone in all 5 seeds;
   - 53 of 60 explanations were written by the LLM; all 60 final texts passed the checks;
   - the evidence named in the texts was confirmed as what the models used (60/60 for features).
4. **Second finding.** A published LSTM reports 97% accuracy because it oversamples before splitting. Reproducing that protocol gives F1 0.937, while a fair split gives about 0.73.
5. **Takeaway.** Separating *deciding* from *explaining*, plus strict guardrails, gives explanations that are readable and faithful.

---

## I. Introduction (about 1.25 pages)

Mirror the sample: A–D subsections, ending with a bulleted contribution list and a "rest of this paper" paragraph.

### A. Electricity Theft and Non-Technical Losses
- What electricity theft is: meter tampering, bypassing, manipulated readings. It is one part of non-technical losses.
- Why it matters: lost revenue for utilities, higher prices for honest customers, safety risks.
- Smart meters now record daily consumption for every customer. That makes data-driven detection possible, but inspections are costly, so flags must be accurate *and* justified.
- *Cite:* background sources on non-technical losses; the Elshennawy et al. paper's introduction cites several you can reuse.

### B. Dataset
- **SGCC dataset** (State Grid Corporation of China), public on GitHub.
  - 42,372 customers; daily kWh from 2014-01-01 to 2016-10-31 (1,034 days).
  - 3,615 labelled thieves (8.5%) and 38,757 honest customers.
- Challenges to state up front:
  - **Class imbalance.**
  - **Missing readings:** about 260–325 missing days per customer on average.
  - **Extreme outliers:** up to about 800,000 kWh in one day in the full dataset (640,000 among the training customers); only 6 customers have readings above 100,000 kWh.
- *Source:* `README_hybrid.md`; `01_download_data.py`.

### C. Current Work and Its Gaps
- Deep learning detectors on SGCC report very high accuracy, e.g. Elshennawy et al. (2025) with 97% for an LSTM.
- LLM-based detection has been tried: Alkhanafseh et al. fine-tuned TinyLlama to classify (accuracy ≈ 0.809, F1 ≈ 0.805).
- Two gaps:
  1. Reported scores can depend on the evaluation protocol.
  2. Detectors rarely explain their decisions in a form a non-technical inspector can use. Using an LLM *as the classifier* also mixes up decision and explanation.

### D. Contribution
One sentence of lead-in, then bullets like the sample:
- We diagnose why a paper-style LSTM collapsed to predicting "theft" for every customer, and fix it. The causes were feature scaling and checkpoint selection.
- We show that the 97% reported by a recent SGCC paper comes from oversampling before the train/test split. We quantify the gap: F1 0.937 versus about 0.73 on a fair split.
- We build a hybrid system in which a CNN-LSTM + LightGBM ensemble makes every decision and a small LLM only narrates the evidence.
- We design guardrails that check every number, label, comparison and claim of strength in the LLM's text, with a template fallback.
- We evaluate detection (5 seeds) and explanation (faithfulness tests, readability, hard cases) separately.

Close with: "The rest of this paper is organized as follows. Section II reviews related work… Section III… Section IV… Section V concludes."

---

## II. Related Work (about 1.5 pages)

The sample gives each paper one subsection (title in italics) and a short paragraph: what they did, the dataset, the result, a limitation. It ends with a comparison table. Aim for 5–7 papers.

### Suggested subsections

**A. Wide and Deep CNN for Electricity Theft Detection (Zheng et al., 2018)**
- The SGCC dataset's origin paper. It reshapes daily data into weeks; a "wide" part learns global features and a "deep" CNN learns weekly patterns.
- It is the motivation for our weekly CNN-LSTM.

**B. An Efficient Electricity Theft Detection Based on Deep Learning (Elshennawy et al., 2025)**
- CNN and LSTM models on SGCC, with mode imputation, Min-Max scaling to [-1, 1] and LoRAS oversampling. It reports 97.01% accuracy and 97.07% F1.
- Limitation: oversampling happens *before* the 80/20 split (their Algorithm 1 and Fig. 3), so about 91% of test thieves are synthetic. There are no results on real customers only. The paper's own CNN/LSTM figures and Table 3 give the numbers.

**C. LLM-Based Electricity Theft Detection (Alkhanafseh et al., IEEE TPEC 2026)**
- TinyLlama fine-tuned on engineered features as the classifier: accuracy ≈ 0.809, F1 ≈ 0.805.
- Contrast with our design: here the LLM decides; in ours it only explains.

**D. Hybrid feature-fusion approaches (e.g. Huang et al., 2024, Energies; LSTM-TCN on SGCC)**
- Multi-level temporal features fused for classification; reports about 94.7% accuracy.

**E. Ensembles and gradient boosting for theft detection** (e.g. XGBoost-based detectors)
- Boosting on hand-crafted features is a strong tabular baseline, which motivates our LightGBM half.

**F. Explainability methods**
- SHAP (Lundberg & Lee, 2017), with TreeSHAP for tree models, and occlusion-style attribution (Zeiler & Fergus, 2014).
- These give *faithful* evidence but are not readable by non-experts. LLMs are readable but can hallucinate (Ji et al., 2023), which motivates using both with guardrails.

**G. Data leakage in ML evaluation** (Kaufman et al., 2012)
- Why oversampling or preprocessing before splitting inflates results.

### Table 1: comparison of related work
Like the sample's Fig. 1 table.

| | Zheng 2018 | Elshennawy 2025 | Alkhanafseh 2026 | Huang 2024 | **Ours** |
|---|---|---|---|---|---|
| Model | Wide & Deep CNN | CNN / LSTM | TinyLlama classifier | LSTM-TCN | CNN-LSTM + LightGBM ensemble, LLM narrator |
| Reported result | AUC ≈ 0.78–0.79 *(check)* | Acc 97.0 / F1 97.1 | Acc 80.9 / F1 80.5 | Acc 94.7 | F1 76.4 ± 2.7, AUC 85.1 ± 1.4 |
| Test set real customers only? | *(check)* | No (≈91% synthetic thieves) | *(check)* | *(check)* | Yes |
| Plain-English explanation | No | No | No | No | Yes, checked |

Values marked *(check)* must be confirmed from each paper before use.

---

## III. Methodology (about 2.5 pages)

Describe *what was built and why*. Numbers mostly go in Section IV.

### A. Dataset and Preprocessing
- **Columns:** CONS_NO, FLAG and daily readings; dates are sorted chronologically.
- **Balanced evaluation set.** All 3,615 thieves plus 3,615 honest customers sampled **at random**, giving 7,230 customers.
- **Split:** stratified 80/20 train/test, then 80/20 train/validation: 4,627 / 1,157 / 1,446 customers.
- **Missing values:** filled by linear interpolation, plus a 0/1 "missing" channel per day.
- **Leakage finding (worth its own short paragraph).**
  - The project's original undersampling (`02_preprocess.py`) kept the honest customers with the *fewest* missing days. Honest customers then averaged about 2 missing days against about 325 for thieves.
  - The missing-day count alone then predicts the label with AUC 0.963 (0.569 on the full data).
  - We therefore sample honest customers at random.
- *Figure 1* (`figures/fig1_kwh_examples.png`): one honest customer and one labelled thief, with the thief's most suspicious period shaded. Worth a sentence: that period comes right after a ~10-month gap in readings, when usage restarts much higher.

### B. Why the First LSTM Failed
- The paper-style model: Dense(4096) → reshape to 256×16 → LSTM(100) → LSTM(1024) → Dense(100) → output.
- **It predicted "theft" for every customer:** accuracy 0.500, F1 0.667, specificity 0.
- **Cause 1: scaling.**
  - Column-wise Min-Max to [-1, 1] on raw kWh, where a few readings reach hundreds of thousands of kWh.
  - 99.3% of all scaled values fall between -1.00 and -0.95 (median -0.999), so the input is nearly constant. **Use Fig. 2 (`figures/fig2_scaling.png`) here.**
  - Training loss stayed at 0.6935, which is ln 2, i.e. chance.
- **Cause 2: checkpoint selection by F1.** On a 50/50 set an all-theft model already scores F1 = 0.667.
- **Fix:** select checkpoints by validation AUC, tune the threshold on validation MCC, and use a better scaling or architecture (next subsection).

### C. Detector: Weekly CNN-LSTM + LightGBM Ensemble
1. **Weekly CNN-LSTM** (about 71k parameters):
   - fold 1,034 days into 148 weeks × 7 days, plus the missing-day channel;
   - two Conv1d layers + BatchNorm, a bidirectional LSTM(64), mean+max pooling, then a dense classifier;
   - BatchNorm re-stretches squashed inputs.
2. **LightGBM** on about 60 readable per-customer features:
   - average / highest / median use, zero-use streaks, missing readings, largest one-day drop;
   - day-to-day and week-to-week similarity, yearly trend;
   - last-90-days use, monthly and weekday profiles relative to the customer's own average.
3. **Ensemble = 0.5 × LSTM + 0.5 × LightGBM.** The threshold is tuned on validation (best MCC). **This ensemble makes every decision.**
4. **Training details:** AdamW, LR 1e-3, batch 64, up to 40 epochs, early stopping on validation AUC, gradient clipping 1.0.

- *Figure 2: system architecture diagram.* Meter data → (CNN-LSTM ‖ LightGBM) → average → decision → evidence extractor → LLM → guardrails → explanation / template fallback. You can adapt your poster diagram.

### D. Evidence Extraction
1. **Suspicious period (from the LSTM):** occlusion.
   - Each 4-week window is replaced by the customer's median and the LSTM is re-scored; the window whose removal lowers the theft log-odds most is the suspicious period.
   - It is only reported if the drop is ≥ 0.3 and ≥ 3× a typical window's.
2. **Warning signs (from LightGBM):** per-feature contributions (SHAP values computed by LightGBM).
   - Only features outside the middle 80% of honest customers count as warning signs.
3. **Flag strength:** weak (< 0.6), moderate (0.6–0.8) or strong (≥ 0.8). Each comes with how often flags of that strength were real theft on validation customers (53% / 74% / 90%).
4. All of this goes into an **evidence JSON**. It is then turned into short plain *fact sentences*, which already contain the direction ("…much higher than a typical honest customer").

### E. LLM Narrator and Guardrails
- **Model:** Qwen2.5-1.5B-Instruct, greedy decoding, max 260 new tokens.
  - The prompt has rules plus two worked examples (one strong flag, one weak flag).
  - The LLM sees **only the fact sentences**, never the raw data or the decision logic. It cannot change the decision.
- **Guardrails.** A text is rejected if:
  - a number or date is not in the evidence;
  - a label carries the wrong value ("last 90 days" followed by the overall average);
  - a "more / less than" or "twice" claim is false for its numbers;
  - "significantly / far / much" is used for gaps under 10%;
  - it contradicts the decision;
  - it uses overclaiming words ("high risk", "certainty", "proves");
  - it doesn't state the flag strength or recommend an on-site check;
  - it describes the data file or invents facts.
- **Retry and fallback.** One retry tells the model *exactly* why it was rejected. If that fails too, a fixed template writes the text, so every final output is faithful.
- *Table (optional):* the guardrail checks, each with one real example of an error it caught. Real examples are in `results/first_tinyllama_run/`, `second_tinyllama_run/` and `third_run_*`.

---

## IV. Experiments and Results (about 3.5 pages)

### A. Testing Environment
- **Local:** Windows, VS Code, Python 3.12, PyTorch 2.6 + CUDA 12.4, NVIDIA RTX 2060 Super (8 GB).
- **Cloud sandbox:** 4-core CPU, no GPU, used for most reported runs. Qwen took about 1 minute per explanation on CPU.
- Code and results are in the GitHub repo; give the link and name the scripts (`11_`–`15_`).

### B. Evaluation Metrics
Like the sample, give each metric a one-line definition and its formula:
- Accuracy, Precision, Recall (sensitivity), Specificity, F1.
- **MCC:** explain why. It is robust to imbalance and penalises the all-theft model (MCC = 0).
- **ROC-AUC:** independent of the threshold; used for checkpoint selection.

Explanation metrics:
- **Guardrail pass rate:** the share of LLM texts kept.
- **Faithfulness (deletion test):** hide or reset the top-3 named periods or features versus 3 random ones. If the named evidence is what the model used, the theft score should drop more for the top items.
- **Readability:** Flesch Reading Ease (60–70 = plain English) and Flesch-Kincaid grade level. The final LLM explanations score about 69, roughly 8th grade, against 41 (grade 13.7) for the first TinyLlama run. Mention that decimal points must not count as sentence ends; a common scorer bug that overstates readability.

### C. Experiment 1: Fixing the Collapsed LSTM (ablation)
**Table 2: single-seed ablation** (test set, 1,446 real customers). *Source:* `results/raw/ablation_results.csv`, README "Detector results".

| Run | Model | Scaling | Test F1 | Test AUC |
|---|---|---|---|---|
| v1 original | paper Dense-LSTM | column Min-Max | 0.667 (all theft) | — |
| G (1 epoch) | paper Dense-LSTM | log1p + global z, LR 1e-4 | 0.649 | 0.686 |
| D | weekly CNN-LSTM | column Min-Max | 0.729 | 0.822 |
| E | weekly CNN-LSTM | log1p + per-customer z | 0.694 | 0.780 |
| F | weekly CNN-LSTM | log1p + global z | 0.692 | 0.796 |

- Point out: the paper model learns once scaling is fixed. The paper model was only run for 1 epoch on CPU; say so.

### D. Experiment 2: Reproducing the Paper's 97%
**Table 3: protocol comparison.** *Source:* README "Why the paper reports 97%"; `results/protocol_*`.

| Protocol | Test set | Acc | F1 | AUC |
|---|---|---|---|---|
| Paper (oversample, then split) | 15,503 rows, 91% of thieves synthetic | 0.937 | 0.937 | 0.978 |
| Paper, real customers only (50/50) | 1,446 | 0.867 | 0.857 | 0.935 |
| Fair 50/50 (ours) | 1,446 real | 0.735 | 0.729 | 0.822 |
| Fair, all 42k customers, SMOTE on train only | 8,475 real (8.5% theft) | 0.915 | 0.447 | 0.834 |
| Elshennawy et al. (reported) | 15,503 | 0.970 | 0.971 | — |

Key points:
- The same model goes from F1 0.73 to 0.94 only by changing the order of oversampling and splitting.
- Our reproduction matches the paper's sizes exactly (77,514 rows; 15,503 test).
- Even real test thieves score higher under the paper's protocol: synthetic blends of them end up in training.
- On the imbalanced test set, F1 drops because precision drops. Compare on AUC.
- Note: SMOTE replaced LoRAS (LoRAS needs too much memory). Both create synthetic thieves by blending neighbouring real thieves.

### E. Experiment 3: Ensemble Detector with Error Bars
**Table 4: 5 seeds** (seeds 42–46; each changes the sampled honest customers, the split and the start weights). *Source:* `results/multi_seed/summary.json`.

| Model | Accuracy | F1 | AUC | MCC |
|---|---|---|---|---|
| CNN-LSTM | 0.746 ± 0.019 | 0.740 ± 0.020 | 0.832 ± 0.017 | 0.494 ± 0.040 |
| LightGBM | 0.706 ± 0.018 | 0.693 ± 0.027 | 0.795 ± 0.013 | 0.421 ± 0.036 |
| **Ensemble** | **0.764 ± 0.021** | **0.764 ± 0.027** | **0.851 ± 0.014** | **0.532 ± 0.039** |

- The ensemble beats the CNN-LSTM in all 5 seeds on F1 (+0.009 to +0.049), AUC and MCC.
- Single seeds range from F1 0.726 to 0.795, which is why mean ± std is reported.
- *Figure 3* (`figures/fig3_roc.png`): ROC curves for the ensemble (AUC 0.840), CNN-LSTM (0.822) and LightGBM (0.784) on the seed-42 test set, with the ensemble's chosen threshold marked.
- *Figure 4* (`figures/fig4_confusion.png`): the ensemble's confusion matrix (466 TN, 257 FP, 118 FN, 605 TP; F1 0.763).

### F. Experiment 4: Explanation Quality
**Table 5: how the narrator improved.** This is a strong part of the story; each version fixed the errors the previous one let through. *Source:* README narrator sections; `results/*_run*`.

| Version | LLM | Texts kept from LLM | What went wrong / what changed |
|---|---|---|---|
| v1 (raw evidence JSON) | TinyLlama-1.1B | 19/20 passed number checks, **0/20 usable** | Described the JSON file; invented facts ("New York"); readability 41 (grade 13.7) |
| v2 (plain fact sentences) | TinyLlama | 9/20 | Plain English; still wrong more/less claims |
| v2.1 (direction words in facts) | TinyLlama | 19/20, but 14 with wrong labels | Correct numbers under the wrong label |
| v2.2 (label checks) | Qwen2.5-1.5B | 11/20 → 16/20 at the 10% rule | All kept texts hand-checked correct |
| v2.3 (flag strength, hard cases) | Qwen2.5-1.5B | 18/20 | Final version |

**Table 6: final results by group** (Qwen, v2.3). *Source:* `results/hard_cases_qwen/`.

| Group | Real thieves | Written by LLM | First try passes | Readability of LLM texts (Flesch / grade) | Periods: top > random | Features: top > random |
|---|---|---|---|---|---|---|
| Most confident flags | 20/20 | 18/20 | 90% | 67 / 8.1 | 20/20 | 20/20 |
| Borderline flags | 5/20 | 16/20 | 75% | 70 / 7.5 | 11/20 | 20/20 |
| False alarms | 0/20 | 19/20 | 95% | 69 / 7.7 | 14/20 | 20/20 |

- *Figure 5: two example explanations* side by side, a strong flag and a weak one. Take them from `results/hard_cases_qwen/top/explanations.md` and `…/borderline/explanations.md`.
- Discussion points:
  1. Feature evidence is faithful in all 60 cases.
  2. Period evidence is reliable for strong flags but weak for borderline ones, which is why the period is only named when it clearly matters.
  3. For weak flags, the text states "only a weak flag… about 5 in 10 flags this weak were real theft".
  4. Qwen produced far fewer wrong labels than TinyLlama (1/12 vs 14/19 kept texts).

### G. Discussion and Limitations
This could also go at the end of Section IV. Be upfront; graders value it.
- Sandbox runs used linear interpolation, not the project's RF/Prophet imputation.
- The paper's Dense-LSTM was only trained for 1 epoch on CPU.
- Flag-strength hit rates come from a 50/50 validation set; they would be lower at realistic theft rates.
- A confidently wrong flag is still described as "strong", because the explanation reports what the model saw.
- No human evaluation yet (or report it here if you do one).
- SGCC labels favour large consumers: many top flags are very high users, a possible dataset bias.

---

## V. Conclusion (about 0.5 page)

Like the sample: one paragraph summarising, a final comparison table, then future work.
- **Summary:**
  - the collapse was diagnosed and fixed;
  - the paper's 97% was shown to depend on its protocol;
  - the ensemble reaches F1 0.764 ± 0.027 and AUC 0.851 ± 0.014 on real customers;
  - the narrator gives plain-English, guard-checked explanations, with 53 of 60 written by the LLM and evidence confirmed as faithful.
- **Table 7: final comparison** (like the sample's Fig. 22): CNN-LSTM alone vs ensemble (5-seed means), plus one row for explanation results.
- **Future work:**
  - a human evaluation with inspectors;
  - calibrating hit rates to realistic theft rates;
  - full GPU runs of the paper model;
  - larger or fine-tuned narrators;
  - testing on other datasets;
  - showing explanations in an inspector-facing tool.

---

## VI. References (IEEE style, numbered in order of first citation)

Verify each entry's details (authors, year, volume, pages, DOI) before submitting.

**Datasets and papers you used directly**
- Z. Zheng, Y. Yang, X. Niu, H.-N. Dai, Y. Zhou, "Wide and deep convolutional neural networks for electricity-theft detection to secure smart grids," *IEEE Trans. Industrial Informatics*, vol. 14, no. 4, pp. 1606–1615, 2018.
- SGCC dataset: henryRDlab, "ElectricityTheftDetection," GitHub, https://github.com/henryRDlab/ElectricityTheftDetection
- N. M. Elshennawy, D. M. Ibrahim, A. M. Gab Allah, "An efficient electricity theft detection based on deep learning," *Scientific Reports*, vol. 15, art. 12866, 2025, doi: 10.1038/s41598-025-93140-z.
- Alkhanafseh et al., "LLM-Based Electricity Theft Detection," IEEE TPEC 2026 (full details from the PDF).

**Methods**
- S. Hochreiter, J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, 1997.
- G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 2017.
- S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017 (SHAP).
- M. D. Zeiler, R. Fergus, "Visualizing and understanding convolutional networks," *ECCV*, 2014 (occlusion).
- S. Ioffe, C. Szegedy, "Batch normalization," *ICML*, 2015.
- N. V. Chawla et al., "SMOTE: Synthetic minority over-sampling technique," *JAIR*, vol. 16, 2002.
- S. Bej et al., "LoRAS: An oversampling approach for imbalanced datasets," *Machine Learning*, vol. 110, pp. 279–301, 2021.

**LLMs and explainability**
- Qwen Team, "Qwen2.5 technical report," arXiv:2412.15115, 2024.
- P. Zhang et al., "TinyLlama: An open-source small language model," arXiv:2401.02385, 2024.
- Z. Ji et al., "Survey of hallucination in natural language generation," *ACM Computing Surveys*, 2023.
- C. Rudin, "Stop explaining black box machine learning models for high stakes decisions…," *Nature Machine Intelligence*, 2019 (optional, for motivation).

**Evaluation**
- S. Kaufman, S. Rosset, C. Perlich, "Leakage in data mining," *ACM TKDD*, 2012.
- D. Chicco, G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy," *BMC Genomics*, 2020.
- R. Flesch, "A new readability yardstick," *Journal of Applied Psychology*, 1948.

---

## Figures and tables checklist

| # | What | Status / where to get it |
|---|---|---|
| Fig. 1 | Example kWh curves (honest vs theft) | **Done:** `figures/fig1_kwh_examples.png` |
| Fig. 2b | System architecture diagram | Adapt the poster diagram (renumber figures in order of use) |
| Fig. 2 | Why v1 collapsed: Min-Max squashing vs log scaling | **Done:** `figures/fig2_scaling.png` (Methodology B) |
| Fig. 3 | ROC curves: ensemble vs LSTM vs LightGBM | **Done:** `figures/fig3_roc.png` |
| Fig. 4 | Confusion matrix | **Done:** `figures/fig4_confusion.png` |
| Fig. 5 | Two example explanations (strong, weak) | Copy from `results/hard_cases_qwen/` |
| Table 1 | Related-work comparison | Above; fill in *(check)* cells |
| Tables 2–6 | Ablation, protocol, 5 seeds, narrator versions, final explanation results | Numbers above |
| Table 7 | Final comparison | Section V |

## Writing tips drawn from the sample
- Use "we" and short declarative sentences; explain each metric before showing it.
- Every table and figure gets a numbered caption ("Fig. 3. ROC curves for…") and is referred to in the text before it appears.
- In Related Work, end each paper's paragraph with its limitation; that sets up your contribution.
- In Results, after each table, write two or three sentences saying what it shows. Don't leave numbers to speak for themselves.
- Keep the system's guiding principle visible throughout: **the models decide; the LLM only explains, and is checked.**

All finished figures are in `figures/` as PNG (300 dpi, for Word) and PDF (vector, for LaTeX). `scripts/16_make_figures.py` regenerates them from your own run: `py 16_make_figures.py --run-dir data\lstm-hybrid-v2\raw\<run>`.
