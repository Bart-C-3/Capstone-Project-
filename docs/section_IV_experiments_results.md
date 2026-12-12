# IV. EXPERIMENTS AND RESULTS

> **Draft notes for editing** (delete before submitting):
> - Figure placeholders are in [square brackets] with a suggested size. The finished figure files are in `figures/`.
> - Table numbers assume Table 1 is in Related Work, and figure numbers assume Figs. 1–2 are in Methodology. Renumber if your figure order changes; the sample report labels tables "Fig.", so pick one convention.
> - Estimated length: about 3.5 pages including tables and figures.

## A. Testing Environment

The experiments were run in two environments. Development and the first training runs used a Windows desktop with Visual Studio Code, Python 3.12, PyTorch 2.6 with CUDA 12.4, and an NVIDIA GeForce RTX 2060 Super with 8 GB of memory. Most of the results reported in this section were produced in a cloud sandbox with a 4-core CPU, 15 GB of RAM and no GPU. This shows that the system does not depend on specialised hardware.
- The weekly CNN-LSTM trains in about 4–5 seconds per epoch on this CPU, so the full five-seed experiment in Section IV-E took about 30 minutes.
- The language model, Qwen2.5-1.5B-Instruct, needed about one minute per explanation on the CPU. It uses about 3 GB of memory on a GPU.
- The original paper-style LSTM took over 20 minutes per epoch on the CPU, so it was trained for one epoch only (Section IV-C).

All experiments use the SGCC dataset. The balanced evaluation set contains all 3,615 labelled thieves and 3,615 randomly sampled honest customers, split into 4,627 training, 1,157 validation and 1,446 test customers (723 thieves and 723 honest customers). Unless stated otherwise, every reported score is on the 1,446 test customers, all of whom are real. Decision thresholds were tuned on the validation set only, and the test set was used only for the final evaluation. The code, saved results and figures are available in the project's GitHub repository.

## B. Evaluation Metrics

### Detection metrics

Theft is the positive class. TP, TN, FP and FN are the counts of true positives, true negatives, false positives and false negatives.

**i. Accuracy** is the share of all customers classified correctly.

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

**ii. Precision** is the share of flagged customers who really are thieves. In practice, it is the share of site visits that find theft.

$$\text{Precision} = \frac{TP}{TP + FP}$$

**iii. Recall** (sensitivity) is the share of thieves who are flagged.

$$\text{Recall} = \frac{TP}{TP + FN}$$

**iv. Specificity** is the share of honest customers who are not flagged.

$$\text{Specificity} = \frac{TN}{TN + FP}$$

**v. F1 score** is the harmonic mean of precision and recall.

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

**vi. Matthews correlation coefficient (MCC)** uses all four counts and ranges from −1 to 1, where 0 means no better than chance. Unlike F1, it gives a model that flags every customer a score of 0, which is why it is used here to choose the decision threshold.

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$$

**vii. ROC curve and AUC.** The ROC curve plots the true positive rate against the false positive rate at every possible threshold. The area under it (AUC) measures how well the model ranks thieves above honest customers, regardless of the threshold chosen. AUC is also used to select the best training epoch.

### Explanation metrics

**viii. Guardrail pass rate** is the share of the language model's explanations that pass every automatic check, both on the first try and after the one allowed retry. Explanations that fail are replaced by the template.

**ix. Faithfulness (deletion test).** This test asks whether the evidence named in an explanation is the evidence the models actually used.
- For the LSTM, the three highest-ranked 4-week periods are replaced with the customer's typical use and the theft score is recomputed. The same is done for three randomly chosen periods.
- For LightGBM, the three highest-ranked features are set to a typical honest customer's values and compared in the same way with three random features.

If the named evidence drives the decision, hiding it should lower the theft score (measured in log-odds) more than hiding random evidence.

**x. Readability** is measured with the Flesch Reading Ease score (60–70 is plain English; below 50 is university level) and the Flesch-Kincaid grade level. Decimal points were not counted as sentence ends, which matters for text that contains numbers such as "64.04 kWh".

## C. Experiment 1: Fixing the Collapsed LSTM

The first experiment reproduced and repaired the original LSTM, which predicted theft for every customer. Table 2 compares the original model with the corrected variants.

**Table 2.** Single-run results on the test set (1,446 customers, seed 42).

| Run | Model | Input scaling | Accuracy | F1 | AUC | MCC |
|---|---|---|---|---|---|---|
| v1 (original) | Paper Dense-LSTM | Column-wise Min-Max | 0.500 | 0.667 | — | 0.000 |
| G (1 epoch) | Paper Dense-LSTM | log(1 + kWh), standardised; LR 10⁻⁴ | 0.613 | 0.649 | 0.686 | 0.232 |
| D | Weekly CNN-LSTM | Column-wise Min-Max | 0.735 | 0.729 | 0.822 | 0.471 |
| E | Weekly CNN-LSTM | log(1 + kWh), per-customer | 0.709 | 0.694 | 0.780 | 0.420 |
| F | Weekly CNN-LSTM | log(1 + kWh), standardised | 0.720 | 0.692 | 0.796 | 0.447 |

The original model's F1 score of 0.667 looks reasonable, but its specificity is 0. It flagged all 723 honest customers, and its accuracy of 0.500 is what guessing would give on a balanced set. Re-running it confirmed the cause described in Section III-B. Its training loss stayed at 0.6935 (ln 2, the value for random guessing), because column-wise Min-Max scaling had compressed 99.3% of the inputs into a range of 0.05 (Fig. 2). With log scaling and a lower learning rate (run G), the same architecture began to learn within one epoch, reaching an AUC of 0.686.

The weekly CNN-LSTM performed best, with an AUC of 0.822 (run D). It learns even with the original Min-Max scaling, because its batch-normalisation layers rescale the compressed input. The three scaling variants (D, E, F) scored within about 0.04 AUC of each other. Experiment 3 shows that run-to-run variation is of the same size, so this ablation does not separate them. Run D was kept as the default because it scored highest on the validation set. Because the paper model was only trained for one epoch on the CPU, its results are a check that it can learn, not a final score.

## D. Experiment 2: Reproducing the Published 97%

Elshennawy et al. [ref] report 97.01% accuracy and a 97.07% F1 score for an LSTM on SGCC. Their method oversamples the theft class with LoRAS before splitting the data into training and test sets. To test whether this order explains the score, we reproduced their protocol with the weekly CNN-LSTM. SMOTE was used in place of LoRAS, which requires too much memory for this dataset; both create synthetic thieves by combining neighbouring real thieves. The reproduction matched the paper's data sizes exactly: 77,514 customers after oversampling and 15,503 test customers. Table 3 compares the paper's protocol with fair alternatives.

**Table 3.** The same CNN-LSTM evaluated under different protocols.

| Protocol | Test set | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Paper's protocol: oversample, then split | 15,503 rows; 91% of thieves synthetic | 0.937 | 0.937 | 0.978 |
| Paper's protocol, real customers only | 1,446 (balanced) | 0.867 | 0.857 | 0.935 |
| Fair: random 50/50 sample, split first (ours) | 1,446 real | 0.735 | 0.729 | 0.822 |
| Fair: all 42,372 customers, SMOTE on training data only | 8,475 real (8.5% theft) | 0.915 | 0.447 | 0.834 |
| Elshennawy et al. (reported) | 15,503 rows | 0.970 | 0.971 | — |

With nothing changed except the order of oversampling and splitting, the F1 score rose from 0.729 to 0.937, close to the published result. About 91% of the thieves in the paper's test set are synthetic, and each is a blend of real thieves that are also in the training set, so the model is largely recognising near-copies. Even the real thieves in that test set scored higher (F1 0.857), because synthetic blends of them had been added to the training set. We conclude that most of the published 97% comes from the evaluation protocol, not the model.

The last fair protocol uses all 42,372 customers, so the test set has the real-world theft rate of 8.5%. Its AUC (0.834) is slightly higher than on the balanced set, because the model has more training data. Its F1 score drops to 0.447, because with so few thieves, even a small false-positive rate produces many false alarms relative to true thefts. For this reason, results across protocols are compared on AUC, which does not depend on the theft rate.

## E. Experiment 3: Ensemble Detector with Error Bars

A single training run can be misleading, so the detector was evaluated over five random seeds (42–46). Each seed changes three things: which honest customers are sampled, the train/validation/test split, and the network's starting weights. The spread therefore reflects both data sampling and training noise. Table 4 reports the mean and standard deviation over the five runs.

**Table 4.** Test results over five seeds (mean ± standard deviation; 1,446 customers per run).

| Model | Accuracy | F1 | Precision | Recall | AUC | MCC |
|---|---|---|---|---|---|---|
| CNN-LSTM | 0.746 ± 0.019 | 0.740 ± 0.020 | 0.760 ± 0.039 | 0.723 ± 0.046 | 0.832 ± 0.017 | 0.494 ± 0.040 |
| LightGBM | 0.706 ± 0.018 | 0.693 ± 0.027 | 0.733 ± 0.060 | 0.669 ± 0.095 | 0.795 ± 0.013 | 0.421 ± 0.036 |
| **Ensemble** | **0.764 ± 0.021** | **0.764 ± 0.027** | **0.766 ± 0.038** | **0.767 ± 0.073** | **0.851 ± 0.014** | **0.532 ± 0.039** |

The ensemble, which makes every decision in the final system, achieved the best mean score on every metric. It improved on the CNN-LSTM alone in all five runs:
- F1 by 0.009 to 0.049;
- AUC by 0.011 to 0.024;
- MCC by 0.020 to 0.061.

This consistency matters more than the size of the average gain. LightGBM on its own was the weakest model, yet adding it helped every time. This suggests the two models make different mistakes: the CNN-LSTM reads the shape of the usage curve, while LightGBM reads summary features such as zero-use streaks and missing readings. Individual runs ranged from an F1 of 0.726 to 0.795. A single run can therefore differ from the mean by about 0.03, which is why the mean is reported.

[**Fig. 3** here: ROC curves for the ensemble, CNN-LSTM and LightGBM, seed 42 (`figures/fig3_roc.png`). About one-third of a page, half width.]

Fig. 3 shows the ROC curves for the seed-42 run. The ensemble's curve (AUC 0.840) lies above both individual models over most of the range: the CNN-LSTM scores 0.822 and LightGBM 0.784. The marked point is the ensemble at its validation-tuned threshold, which detects 84% of thieves while flagging 36% of honest customers.

[**Fig. 4** here: confusion matrix of the ensemble, seed 42 (`figures/fig4_confusion.png`). About one-quarter of a page; can sit beside Fig. 3.]

Fig. 4 gives the counts behind that point:
- 605 of 723 thieves were flagged (recall 0.837);
- 466 of 723 honest customers were cleared (specificity 0.645);
- 257 honest customers were flagged, so 70% of flags were real thefts (precision 0.702).

The threshold therefore favours catching thieves over avoiding false alarms. A utility could raise it to reduce site visits at the cost of missing more theft. The flag-strength levels in Section III-D give investigators this information for each customer: on the validation set, 53% of weak flags, 74% of moderate flags and 90% of strong flags were real theft.

## F. Experiment 4: Explanation Quality

### 1) Development of the narrator

The narrator went through several versions. Each was tested on 20 flagged customers, and its texts were read by hand as well as checked automatically. Table 5 summarises the changes; each version fixed errors the previous one let through.

**Table 5.** Narrator versions and their results (20 flagged customers each).

| Version | Language model | Texts kept from the LLM | Main problem found |
|---|---|---|---|
| v1: evidence given as raw JSON | TinyLlama-1.1B | 20/20 passed the number checks; none usable | Described the JSON file instead of the customer; invented facts (e.g. a location); every text cut off; grade level 13.7 |
| v2: evidence given as plain fact sentences | TinyLlama-1.1B | 9/20 | Plain English, but wrong "more/less" claims |
| v2.1: direction words added to the facts | TinyLlama-1.1B | 19/20, but 14 with values under the wrong label | Correct numbers attached to the wrong label |
| v2.1, same prompt | Qwen2.5-1.5B | 12/20, 1 with a wrong label | Dates written without the year |
| v2.2: label checks, targeted retry | Qwen2.5-1.5B | 11/20 → 16/20 after allowing "significantly" for gaps of 10% or more | All kept texts checked by hand and correct |
| v2.3: flag strength, honest weak cases | Qwen2.5-1.5B | 18/20 (confident flags) | Final version (Table 6) |

The first version showed why the guardrails are needed. It passed the number and date checks 95% of the time on the first try, yet none of its texts were usable. They described the structure of the input file and included invented details, such as a customer location, that a number check cannot catch. Later versions added checks for these errors and gave the model short fact sentences instead of raw data.

The comparison of the two language models was decisive. Given the same prompt and checks, TinyLlama produced fluent text, but 14 of its 19 kept explanations contained a correct number under the wrong label. For example, it wrote "In the last 90 days they used 156.13 kWh a day", where 156.13 kWh was the customer's overall average. Qwen made this error in 1 of 12 kept texts. A reader cannot detect such errors, so Qwen2.5-1.5B was adopted, even though TinyLlama had been chosen at the start to match the LLM-based detection work of Alkhanafseh et al. [ref].

### 2) Final results on confident, borderline and false-alarm cases

An explanation system should stay honest when the detector is unsure or wrong, not only when it is confident. The final version was therefore evaluated on three groups of 20 flagged test customers:
- the most confident flags;
- the flags closest to the decision threshold (borderline);
- randomly chosen false alarms (honest customers who were flagged).

Table 6 reports the results.

**Table 6.** Final narrator (v2.3, Qwen2.5-1.5B) by group of flagged customers.

| Group | Real thieves | Written by LLM | Passed on first try | Readability of LLM texts (Flesch / grade) | Periods: top beats random | Features: top beats random |
|---|---|---|---|---|---|---|
| Most confident flags | 20/20 | 18/20 | 90% | 67 / 8.1 | 20/20 | 20/20 |
| Borderline flags | 5/20 | 16/20 | 75% | 70 / 7.5 | 11/20 | 20/20 |
| False alarms | 0/20 | 19/20 | 95% | 69 / 7.7 | 14/20 | 20/20 |

**Coverage.** The language model wrote 53 of the 60 explanations, and the template wrote the remaining 7. Every final text passed all checks: each ends with a complete sentence, states the strength of the flag and recommends an on-site check. The most common reasons for a rejection were:
- a value given for a label that did not match the evidence (e.g. a wrong number for missing readings);
- leaving out every warning-sign value;
- naming a month without its year.

**Faithfulness.**
- **Warning signs:** the features named in the explanations passed the deletion test for all 60 customers. Resetting the top three features lowered LightGBM's theft log-odds by 2.84 on average for confident flags, against 0.19 for three random features (1.43 against 0.15 for borderline flags, and 1.32 against −0.01 for false alarms).
- **Suspicious periods:** for confident flags, hiding the named periods lowered the LSTM's log-odds by 1.20 on average, against −0.08 for random periods (20 of 20 customers). For borderline flags, the named period beat a random period in only 11 of 20 customers. Hiding any period changed the score by a similar amount (1.53 against 1.10), so no single period stood out.

This finding led to a design rule in the final version: a suspicious period is only named when it clearly stands out from the customer's other periods. Otherwise the explanation says that no single time period stands out.

**Readability.** The language model's explanations scored a Flesch Reading Ease of 68.6 on average (grade 7.8), which is plain English, against 40.5 (grade 13.7) for the first version. The template's texts scored 79.8 (grade 4.4), because they use short, rigid sentences.

**Honesty for weak and wrong flags.** All borderline and weak flags were described as weak, with how often such flags were real theft ("about 5 in 10"). The 20 false alarms were described as warning signs that need an on-site check, not as proof. However, the three false alarms with strong scores (up to 0.92) were still described as strong flags. The explanation can only report what the detector saw, and it states that about 1 in 10 strong flags is not theft.

[**Fig. 5** here: two example explanations, quoted word for word in text boxes: one strong flag and one weak flag. About one-third to one-half of a page. Suggested texts below.]

> **Strong flag** (customer 0D59…, score 0.99, real thief): "This customer has been flagged as a possible electricity thief, with a strong score of 99%. In past checks, about 9 in 10 flags this strong were real theft. The most suspicious time was 2014-05-21 to 2014-06-17, when the customer used 63.44 kWh a day, significantly less than their usual 107.37 kWh. The highest daily use was 255.37 kWh, much higher than a typical honest customer's 21.97 kWh. […] These are warning signs, not proof, so someone should check the meter on site."
>
> **Weak flag** (customer 8E27…, score 0.42, real thief): "This customer has been flagged as a possible electricity thief, but it is only a weak flag with a score of 42%. In past checks, about 5 in 10 flags this weak were real theft. No single time period stands out. The main warning sign is a day-to-day similarity score of 0.95 for this customer, which is higher than the 0.77 of a typical honest customer. These are warning signs, not proof, so someone should check the meter on site before drawing any conclusion."

Fig. 5 shows the difference in tone between a strong and a weak flag. Both explanations use only numbers from the evidence, and both end with the same recommendation for an on-site check.

## G. Discussion and Limitations

The results support the main design choice: the models make the decision, and the language model only explains it, under automatic checks. The detector's scores are reported on real customers with error bars. Every number in an explanation is checked against the evidence, and the evidence itself was confirmed by the deletion test. Several limitations remain:
- **Imputation.** Missing readings were filled by linear interpolation with a missing-day indicator, not the Random Forest/Prophet imputation used earlier in the project. That method could not be run in reasonable time in the cloud environment, and its saved output depended on the biased sampling described in Section III-A.
- **Paper model.** The paper-style LSTM was trained for only one epoch on a CPU, so its result in Table 2 shows that it can learn, not how well.
- **Flag-strength rates.** The hit rates for each flag strength were measured on a balanced validation set. At a realistic theft rate of 8.5%, the share of flags that are real theft would be lower.
- **Confident false alarms.** An explanation cannot reveal that a confident flag is wrong. It reports what the detector saw, with the caveat that strong flags are wrong about 1 time in 10.
- **Dataset bias.** Many of the most confident flags are very large consumers, and "high usage" is often the top warning sign. This reflects how the SGCC labels are distributed and may not hold for other utilities.
- **No human evaluation.** Readability was measured with a formula, not with investigators. *(If you run the human evaluation, report it here instead.)*
- **One dataset.** All results are on the SGCC dataset, which records daily totals only.
