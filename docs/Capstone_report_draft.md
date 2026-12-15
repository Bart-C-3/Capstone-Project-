---
title: "Explainable *Hybrid LSTM–LLM* Electricity Theft Detection"
author: "Bart Casabona, casabob@sunypoly.edu — State University of New York Polytechnic Institute, Utica, NY 13502, United States"
---

> **How to read this draft (delete before submitting):**
>
> - **Yellow highlight** = a small edit to your existing text: a typo, a broken sentence or a factual correction. Each one is also listed in the change log at the end.
> - **Related Work** (after your opening two sentences), **Experiments and Results** and **Conclusion** are new text, so they are not highlighted.
> - **[Bracketed bold notes]** mark where a figure goes and roughly how much space it needs. Finished figures are in the repo's `figures/` folder.
> - The Abstract is still a placeholder. Figure 6 is inserted; the other figures are still placeholders.

# Abstract

**[Abstract to be added. A draft was written earlier in the project and can be inserted once the results section is final.]**

# [Introduction]{.mark}

Electricity theft, often referred to as “non-technical losses” by utilities providers, is a growing global epidemic costing providers billions in losses per year. Traditionally electricity theft involves tampering with smart meters and bypassing or [altering]{.mark} readings captured by the meters. According to Dianne Plummer, a journalist for Forbes magazine, annual losses in the United States range between \$1.6 billion and \$6 billion in 2025 [[1]]{.mark}. [Globally, electric utilities lose]{.mark} roughly \$89.3 billion to \$101.2 billion annually to electricity theft and related “non-technical losses”. Beyond the extreme financial repercussions utilities providers use meter data to allocate power to local grids. Users artificially lowering their readings can result in weaker local grids causing brown outs and other service issues. With advancements in smart meter technology, these meters can capture daily readings from customers and relay that back to the utilities companies. This allows for data driven detection methods to catch electricity thieves. Companies can use machine learning models to cluster customers with other customers in similar climates, building size, and usage. Comparing a suspected thief's readings to others in the cluster can allow the model to determine if the customer is a thief or not. However, these methods are [limited,]{.mark} as the models are black boxes in which investigators cannot see why a customer was flagged and only the binary output of the model’s prediction. Along with the time consumed trying to understand why a customer was flagged, site visits are costly and time consuming. While these models are fairly accurate they cannot justify their reasoning. By using a hybrid approach of deep learning models for data computation and large language models to explain why customers are being flagged, a more efficient and reasonable detection system has been created.

In order to bring this idea to a reality a real set of customer data was needed. The SGCC dataset (State Grid Corporation of China) was selected as it is the industry standard dataset for electricity theft detection testing. The dataset contains 42,372 customers; daily kWh from 2014-01-01 to 2016-10-31 (1,034 days) with 3,615 labelled thieves (8.5%) and 38,757 honest customers. The SGCC dataset can be found publicly on GitHub [[2]]{.mark}. Unfortunately the dataset comes with a few challenges for researchers particularly using LLMs. The dataset suffers from [a severe class imbalance]{.mark} and about 260–325 missing days per customer on average. In addition there are extreme outliers in the data set that skew the ai model’s ability to accurately determine customer thefts.

This strategy takes inspiration from multiple contemporary works. Many of the deep learning detectors used on the SGCC dataset performed incredibly well with accuracy ratings in the upper 80s and lower 90s. LLM-based detection has been tried, although far more scarce than deep learning detectors, using fine-tuned TinyLlama to classify which saw scores hovering around 80%. These works are not perfect as they heavily depend on the evaluation protocol which can vary considerably between projects. Additionally, very few to none of these detectors have been able to explain their findings in a non-technical manner.

The key contribution made by this work is developing a detector with the ability to explain in basic terms the decisions made and the reasons behind them. Other contributions from this work include:

- Proving that the 97% reported by a recent SGCC paper comes from oversampling before the train/test split and quantifying the gap: F1 0.937 versus about 0.73 on a fair split.
- Building a hybrid system in which a CNN-LSTM + LightGBM ensemble makes every decision and a small LLM only narrates the evidence.
- Designing guardrails that check every number, label, comparison and claim of strength in the LLM's text, with a template fallback.
- Evaluating detection (5 seeds) and explanation (faithfulness tests, readability, hard cases) separately.

# [Related Work]{.mark}

This project is a continuation of a research project aimed at creating an explainable LLM based detector. The previous detector used TinyLlama-1.1B-Chat-v1.0 to handle all decision making and explanations.

Electricity theft detection on smart meter data has moved from classical machine learning, to deep learning, and most recently to large language models. The four studies below were chosen because they all use the SGCC dataset, which makes their methods directly comparable to this project. Each is summarized by what it did, what it reported, and what it leaves open. Table 1 compares them side by side.

## A. *Electricity Theft Detection Using Machine Learning* (Petrlik et al., 2022)

Petrlik et al. compared five classical machine learning models on the SGCC dataset [3]. Missing readings were filled by interpolation, outliers were corrected with the three-sigma rule, and each customer was reduced to seven summary statistics such as the mean, standard deviation, skewness and entropy. The data was balanced with a mix of oversampling and undersampling, and the resulting 33,009 samples were split 80/20 into training and test sets. A support vector machine (SVM) performed best with 81% accuracy, followed by random forest (80%), k-nearest neighbors (79%), logistic regression (69%) and naive Bayes (68%). Accuracy hides how the thieves themselves were handled, however. The SVM caught 64% of the thieves in the test set, for a theft-class F1 score of 0.69, while logistic regression and naive Bayes caught only 11% and 9%. Like every detector in this section, the output is a theft or no-theft label with no reason given.

## B. *Electricity Theft Detection for Energy Optimization Using Deep Learning Models* (Pamir et al., 2023)

Pamir et al. proposed SSA–GCAE–CSLSTM, a deep learning detector built from three parts [4]. A gated convolutional autoencoder (GCAE) compresses each customer's readings into a smaller set of features, the salp swarm algorithm (SSA) tunes the model's hyperparameters automatically, and an LSTM makes the final classification. Missing readings were filled by linear interpolation, outliers were removed with the three-sigma rule, and readings were Min-Max scaled. Rather than creating synthetic thieves, the authors weighted the two classes in the loss function (cost-sensitive learning), arguing that SMOTE leads to overfitting and random undersampling throws away useful data. On an 80/20 split the model reached 92.25% accuracy, 99.45% precision and an AUC of 0.711. The limitation is the measure itself. Because about 91.5% of SGCC customers are honest, a model that labels everyone honest already scores close to 91.5% accuracy. The paper shows this directly: a plain LSTM trained on the imbalanced data reached 91.22% accuracy with an AUC of 0.509, no better than chance, because it labelled thieves as honest. The AUC of 0.711 is therefore the fairer summary of the proposed model.

## C. *An Efficient Electricity Theft Detection Based on Deep Learning* (Elshennawy et al., 2025)

Elshennawy et al. combined convolutional neural networks (CNN) and LSTMs to detect theft on the SGCC dataset [5]. Missing readings were filled with the most common value, readings were Min-Max scaled to the range −1 to 1, and the class imbalance was solved with LoRAS, an oversampling method that creates synthetic thieves by blending real ones. The balanced data was then split 80/20 into training and test sets. Their LSTM reported 97.01% accuracy and an F1 score of 0.971, 1% above the best previous result on the dataset. This was the result the original LSTM in this project was built to match. The limitation is the order of the steps. Because oversampling happened before the split, most thieves in the test set are blends of thieves the model trained on. When this project reproduced their setup, about 91% of the test thieves were synthetic, and the same model's F1 score fell from 0.937 to 0.729 once the data was split before oversampling (see Experiments and Results). Their Min-Max scaling also caused the first LSTM in this project to fail, as explained in the same section.

## D. *LLM-Based Electricity Theft Detection* (Alkhanafseh et al., 2026)

Alkhanafseh et al. used large language models as the detector itself [6]. Nine instruction-tuned LLMs were fine-tuned with QLoRA, which trains less than 3% of each model's parameters. Each customer's 1,034 daily readings were compressed into a short list of features, including statistics, trends, zero-use streaks and monthly and weekday profiles, and the model answered with a single token: 1 for theft or 0 for normal. Missing readings were filled by a Random Forest model for short gaps and Facebook Prophet for long ones. The data was balanced by keeping every thief and the 3,615 honest customers with the fewest missing readings (7,230 in total), then split 80/10/10. Falcon-7B-Instruct performed best with 84.0% accuracy and an F1 score of 0.825. TinyLlama-1.1B, the smallest model, scored 80.9% accuracy and an F1 score of 0.805 and trained the fastest. For each account the system also produces a one-page report with the decision, key statistics and usage plots for an analyst to review. The earlier detector this project continues followed this design, with TinyLlama making the decisions. Two limitations shaped this project. First, the LLM's answer is restricted to 0 or 1, so it cannot say why a customer was flagged, and the report leaves it to the analyst to work out which statistics mattered. Second, choosing honest customers by how few readings they miss makes missing data itself a sign of theft. In this project's tests, counting missing days alone separated thieves from honest customers with an AUC of 0.96 under that selection.

## E. Summary

Two patterns stand out across these studies. First, the reported results depend heavily on how each detector was tested. Accuracy on imbalanced data, oversampling before the split, and selecting honest customers by missing data all raise the reported numbers without making the detector better, so the 81% to 97% range in Table 1 cannot be compared directly. Second, none of the detectors explains its decisions in plain language. This project addresses both. The detector is tested on a fair split of randomly sampled customers and reported with AUC, and the deep learning models make every decision while a small LLM only explains the evidence behind them.

**Table 1.** Related work on the SGCC dataset compared with this project.

| Study | Detector | Missing data and balancing | Reported result | Explains its flags? |
|----------------------|-------------------|-------------------------|-------------------|-----------------|
| Petrlik [3], 2022 | SVM on 7 summary statistics | Interpolation; over- and undersampling | 81% accuracy; theft-class F1 0.69 | No |
| Pamir [4], 2023 | SSA–GCAE–CSLSTM | Linear interpolation; class weights | 92.25% accuracy; AUC 0.711 | No |
| Elshennawy [5], 2025 | CNN and LSTM | Most common value; LoRAS before the split | 97.01% accuracy; F1 0.971 | No |
| Alkhanafseh [6], 2026 | Fine-tuned LLMs (Falcon-7B best) | Random Forest + Prophet; honest customers with fewest missing days | F1 0.825 (Falcon-7B), 0.805 (TinyLlama) | No; a statistics report per account |
| This project | CNN-LSTM + LightGBM; LLM explains only | Linear interpolation + missing-day flag; random sample of honest customers | F1 0.764 ± 0.027; AUC 0.851 ± 0.014 | Yes; plain-English text checked against the evidence |

# Methodology

The first step in bringing this detector to life was formatting the SGCC data to fit the detector's needs. To get a balanced set, all thieves were paired with an equal number of randomly chosen honest customers (7,230 in total). These were split 64/16/20 into training, validation and test sets. [This setup was used for evaluating and improving on the earlier LLM based detector this project was based on.]{.mark} Compute and time restrictions [led]{.mark} to missing readings being filled in by linear interpolation with a missing-day indicator as opposed to Random Forest/Facebook Prophet method used for the previous detector. [The random sampling also fixed a loophole in the previous detector's data, where honest customers had been chosen by how few missing readings they had. This allowed the detector to "cheat" by counting missing readings.]{.mark} To achieve the most accurate readings possible two models look at each customer in different ways. A CNN-LSTM reads the usage pattern week by week while a LightGBM reads about 60 summary features, such as zero-use streaks, missing readings and recent use compared with the customer's own average. The scores are then averaged, which is used to make the decisions. This allows for more nuanced reporting than just using one model. [Fig. 1 shows the full system.]{.mark}

**[Figure 1: system diagram — meter data → CNN-LSTM and LightGBM → averaged decision → evidence → LLM → guardrails → explanation (or template). Place here, about one-third of a page. Can be adapted from the poster.]**

Every time the detector flags a customer, three key pieces of evidence are collected for the explanation later on[:]{.mark} the 4-week period that most influenced the LSTM, found by hiding each period in turn; the unusual features that pushed LightGBM toward "theft"; [and]{.mark} the flag rating either weak, moderate or strong, and how often flags that strong were real theft in past checks. The evidence is then compressed into a few brief sentences. [Fig. 2 shows an example.]{.mark}

**[Figure 2: daily usage of an honest customer and a labelled thief, with the thief's most suspicious period shaded (`figures/fig1_kwh_examples.png`). Place here, about one-third of a page.]**

The explanations were rated at about an 8th grade reading level [using the Flesch-Kincaid grade level]{.mark}, making them comprehensible to the average adult in the United States. The original model for the detector, TinyLlama-1.1B-Chat-v1.0, was replaced with Qwen2.5-1.5B. The Qwen model was chosen due to increased reliability and [fewer]{.mark} hallucinations. The trade off of this decision was, generally speaking, the Qwen model’s explanations were more complex than the TinyLlama’s. The other major change is the LLM model now never sees the raw data or the decision logic and only sees the fact sentences given by the [detector]{.mark}. Strict guardrails were added for the LLM to decrease the chances of [false or misleading statements]{.mark}, which was a significant problem with the first detector. A text is rejected if: a number or date is not in the evidence; a label carries the wrong value ("last 90 days" followed by the overall average); a "more / less than" or "twice" claim is false for its numbers; "significantly / far / much" is used for gaps under 10%; it contradicts the decision; etc. If the model fails the first test the text is sent back with a statement that tells the model *exactly* why it was rejected. If that fails too, a fixed template writes the text, so every final output is faithful. [All of these measures ensure that every explanation the system outputs is faithful to the evidence; the LLM cannot change the decision or invent results.]{.mark}

# Experiments and Results

There were two main testing environments used for this detector. The local environment was contained in Windows using VS Code with Python 3.12, PyTorch 2.6 + CUDA 12.4, and a NVIDIA RTX 2060 Super (8 GB). The cloud sandbox was a 4-core CPU [with 15 GB of RAM]{.mark}, no GPU, and was used for most reported runs. Qwen took about 1 minute per explanation on CPU.

The fact that most results came from a CPU shows the detector does not need specialised hardware. The CNN-LSTM trained in about 4–5 seconds per epoch, so repeating the full detector five times took about 30 minutes. Every result reported below comes from the 1,446 test customers (723 thieves and 723 honest customers), all of whom are real. The decision threshold was chosen using the validation set only, so the test set was never seen until the final evaluation.

The detector was judged with the standard classification metrics, with theft as the positive class. TP, TN, FP and FN are the true positives, true negatives, false positives and false negatives.

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN} \qquad \text{Precision} = \frac{TP}{TP + FP} \qquad \text{Recall} = \frac{TP}{TP + FN}$$

$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} \qquad \text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$$

Precision is especially important to a utility, because it is the share of site visits that actually find theft. The Matthews correlation coefficient (MCC) ranges from −1 to 1, with 0 meaning no better than guessing. It was used alongside F1 because a model that flags every customer still earns a respectable-looking F1 score, while its MCC is 0. The ROC curve shows the trade-off between catching thieves and flagging honest customers at every possible threshold, and the area under it (AUC) summarises it in one number between 0.5 (guessing) and 1 (perfect).

The explanations were judged separately with three measures:

1. **Guardrail pass rate:** how many of the LLM's explanations passed every check.
2. **Deletion test:** checks that the evidence named in an explanation is the evidence the models actually used. The top three named periods or features are hidden, and the drop in the theft score is compared with hiding three random ones. If the named evidence matters, hiding it should lower the score more.
3. **Readability:** measured with the Flesch Reading Ease score (60–70 is plain English) and the Flesch-Kincaid grade level. Decimal points such as "64.04 kWh" were not counted as the end of a sentence, a common counting mistake that makes text look easier to read than it is.

## Fixing the Original LSTM

The first experiment looked at why the original LSTM, built to match a recent SGCC paper, failed. The model flagged every single customer as a thief. That gave it an F1 score of 0.667, which looks acceptable, while its accuracy was 0.500, no better than flipping a coin. Two problems caused this.

The first problem was how the readings were scaled before reaching the model. Each day's readings were squeezed into a range of −1 to 1, but a handful of meters report extreme values of up to about 800,000 kWh in a day. As a result, 99.3% of all readings ended up between −1.00 and −0.95 (Figure 3). The model was effectively shown the same number over and over, and its training loss never moved from 0.6935, the value for pure guessing. The second problem was that the best version of the model was picked by F1 score. On a balanced dataset, a model that flags everyone already scores an F1 of 0.667, so the broken model looked like the best one. Switching to AUC for picking the model, and to MCC for setting the threshold, removed that problem.

**[Figure 3: the scaling problem — readings after the original scaling, 99.3% piled up at −1, next to the readings after log scaling (`figures/fig2_scaling.png`). Place here, about one-quarter of a page.]**

**Table 2.** Fixing the original LSTM (test set, 1,446 customers, one run).

| Model | Input scaling | Accuracy | F1 | AUC | MCC |
|---|---|---|---|---|---|
| Original paper LSTM | Original (−1 to 1) | 0.500 | 0.667 | — | 0.000 |
| Paper LSTM, fixed (1 epoch only) | Log scaled | 0.613 | 0.649 | 0.686 | 0.232 |
| Weekly CNN-LSTM | Original (−1 to 1) | 0.735 | 0.729 | 0.822 | 0.471 |
| Weekly CNN-LSTM | Log scaled, per customer | 0.709 | 0.694 | 0.780 | 0.420 |
| Weekly CNN-LSTM | Log scaled | 0.720 | 0.692 | 0.796 | 0.447 |

As Table 2 shows, once the scaling was fixed the paper's LSTM started learning within a single epoch. It was trained for one epoch only, because each epoch took over 20 minutes on the CPU. The weekly CNN-LSTM, which looks at the data one week at a time, performed best with an AUC of 0.822. It even works with the original scaling, because one of its layers (batch normalisation) stretches the squeezed values back out. The three CNN-LSTM versions were within about 0.04 AUC of each other, which is about as much as results vary between runs, so the version that scored highest on the validation set was kept.

## Reproducing the Published 97%

A recent SGCC paper by Elshennawy et al. reported 97% accuracy for an LSTM [[5]]{.mark}. Reading their method showed that they created synthetic thieves to balance the dataset (oversampling) before splitting it into training and test sets. That means the test set was full of synthetic customers made by blending real thieves who were also in the training set. To test this, their process was repeated with the CNN-LSTM, using SMOTE in place of their LoRAS method; both create synthetic thieves by blending similar real ones. The repeated setup matched their numbers exactly: 77,514 customers after oversampling and 15,503 in the test set.

**Table 3.** The same CNN-LSTM tested in different ways.

| How the data was split | Test customers | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Paper's method: oversample, then split | 15,503 (91% of thieves synthetic) | 0.937 | 0.937 | 0.978 |
| Paper's method, scored on real customers only | 1,446 | 0.867 | 0.857 | 0.935 |
| Fair: random 50/50 sample, split first (this project) | 1,446 real | 0.735 | 0.729 | 0.822 |
| Fair: all 42,372 customers, oversampling training data only | 8,475 real (8.5% thieves) | 0.915 | 0.447 | 0.834 |
| Elshennawy et al. (as reported) | 15,503 | 0.970 | 0.971 | — |

As Table 3 shows, changing only the order of oversampling and splitting raised the F1 score from 0.729 to 0.937, close to the published result. Even the real thieves in that test set scored higher (F1 0.857), because synthetic copies of them had leaked into the training data. This shows that most of the published 97% comes from how the model was tested, not from the model itself. The last row uses every customer in the dataset, where only 8.5% are thieves, as in real life. Its F1 score drops to 0.447 even though its AUC is slightly higher. When thieves are rare, even a few false alarms outnumber the real thefts found. This is why results from different setups are best compared using AUC.

## The Final Detector over Five Runs

A single training run can be lucky or unlucky, so the final detector was trained and tested five times with different random seeds. Each run used a different random sample of honest customers, a different split of the data and different starting weights for the network. Table 4 gives the average and spread of the five runs.

**Table 4.** Test results over five runs (average ± standard deviation).

| Model | Accuracy | F1 | Precision | Recall | AUC | MCC |
|---|---|---|---|---|---|---|
| CNN-LSTM alone | 0.746 ± 0.019 | 0.740 ± 0.020 | 0.760 ± 0.039 | 0.723 ± 0.046 | 0.832 ± 0.017 | 0.494 ± 0.040 |
| LightGBM alone | 0.706 ± 0.018 | 0.693 ± 0.027 | 0.733 ± 0.060 | 0.669 ± 0.095 | 0.795 ± 0.013 | 0.421 ± 0.036 |
| **Ensemble (final detector)** | **0.764 ± 0.021** | **0.764 ± 0.027** | **0.766 ± 0.038** | **0.767 ± 0.073** | **0.851 ± 0.014** | **0.532 ± 0.039** |

The ensemble, which averages the CNN-LSTM and LightGBM scores, came out on top on every measure. It beat the CNN-LSTM on its own in all five runs, improving the F1 score by 0.009 to 0.049 and the AUC by 0.011 to 0.024. LightGBM alone was the weakest model, yet adding it helped every time. This suggests the two models make different mistakes: the CNN-LSTM follows the shape of the usage over time, while LightGBM looks at summary numbers such as zero-use streaks and missing readings. Single runs ranged from an F1 of 0.726 to 0.795, which is why the average of several runs is the fairer number to report.

**[Figure 4: ROC curves for the ensemble, CNN-LSTM and LightGBM, first run (`figures/fig3_roc.png`). Place here, about one-third of a page, half width. Figure 5 can sit beside it.]**

Figure 4 shows the ROC curves for one of the runs. The ensemble's curve (AUC 0.840) sits above the CNN-LSTM (0.822) and LightGBM (0.784) across most of the chart. The marked point is where the ensemble's threshold was set: it catches 84% of thieves while flagging 36% of honest customers.

**[Figure 5: confusion matrix of the ensemble for the same run (`figures/fig4_confusion.png`). Place here, about one-quarter of a page.]**

Figure 5 breaks this down. Of the 723 thieves, 605 were flagged and 118 were missed. Of the 723 honest customers, 466 were cleared and 257 were flagged by mistake, so 70% of all flags were real thefts. The threshold leans towards catching thieves rather than avoiding false alarms. A utility that wanted fewer wasted site visits could raise it, at the cost of missing more theft. Each explanation includes this information as the flag's strength. On the validation customers, 53% of weak flags, 74% of moderate flags and 90% of strong flags were real theft.

## Explanation Quality

The explanation side of the system went through several rounds of testing, with 20 flagged customers per round. Every explanation was checked automatically, and samples were also read by hand. Table 5 shows how each change fixed a problem the previous version let through.

**Table 5.** How the explanations improved (20 flagged customers per round).

| Version | Language model | Explanations kept | Main problem found |
|---|---|---|---|
| First version (raw data given to the LLM) | TinyLlama-1.1B | 20/20 passed the number checks, but none were usable | Described the data file instead of the customer, invented details such as a location, and was cut off mid-sentence; grade 13.7 reading level |
| Plain fact sentences given instead | TinyLlama-1.1B | 9/20 | Readable, but often said "more" where the number was less |
| "More/less" written into the facts | TinyLlama-1.1B | 19/20, but 14 had a number under the wrong label | Correct numbers attached to the wrong description |
| Same prompt and checks | Qwen2.5-1.5B | 12/20, 1 with a wrong label | Wrote dates without the year |
| Label checks and a retry that explains the rejection | Qwen2.5-1.5B | 11/20, then 16/20 once "significantly" was allowed for gaps of 10% or more | All kept explanations checked by hand and correct |
| Final version: flag strength, honest weak cases | Qwen2.5-1.5B | 18/20 on confident flags | See Table 6 |

The first version showed why the guardrails are needed. It passed the number checks on 95% of first attempts, yet none of its explanations could be used. They described the structure of the data file and made up details, such as a customer living in New York, that a number check cannot catch.

The comparison between TinyLlama and Qwen settled the choice of model. With the same instructions and checks, TinyLlama wrote fluent text, but 14 of its 19 kept explanations placed a correct number under the wrong label. For example, it wrote "In the last 90 days they used 156.13 kWh a day", when 156.13 kWh was the customer's overall average. Qwen made this mistake in 1 of 12 kept explanations. A reader has no way to catch an error like this, so Qwen2.5-1.5B replaced TinyLlama. TinyLlama had been used at the start because earlier LLM-based theft detection work used it [[6]]{.mark}.

A detector that only explains its confident decisions well is not enough, so the final version was tested on three groups of 20 flagged customers:

- the detector's most confident flags;
- borderline flags just above the threshold;
- false alarms, where honest customers were flagged.

**Table 6.** Final explanation results by group (Qwen2.5-1.5B).

| Group | Real thieves | Written by the LLM | Passed first try | Reading level (Flesch / grade) | Named periods confirmed | Named warning signs confirmed |
|---|---|---|---|---|---|---|
| Most confident flags | 20/20 | 18/20 | 90% | 67 / 8.1 | 20/20 | 20/20 |
| Borderline flags | 5/20 | 16/20 | 75% | 70 / 7.5 | 11/20 | 20/20 |
| False alarms | 0/20 | 19/20 | 95% | 69 / 7.7 | 14/20 | 20/20 |

Across the three groups, the LLM wrote 53 of the 60 explanations and the template wrote the other 7. Every final explanation passed all the checks: it ended with a full sentence, stated how strong the flag was, and recommended an on-site check. The deletion test confirmed the warning signs named in all 60 explanations. For confident flags, hiding the top three warning signs lowered the theft score far more than hiding three random features (a log-odds drop of 2.84 against 0.19).

The named time periods were reliable for confident flags (20 of 20) but much weaker for borderline ones (11 of 20). For those customers, hiding any 4-week period changed the score by a similar amount, so no single period really stood out. This finding changed the final design: a time period is only mentioned when it clearly stands out from the rest of the customer's history. Otherwise the explanation says that no single time period stands out.

The LLM's explanations averaged a Flesch Reading Ease of 68.6, about an 8th grade reading level, compared with a grade 13.7 level for the first version. The template's explanations were easier still (grade 4.4), but read as stiff and repetitive. Weak flags were always described as weak, together with how often such flags were real theft. False alarms were described as warning signs that need an on-site check, never as proof. The one gap is that three false alarms with strong scores (up to 0.92) were still described as strong flags. The explanation can only report what the detector saw, though it does state that about 1 in 10 strong flags turns out not to be theft. [Figure 6 shows one strong and one weak example.]{.mark}

![Fig. 6. Two explanations written by Qwen2.5-1.5B, quoted word for word from the hard-case tests: a strong flag (top) and a weak flag (bottom). Both customers are labelled thieves.](../figures/fig5_example_explanations.png){width=6.5in}

## Limitations

These results come with a few limitations:

- **Missing readings:** filled by straight-line interpolation rather than the Random Forest/Prophet method used before, because of the compute limits described in the methodology.
- **The paper's LSTM:** trained for only one epoch, so Table 2 shows that it can learn, not how well.
- **Flag-strength rates:** the weak, moderate and strong rates were measured on a balanced set. Where theft is rarer, fewer flags of each strength would be real theft.
- **Dataset bias:** many of the most confident flags were very large consumers, which may reflect how the SGCC labels were assigned rather than how theft looks everywhere.
- **No human testing:** the explanations have not yet been tested with real investigators, and all results come from a single dataset.

# Conclusion

Electricity theft costs utilities billions of dollars a year, and the detectors built to catch it leave investigators with only a yes or no answer. This project set out to build a detector that can also explain, in plain English, why each customer was flagged. The final system splits the work in two. A CNN-LSTM and a LightGBM model make every decision, and a small language model, Qwen2.5-1.5B, only rewrites the evidence behind each decision into a short explanation that is checked before anyone reads it.

Getting there meant first understanding why the starting detector failed. The original LSTM flagged every customer because its scaling squeezed 99.3% of readings into almost the same value, and because the best model was picked by F1 score, which rewards flagging everyone. The published 97% that the LSTM was built to match turned out to depend on how it was tested. Creating synthetic thieves before splitting the data put blends of training thieves into the test set, and the same model's F1 score fell from 0.937 to 0.729 once the data was split first. On a fair split of real customers, the final ensemble reached an F1 score of 0.764 ± 0.027 and an AUC of 0.851 ± 0.014 over five runs, and it beat the CNN-LSTM alone in every run.

On the explanation side, every final explanation passed the guardrail checks, stated how strong the flag was and recommended an on-site check. The language model wrote 53 of the 60 hard-case explanations and the template wrote the rest. The warning signs named in all 60 were confirmed by the detector itself, and the reading level dropped from grade 13.7 in the first version to about grade 8. Choosing Qwen over TinyLlama mattered most: TinyLlama put a correct number under the wrong label in 14 of 19 explanations, a mistake a reader has no way to catch, while Qwen did so once in 12. Table 7 summarizes how the system changed from its first version to its last.

**Table 7.** The system's first version compared with its final version.

| | First version | Final version |
|---|---|---|
| Detector | Original LSTM; flagged every customer (accuracy 0.500, F1 0.667) | CNN-LSTM + LightGBM ensemble; F1 0.764 ± 0.027, AUC 0.851 ± 0.014 over five runs |
| Honest customers used | Those with the fewest missing days | A random sample |
| Language model | TinyLlama-1.1B, given the raw data | Qwen2.5-1.5B, given only fact sentences from the evidence |
| Usable explanations | 0 of 20 | 60 of 60 passed every check (53 by the LLM, 7 by the template) |
| Reading level | Grade 13.7 | About grade 8 (Flesch Reading Ease 68.6) |

There are several directions for future work:

- **Testing with investigators:** the most important next step is to give the explanations to real investigators and measure whether they make decisions and site visits faster and more accurate.
- **Realistic theft rates:** the flag-strength rates (about 5, 7 and 9 in 10 for weak, moderate and strong flags) were measured on a balanced set and should be recalibrated to the theft rate a utility actually sees.
- **More compute:** with a GPU, the Random Forest/Prophet method could replace straight-line interpolation for missing readings, and the paper's LSTM could be trained fully instead of for one epoch.
- **Other datasets:** every result here comes from SGCC, so the detector and its explanations should be tested on other utilities' data, which would also show whether the lean towards large consumers is a quirk of SGCC's labels.
- **An investigator-facing tool:** showing each explanation next to the customer's usage chart, with the suspicious period marked, would make the evidence easier to check at a glance.

# References

[1] D. Plummer, "Electricity theft: economic burden and sustainability risks," *Forbes*, Feb. 21, 2025. [Online]. Available: https://www.forbes.com/sites/dianneplummer/2025/02/21/electricity-theft-economic-burden-and-sustainability-risks/ [*(title written from the URL; check it against the article)*]{.mark}

[[2] henryRDlab, "ElectricityTheftDetection" (SGCC dataset), GitHub. [Online]. Available: https://github.com/henryRDlab/ElectricityTheftDetection]{.mark}

[3] I. Petrlik, P. Lezama, C. Rodriguez, R. Inquilla, J. E. Reyna-González and R. Esparza, "Electricity theft detection using machine learning," *International Journal of Advanced Computer Science and Applications*, vol. 13, no. 12, pp. 420–425, 2022.

[4] Pamir, N. Javaid, M. U. Javed, M. Abou Houran, A. M. Almasoud and M. Imran, "Electricity theft detection for energy optimization using deep learning models," *Energy Science & Engineering*, vol. 11, no. 10, pp. 3575–3596, 2023, doi: 10.1002/ese3.1541.

[[5] N. M. Elshennawy, D. M. Ibrahim and A. M. Gab Allah, "An efficient electricity theft detection based on deep learning," *Scientific Reports*, vol. 15, art. no. 12866, 2025, doi: 10.1038/s41598-025-93140-z.]{.mark}

[6] Y. Alkhanafseh, T. C. Akinci, Y. Bicen, A. A. Martinez-Morales, S. Seker and S. Ekici, "LLM-based electricity theft detection," in *Proc. 2026 IEEE Texas Power and Energy Conference (TPEC)*, 2026, doi: 10.1109/TPEC67884.2026.11513063.

---

# Change log: edits to your existing text

1. **"Intro" → "Introduction" and "Related works" → "Related Work":** the section names required by the assignment.
2. **"bypassing or alerting readings" → "altering":** typo.
3. **"Globally electric utilities globally lose" → "Globally, electric utilities lose":** repeated word.
4. **"However, these methods are as the models are black boxes" → "these methods are limited, as the models are black boxes":** a word was missing.
5. **"several class imbalances" → "a severe class imbalance":** SGCC has one imbalance (8.5% thieves).
6. **Citation markers [1] and [2] added** after the Forbes figures and the GitHub mention.
7. **Methodology, broken sentence:** "evaluating and improving on the current LLM based detector this project was based on." was a fragment, so I made it a full sentence.
8. **"lead" → "led":** past tense.
9. **The loophole sentence:** it read as if interpolation fixed the "cheating", but random sampling of honest customers did. I reworded it to say so.
10. **Evidence list:** colon and "and" added so the three items read as one list.
11. **"rated … by Textstat" → "using the Flesch-Kincaid grade level" (factual fix):** Textstat counts decimal points as sentence ends and overstates readability. The corrected 8th grade figure comes from our own fixed count, not from Textstat.
12. **"less hallucinations" → "fewer":** grammar.
13. **"fact sentences given by the DL model" → "by the detector":** the fact sentences are written by the system's code from the models' evidence, not by the deep learning model itself.
14. **"decrease the chances of false positives" → "false or misleading statements" (factual fix):** a false positive is an honest customer flagged as a thief, which the guardrails don't affect. The guardrails stop wrong statements in the explanations.
15. **"ensure the LLM cannot hallucinate results to fit accuracy and F1 quotas" → reworded (factual fix):** the LLM never affects accuracy or F1. What the measures ensure is that explanations stay faithful and the LLM cannot change the decision.
16. **"with 15 GB of RAM" added** to the sandbox description.
17. **Added:** placeholder headings for Abstract and Conclusion, figure placeholders in the Methodology, and references [2]–[4].
18. **Related Work written** from the four papers you supplied: one subsection per paper, a short summary and a comparison table (Table 1). Your two opening sentences are kept as they were.
19. **Numbering:** references are now numbered by first appearance, so Elshennawy et al. moved from [3] to [5] and Alkhanafseh et al. from [4] to [6]; the citations in Experiments and Results were updated. Petrlik et al. [3] and Pamir et al. [4] were added, and the author list for [6] is now complete. The results tables are now Tables 2–6 because Table 1 is the related-work comparison.
20. **Conclusion written:** a summary of the detector and explanation results, Table 7 (first version against final version) and future work.
21. **Figure 6 inserted:** the two example explanations are now a figure (`figures/fig5_example_explanations.png`, made by `scripts/19_explanation_figure.py`). The texts are read straight from the saved results, so they match word for word; the strong-flag example is now shown in full instead of with "[…]".
