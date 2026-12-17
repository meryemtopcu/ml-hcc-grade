# Predicting histologic grade of liver cancer (HCC): key ML concepts

*Study notes from an ML course project · Meryem Topcu · December 2026*

## 1. The project at a glance

We tried to predict the histologic grade of hepatocellular carcinoma (HCC) from molecular data. Grade describes how much the tumor cells resemble normal cells: G1 is almost normal, G4 is the most aggressive.

| Concept | In our project |
| --- | --- |
| Data | TCGA-LIHC: clinical, mutation, RNA expression |
| Cohort | 372 → 357 (HCC with known grade) → **346** (all three data types available) |
| y (label, what we predict) | G1–G2 = **0 (low)**, 215 tumors, 62% · G3–G4 = **1 (high)**, 131 tumors, 38% |
| X (features, model input) | 15 genes × 2 = **30 features**: mutation 0/1 + RNA log2 → 346 × 30 matrix |
| Positive class | **high grade** (what we want to catch) |

Grade is **y**, never part of X: using it as input would give the answer to the model (leakage).

## Data and reproducibility

**Data source:** TCGA Liver Hepatocellular Carcinoma, PanCancer Atlas study (`lihc_tcga_pan_can_atlas_2018`) on [cBioPortal](https://www.cbioportal.org/study/summary?id=lihc_tcga_pan_can_atlas_2018). The data are open access and are not included in this repository.

**To reproduce:**

1. Download the study from the cBioPortal page above (Download button) and unpack it.
2. Copy these files into the same folder as the notebook:

   | File | Content |
   | --- | --- |
   | `data_clinical_patient.txt` | patient-level clinical data |
   | `data_clinical_sample.txt` | sample-level clinical data, including histologic grade |
   | `data_mutations.txt` | somatic mutations (MAF format) |
   | `data_mrna_seq_v2_rsem.txt` | RNA-seq expression (RSEM) |
   | `case_lists/cases_sequenced.txt` | samples profiled for mutations |
   | `case_lists/cases_RNA_Seq_v2_mRNA.txt` | samples profiled for RNA expression |

   The notebook expects the two case-list files in the notebook folder, without the `case_lists/` prefix.
3. Create the environment: `conda env create -f environment.yml`, then `conda activate ML2026` (Python 3.14, numpy 2.4.6, pandas 3.0.5, matplotlib 3.11.0, scikit-learn 1.9.0).
4. Run the notebook from top to bottom (Restart & Run All). All splits and models use `random_state=42`.

**Note:** results can differ slightly with other scikit-learn versions. With an older version we saw, for example, random forest CV ROC-AUC 0.675 instead of 0.678; the conclusions did not change.

**References:** TCGA Research Network, *Cell* 169 (2017) 1327–1341, [doi:10.1016/j.cell.2017.05.046](https://doi.org/10.1016/j.cell.2017.05.046) · Cerami et al., *Cancer Discovery* 2 (2012) 401–404, [doi:10.1158/2159-8290.CD-12-0095](https://doi.org/10.1158/2159-8290.CD-12-0095) · Gao et al., *Science Signaling* 6 (2013) pl1, [doi:10.1126/scisignal.2004088](https://doi.org/10.1126/scisignal.2004088).

## 2. Splitting the data

The model is chosen without ever seeing the test set; the test set is used only once, at the very end.

- **Stratified 80 / 20 split:** 276 training tumors, 70 test tumors. `stratify=y` keeps the share of high grade at 38% in both parts.
- **5-fold cross-validation (CV):** the 276 training tumors are split into 5 parts. In each round one part is the exam (validation) and four are used for training. The mean of the 5 scores is the CV score; their standard deviation is the uncertainty from the data (e.g. random forest 0.672 ± 0.043).
- **Test set:** 70 unseen tumors, used once at the end. CV is the practice exam, the test set is the final exam.
- **Leakage:** information from the test data leaking into training. Our safeguards: the scaler sits inside the pipeline and is fitted on training folds only; the test set is used once; each patient contributes one tumor (357 samples = 357 patients).

## 3. Models and tuning

3 models × 3 feature sets (mutation only, RNA only, integrated) = 9 experiments.

| Model | How it works | Captures interactions? |
| --- | --- | --- |
| Logistic regression | Gives each feature a weight and adds them up. Linear. | No |
| Random forest | Many independent trees, predictions averaged (bagging). 200 trees. | Yes |
| SVM, RBF kernel | Draws a curved boundary between the classes. A linear kernel draws a straight one. | Yes |

Gradient boosting is different: trees are trained one after another, each correcting the errors of the previous ones.

- **Hyperparameter:** a setting we choose before training (e.g. tree depth).
- **Tuning** is the goal: finding the best settings. **Grid search** is the method: trying every combination in a list. Random forest: 4 depths × 3 leaf sizes × 2 class weights = 24 combinations.
- **Workflow:** try every combination → score each with 5-fold CV ROC-AUC → refit the best on all 276 training tumors → test once on the 70 test tumors.
- **`class_weight="balanced"`:** errors on the smaller high-grade class count more. The best random forest chose this.
- **In code:** `GridSearchCV(model, param_grid, scoring="roc_auc", cv=cv, refit=True)`, fitted on `X_train, y_train` only.
- **Result:** small gains (+0.005 to +0.019), smaller than the fold-to-fold spread (± 0.04).

## 4. Evaluation metrics

For us the worst error is a false negative: missing an aggressive tumor. That is why recall matters more than precision here.

| | Model said "low" | Model said "high" |
| --- | --- | --- |
| **Truly low** (43) | TN ✔ | **FP**: false alarm → unnecessary extra checks |
| **Truly high** (27) | **FN**: missed → the worst case | TP ✔ |

- **Recall** = TP / all true highs → "How many of the 27 high-grade tumors did I find?" Reads a row; penalizes FN. Integrated random forest: 10/27 = 0.37.
- **Precision** = TP / everything I called high → "How many of my alarms were right?" Reads a column; penalizes FP.
- **Same numerator (TP), different denominator.** Calling every tumor high gives recall 1.0 but precision 27/70 = 0.39: the model has learned nothing.
- **Accuracy** = correct predictions among all 70 tumors. Misleading here: always predicting low already gives 62%. The integrated SVM reached 61% accuracy while finding 0 of 27 high-grade tumors.
- **Specificity** = how many lows I correctly called low (the recall of the low class).
- **Balanced accuracy** = (recall of high + recall of low) / 2.
- **F1** = harmonic mean of precision and recall: 2PR / (P + R). If either is low, F1 is low. RNA-only logistic regression: P 0.436, R 0.630 → F1 0.515.
- **Classification report** prints these metrics in one row per class. We computed the same numbers one by one with functions like `recall_score()`.
- **Confusion matrix:** unnormalized (raw counts), drawn for the random forest models.

## 5. Threshold and ROC-AUC

The model first gives each tumor a score; a threshold then turns that score into a high or low decision. ROC-AUC ignores the threshold; recall, precision and accuracy depend on it.

- **Score:** `y_score = model.predict_proba(X)[:, 1]` → "this tumor is high grade with probability 0.70".
- **Decision threshold:** `model.predict(X)` uses 0.5 by default: score > 0.5 → high. We did **not** tune it.
- **Lowering the threshold** (e.g. to 0.3) → fewer FN and higher recall, but more FP and lower precision. For cancer, this is usually the right direction.
- **Manual:** `y_pred = (y_score >= 0.3).astype(int)`. **Automatic:** `TunedThresholdClassifierCV(model, scoring="recall")`. The threshold is always chosen on training data, never on the test set.
- **ROC curve:** as the threshold moves from 1 to 0, each threshold gives a point of TPR (recall) against FPR (share of lows given a false alarm).
- **AUC:** the area under that curve, a single number. Meaning: the probability that a random high-grade tumor gets a higher score than a random low-grade tumor. 1.0 is perfect, 0.5 is a coin flip. RNA-only random forest: 0.661 → about 66%.
- **Accuracy and AUC are on different scales:** a model that learned nothing gets 0.62 accuracy but 0.5 AUC.
- **Good AUC, poor recall is possible:** the RNA-only random forest ranks tumors best (AUC 0.661) but found only 6 of 27 high-grade tumors at 0.5, because most of its scores fall below 0.5. The RNA-only logistic regression has AUC 0.623 but found 17 of 27.
- **Why ROC-AUC?** The classes are imbalanced (accuracy misleads), it does not depend on the threshold, and tuning, comparison and testing all used the same criterion.

## 6. Reading the results

In cross-validation the integrated random forest looked best, but on the test set the RNA-only random forest won: the benefit of adding mutations was not confirmed.

| Model | CV ROC-AUC (276 training) | Test ROC-AUC (70 test) |
| --- | --- | --- |
| Integrated random forest | 0.678 | 0.599 |
| RNA-only random forest | 0.655 | **0.661** |

- **Why did the integrated model drop on the test set?** CV was optimistic (the same folds chose the settings and reported the score); 30 features invite overfitting; the test set is small (70).
- **Why did RNA beat mutations?** Mutation features are sparse: 0/1 and mostly 0; only TP53 (30%) and CTNNB1 (27%) are mutated in more than 15% of tumors. RNA gives a continuous value for every tumor and gene. Grade reflects how differentiated the cells are, which shows directly in gene expression.
- **One gene is not enough:** TP53 is mutated in 40.5% of high-grade and 23.3% of low-grade tumors. The percentages are within each group (131 and 215), so they do not add up to 100. It is a trend, not a decision rule.
- **Drivers vs passengers:** a tumor carries about 100 protein-changing mutations, most of them random passengers. That is why we used a literature panel of 15 known HCC driver genes.
- **Not done yet (next steps):** feature correlations and interactions, threshold tuning, a learning curve, validation in an independent cohort (another hospital).

## 7. Short answers for questions

- **Why ROC-AUC?** Our classes are imbalanced: always predicting low already gives 62% accuracy, while ROC-AUC measures how well the model separates high from low grade, independent of the threshold.
- **Tuning:** We tuned each model with grid search: it tried every combination of settings with 5-fold cross-validation on the training data and kept the best one by ROC-AUC.
- **Threshold:** We used the default threshold of 0.5. Since false negatives matter most for us, we would choose a lower threshold with cross-validation on the training data, for example the one that reaches a recall of 0.8.
- **Split and leakage:** Each patient contributes one tumor, and we stratified the split so both parts have 38% high grade. Scaling was learned on training data only, and the test set was used once.
- **Binary grade:** Some grade classes, especially G4, had very few tumors, so we grouped G1–G2 as low and G3–G4 as high.
- **Kernel:** We used an RBF kernel because the relation between genes and grade is probably not linear; it can draw a curved boundary.
- **RNA vs mutation:** Mutation features are sparse: most genes are mutated in fewer than 15% of tumors. RNA gives a continuous value for every tumor and gene, and grade reflects differentiation, which shows in gene expression.
- **Logistic regression:** It is linear, so it cannot capture interactions between genes; it was weakest in cross-validation, but the RNA-only version was close to the random forest on the test set.
