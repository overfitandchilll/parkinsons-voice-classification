# Parkinson's Disease Classification Using Voice Biomarkers

Can short voice recordings tell people with Parkinson's disease apart from healthy controls, and does that hold for **people a model has never seen**?

This project compares six machine-learning configurations on the UCI Parkinsons voice dataset in R, using **participant-level validation** so that no person's recordings appear in both training and testing. The models look strong in cross-validation, but a strict holdout test shows they cannot yet recognise healthy voices in new people. The project documents why.

 ![Parkinson's Disease Classification Using Voice Biomarkers](images/banner.png)

*Graduate course project · ASDS 6303 Data Mining with Information Visualization · University of Texas at Arlington · Fall 2026*

> **Research use only.** This is a data mining study on a small public dataset, not a clinical or diagnostic tool.

---

## Key findings

| | Result |
|---|---|
| **Voice differences are real** | Parkinson's recordings show higher pitch irregularity (PPE 0.23 vs 0.12) and a noisier voice (HNR 21.0 vs 24.7 dB). |
| **Most informative features** | spread1 (\|r\| = 0.54), PPE (0.51) and MDVP:Flo (0.51) |
| **Best cross-validation model** | Radial-kernel SVM: F1 0.955, accuracy 92.9%, ROC-AUC 0.825 |
| **Holdout (7 unseen people)** | 71.4% accuracy, equal to the majority-class baseline: 100% sensitivity, 0% specificity |
| **Feature reduction** | PCA and top-8 selection stabilised logistic regression (CV F1 0.800 → 0.927 / 0.909) |

Five of the six models labelled every holdout person as Parkinson's. Three of them still ranked the holdout people perfectly (AUC 1.00): the two healthy people got the lowest scores, but those scores were above the 0.5 cutoff. With only 8 healthy participants in the dataset, the models learned that healthy voices are *less* Parkinson's-like, but not where "healthy" begins.

![CV vs holdout accuracy](images/fig5_cv_vs_holdout.png)

---

## Why participant-level validation matters

Each participant contributes about six near-identical recordings. If a person's recordings are split across training and testing, a model can score well by recognising the *person* rather than the disease ([Saeb et al., 2017](https://doi.org/10.1093/gigascience/gix019)). This project therefore:

- splits train/test **by participant** (25 training, 7 test people),
- runs **4-fold participant-grouped, class-stratified cross-validation** for model selection,
- learns all preprocessing (imputation, scaling, feature selection, PCA) **inside each training fold only**,
- averages recording predictions to **one probability per person**, and
- compares every accuracy against the **majority-class baseline**.

---

## Data

[UCI Machine Learning Repository: Parkinsons (ID 174)](https://archive.ics.uci.edu/dataset/174/parkinsons), the Oxford Parkinson's Disease Detection Dataset.

- 195 sustained-vowel recordings, 22 pre-extracted acoustic features, binary `status` (1 = Parkinson's, 0 = healthy)
- Recording names yield 32 subject IDs (24 Parkinson's, 8 healthy); UCI documents 31 people (23 Parkinson's). The extra ID is treated as a separate person and noted as a limitation.
- Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [`data/README.md`](data/README.md) for the citation.

---

## Methods

| Configuration | Model | Settings |
|---|---|---|
| Logistic | Logistic regression | All 22 standardised features |
| Decision_Tree | `rpart` | cp = 0.01, minsplit = 8 |
| Random_Forest | `randomForest` | 400 trees, mtry = 4 |
| SVM | `e1071::svm` | Radial kernel, cost = 1, gamma = 1/22 |
| Logistic_Top8 | Logistic regression | Top 8 features by training correlation |
| Logistic_PCA | Logistic regression | First 5 principal components (≈89% of variance) |

Model selection used mean cross-validation F1 (ties broken by ROC-AUC), fixed before the holdout was scored. A supplementary check chose each model's decision cutoff from training out-of-fold predictions (Youden's J); it did not change any holdout classification.

---

## Results

**Cross-validation (mean over 4 participant-grouped folds)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **SVM** | **0.929** | 0.917 | 1.000 | **0.955** | 0.825 |
| Logistic_PCA | 0.893 | 0.908 | 0.950 | 0.927 | **0.950** |
| Logistic_Top8 | 0.857 | 0.875 | 0.950 | 0.909 | 0.725 |
| Decision_Tree | 0.857 | 0.879 | 0.950 | 0.908 | 0.813 |
| Random_Forest | 0.843 | 0.837 | 1.000 | 0.908 | 0.900 |
| Logistic | 0.680 | 0.783 | 0.838 | 0.800 | 0.663 |

Majority-class baseline (training subjects): 0.76

**Holdout (7 people: 5 Parkinson's, 2 healthy)**

| Model | Accuracy | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|
| SVM (selected) | 0.714 | 1.00 | 0.00 | 0.833 | 0.70 |
| Logistic_PCA | 0.714 | 1.00 | 0.00 | 0.833 | 1.00 |
| Logistic_Top8 | 0.714 | 1.00 | 0.00 | 0.833 | 1.00 |
| Random_Forest | 0.714 | 1.00 | 0.00 | 0.833 | 1.00 |
| Decision_Tree | 0.714 | 1.00 | 0.00 | 0.833 | 0.85 |
| Logistic | 0.571 | 0.80 | 0.00 | 0.727 | 0.60 |

Majority-class baseline (holdout subjects): 0.714

| Voice biomarkers | Feature ranking |
|---|---|
| ![PPE and HNR](images/fig2_ppe_hnr.png) | ![Feature ranking](images/fig3_feature_ranking.png) |

---

## Limitations

- Small sample: 32 subject IDs, only 8 healthy (2 in the holdout), so every estimate is highly uncertain.
- Class imbalance (~75% Parkinson's) with no class weighting.
- One random split (seed 6303) and fixed, untuned hyperparameters.
- No demographic variables (age, sex), so confounding such as sex and pitch cannot be checked.
- Pre-extracted features from a single study and recording protocol.

**Future work:** class weights, imbalance-aware selection metrics (balanced accuracy, AUC), leave-one-subject-out or repeated grouped splits, regularised logistic regression, and larger cohorts with more healthy controls.

---

## Repository structure

```
├── parkinsons_analysis.R        # Full analysis (data checks → EDA → split → CV → holdout → figures)
├── data/
│   ├── Parkinsons_UCI_Dataset.xlsx
│   └── README.md                # Source, licence and citation
├── results/                     # Every table and figure the script writes (CSV + PNG)
├── images/                      # Figures used in this README and the report
├── report/Project_Report.pdf    # Full written report
└── presentation/                # Final presentation slides (.pptx)
```

## How to run

Requires R (≥ 4.0) and five packages:

```r
install.packages(c("readxl", "randomForest", "e1071", "rpart", "pROC"))
```

From the repository root:

```bash
Rscript parkinsons_analysis.R
```

All outputs are written to `results/`. The random seed is fixed (6303), so results reproduce exactly.

---

## Authors

- **Manasa Kanakapura Prakash** · [LinkedIn](https://www.linkedin.com/in/manasa-prakash-a53b57214/) · [GitHub](https://github.com/overfitandchilll)
- **Semantha Xavier**

M.S. Applied Statistics and Data Science, University of Texas at Arlington.

## References

- Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. https://doi.org/10.1109/TBME.2008.2005954
- Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., & Kording, K. P. (2017). The need to approximate the use-case in clinical machine learning. *GigaScience*, 6(5). https://doi.org/10.1093/gigascience/gix019
- Little, M. (2007). Parkinsons [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C59C74

The full reference list is in the [report](report/Project_Report.pdf).

## License

Code: [MIT](LICENSE). Data: CC BY 4.0, from the UCI Machine Learning Repository (see [`data/README.md`](data/README.md)).
