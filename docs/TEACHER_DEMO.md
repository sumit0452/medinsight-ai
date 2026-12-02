# College demo and viva

## Aim
To implement and evaluate a supervised machine learning system for classification of five labelled public medical datasets, compare algorithms, and explain model predictions through an interactive browser dashboard.

## Demonstration sequence
Before class, double-click run_windows.bat, prepare all five datasets online, and verify each module. Keep a backup of the extracted project. Start with the offline breast cancer module and load a held-out example. Explain eight input features, the train/test counts, and target mapping. Choose Random Forest, analyze the record, show the class and score, then explain the ROC, confusion matrix, local Shapley values and global permutation importance. Switch to SVM or Logistic Regression. Download the PDF. Switch to the four other modules and repeat. Never use identifiable patient records. The results are academic only, not medical advice.

## Viva questions
- **What is supervised learning?** Training a model on examples with known target labels.
- **Why classification, not regression?** The target is a binary dataset class (0/1); the model also outputs a score.
- **Why three algorithms?** RF learns nonlinear interactions through an ensemble of trees; LR models a linear log-odds boundary; SVM uses a kernel-based separating boundary.
- **What is data leakage?** Information from held-out samples influences training. We remove exact duplicates before splitting and fit preprocessing only on training data.
- **Why use stratification?** Preserve class proportions in train and test subsets.
- **Why not just accuracy?** Class imbalance can make accuracy misleading. Precision, recall, F1, AUC and the confusion matrix reveal complementary behavior.
- **What does recall mean?** Fraction of positive-labelled test records correctly classified.
- **What is ROC-AUC?** Ability of scores to rank positive above negative labels across thresholds.
- **What is local explainability?** Contributions relative to one reference input; exact Shapley weights average contributions over subsets. Not a causal explanation.
- **Can the model diagnose disease?** No. It predicts labels in historical datasets and lacks external clinical validation. The scores are not calibrated personal risk estimates.
- **Future scope?** External validation, calibration, fairness analysis, more representative datasets, consent/privacy and clinical review before any real-world use.
