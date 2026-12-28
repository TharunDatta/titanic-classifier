# Titanic Survival Classifier

Titanic survival decision tree (max depth 4), selected in advance. Four passenger features, a stratified 80/20 split (seed 42), training-only median imputation, a majority baseline, held-out accuracy, confusion matrix, Brier probability MSE, feature importance and depth 1–12 comparison. The entire preprocessing/model pipeline is persisted for use in the interactive Streamlit app.

Run `python -m pip install -r requirements.txt` and `python train.py` or open the notebook. Dataset: Titanic Kaggle training sample (packaged by Gradio); see https://www.kaggle.com/competitions/titanic/data. Read `outputs/results.md` for computed results and limitations.

The saved model is trusted local code from this project. Do not load unrelated joblib files.

## Accuracy improvement (optional extension)

Run `python improve.py` after the baseline tree is trained, or open `accuracy_improvement.ipynb`. This compares 52 configurations across two feature sets using repeated, stratified training-only cross-validation. The selected histogram gradient-boosting pipeline uses the original four predictors, achieving 80.4% on the original 179-record holdout versus the depth-4 tree's 77.7%. Mean CV accuracy 82.9%; training accuracy 90.6% does **not** establish 90% generalization. The 90% held-out target was not achieved.

Review `outputs/accuracy_improvement.md`, `outputs/accuracy_benchmark.csv`, and the comparison chart. Both model pipelines and metadata are exported separately. The baseline decision-tree model stays unchanged.
