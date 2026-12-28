# Accuracy improvement report

- **Target:** greater than 90% on held-out passengers; **not achieved**.
- Original mandatory depth-4 tree: **77.65%** held-out accuracy.
- Selected model: **HistGradientBoostingClassifier**, configuration `hist_leaf9`, baseline feature set.
- Evaluated 52 configurations (26 algorithms/settings × 2 feature sets), 10 repeated CV folds per configuration on the training subset only.
- Selected configuration: mean CV accuracy **82.86%** (SD 1.90%).
- Held-out accuracy **80.45%** (+2.79 percentage points from the baseline tree);
  144/179 correct, confusion matrix [[97, 13], [22, 47]].
- Training accuracy 90.59%; this is not a generalization score. Brier score 0.153.
- Same 80/20 stratified split, original 179-passenger holdout. The holdout was previously used for the baseline tree diagnostic, not candidate selection.
- Expanded pre-disaster features evaluated: name title, family size, siblings/spouses, parents/children, fare per family member, travelling alone, embarkation and deck. No outcome-derived variables or holdout labels were used to train/tune the candidate.
- Limitation: the dataset contains only 891 passengers and limited pre-disaster predictors. The winner's CV estimate is subject to selection optimism across configurations. A separate independent cohort would be required for stronger evidence. A >90% training result is not proof of >90% test performance.

The original `model.joblib` and `model_metadata.json` are preserved; optional enhanced model and metadata are saved separately for the interactive survival app.
