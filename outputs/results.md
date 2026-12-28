# Decision tree results

- Target: survived (0/1); features: ticket class, recorded sex, age and fare.
- Stratified holdout: 712 training / 179 testing. Seed 42.
- Majority baseline accuracy: **61.5%**; depth-4 model held-out accuracy: **77.7%** (16.2 percentage-point lift).
- Training accuracy: 83.1%; Brier/probability MSE: 0.154 (lower is better).
- True negatives 105, false positives 5, false negatives 35, true positives 34 (rows actual, columns predicted).
- Most important feature: sex (59.9% of cumulative impurity reduction).
- Depth-12 train/test gap: 13.9 percentage points. Deeper trees can learn training-specific patterns; generalization need not improve.
- Limitations: The historical training subset is small, some ages are missing, observed associations may reflect unmeasured confounding, and the probabilities are not calibrated for decisions about real people. Tree impurity importance is not causal. Depth 4 was predefined; test curves are illustrative only.

The complete pipeline is saved (`model.joblib`) for the interactive survival app, with its feature order and version in `model_metadata.json`.
