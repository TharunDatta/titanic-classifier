# %% [markdown]
# # Titanic survival: a supervised decision tree
# Predict whether a passenger survived (target: 0=no, 1=yes) using ticket class, recorded sex, age,
# and fare. Choose a depth-4 tree in advance; compare against a majority-class model.
# Depth experiments illustrate fit vs generalization, rather than selecting the final model from the test set.

# %%
from pathlib import Path
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, mean_squared_error

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = ROOT/"outputs"; OUT.mkdir(exist_ok=True)
FEATURES=["pclass","sex","age","fare"]
raw=pd.read_csv(ROOT/"data/titanic.csv")
df=raw[["Pclass","Sex","Age","Fare","Survived"]].rename(columns=str.lower).copy()
df["sex"]=df.sex.map({"male":0,"female":1})
assert df.sex.notna().all()
X=df[FEATURES]; y=df.survived.astype(int)
print("Rows:",len(X),"\nMissing feature counts:\n",X.isna().sum().to_string())
print("Encoded sex: male=0, female=1. Age will be imputed with the median learned only from training data.")

# %% [markdown]
# ## 80/20 stratified split and baseline
# Split before fitting any imputer. Train the most-frequent-class baseline on training labels only.

# %%
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
print(f"Training: {len(X_train)} | Testing: {len(X_test)}")
assert not set(X_train.index).intersection(X_test.index)
print(f"Survival prevalence: train {y_train.mean():.1%}, test {y_test.mean():.1%}")
baseline=DummyClassifier(strategy="most_frequent").fit(X_train,y_train)
base_score=accuracy_score(y_test,baseline.predict(X_test))
print(f"Baseline held-out accuracy: {base_score:.3f}")

# %% [markdown]
# ## Fit a predefined depth-4 decision tree and evaluate
# All preprocessing is bundled in a pipeline so deployment receives exactly the same treatment.
# Confusion matrix rows represent actual outcomes, columns represent predicted outcomes.
# Probability MSE is reported as a Brier score (not a regression error metric).

# %%
def make_model(depth):
    return Pipeline([("impute",SimpleImputer(strategy="median")),("tree",DecisionTreeClassifier(max_depth=depth,random_state=42))])

model=make_model(4).fit(X_train,y_train)
prediction=model.predict(X_test)
prob=model.predict_proba(X_test)[:,list(model.classes_).index(1)]
accuracy=accuracy_score(y_test,prediction)
train_accuracy=accuracy_score(y_train,model.predict(X_train))
cm=confusion_matrix(y_test,prediction,labels=[0,1])
tn,fp,fn,tp=map(int,cm.ravel())
brier=mean_squared_error(y_test,prob)
print(f"Depth-4 tree test accuracy: {accuracy:.3f}; training accuracy: {train_accuracy:.3f}; probability MSE (Brier): {brier:.3f}")
print("Classification report:\n",classification_report(y_test,prediction,target_names=["Did not survive","Survived"],zero_division=0))
print("Confusion matrix [actual rows, predicted columns]:\n",cm)
print(f"TN={tn}: actual non-survivor correctly predicted non-survivor; FP={fp}: actual non-survivor predicted survivor.")
print(f"FN={fn}: actual survivor predicted non-survivor; TP={tp}: actual survivor correctly predicted survivor.")
print(f"Accuracy lift over majority baseline: {(accuracy-base_score)*100:.1f} percentage points.")
pd.DataFrame(cm,index=["Actual no","Actual yes"],columns=["Predicted no","Predicted yes"]).to_csv(OUT/"confusion_matrix.csv")
fig,ax=plt.subplots(figsize=(6.8,5.4))
im=ax.imshow(cm,cmap="Blues",vmin=0)
for i in range(2):
    for j in range(2):
        ax.text(j,i,f"{cm[i,j]}\n{[['TN','FP'],['FN','TP']][i][j]}",ha="center",va="center",fontsize=15,fontweight="bold",color="white" if cm[i,j]>cm.max()/2 else "#173B55")
ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["No","Yes"],yticklabels=["No","Yes"],xlabel="Predicted survival",ylabel="Actual survival",title="Decision tree confusion matrix | held-out passengers")
fig.tight_layout();fig.savefig(OUT/"confusion_matrix.png",dpi=170,bbox_inches="tight");plt.show();plt.close(fig)

# %% [markdown]
# ## Depth 1–12: diagnostic of overfitting
# The final model stays depth=4. The test curves are shown solely as a teaching diagnostic, not used for model selection.

# %%
records=[]
for depth in range(1,13):
    candidate=make_model(depth).fit(X_train,y_train)
    records.append({"max_depth":depth,"train_accuracy":accuracy_score(y_train,candidate.predict(X_train)),"test_accuracy":accuracy_score(y_test,candidate.predict(X_test))})
curve=pd.DataFrame(records)
print(curve.round(3).to_string(index=False))
curve.to_csv(OUT/"depth_comparison.csv",index=False)
fig,ax=plt.subplots(figsize=(9.5,5.5))
ax.plot(curve.max_depth,curve.train_accuracy*100,"o-",label="Training",color="#26759B",linewidth=2)
ax.plot(curve.max_depth,curve.test_accuracy*100,"s-",label="Held-out test (diagnostic)",color="#C27A37",linewidth=2)
ax.axvline(4,linestyle=":",color="#627886",label="Preselected depth 4")
ax.axhline(base_score*100,linestyle="--",color="#9A9A9A",label="Majority baseline")
ax.set(title="Tree depth: training fit vs generalization",xlabel="Maximum tree depth",ylabel="Accuracy (%)",xticks=range(1,13),ylim=(50,102))
ax.grid(alpha=.25);ax.legend(loc="lower right");fig.tight_layout()
fig.savefig(OUT/"depth_overfitting.png",dpi=170,bbox_inches="tight");plt.show();plt.close(fig)

# %% [markdown]
# ## Feature importance, limitations and model artifact
# Tree importances represent impurity reduction, not causal influence.
# Persist the complete trained pipeline; consumers must use the same named and ordered features.

# %%
importance=pd.Series(model.named_steps["tree"].feature_importances_,index=FEATURES).sort_values(ascending=False)
print("Impurity-based feature importance:\n",importance.round(3).to_string())
importance.to_csv(OUT/"feature_importance.csv",header=["importance"])
model_path=OUT/"model.joblib"
joblib.dump(model,model_path)
sha=hashlib.sha256(model_path.read_bytes()).hexdigest()
meta={"features":FEATURES,"encoding":{"male":0,"female":1},"target":"survived","tree_max_depth":4,
      "training_rows":len(X_train),"test_rows":len(X_test),"test_accuracy":accuracy,"train_accuracy":train_accuracy,
      "baseline_accuracy":base_score,"probability_mse":brier,"confusion_matrix":cm.tolist(),
      "feature_importance":importance.to_dict(),"sklearn_version":sklearn.__version__,"model_sha256":sha}
(OUT/"model_metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
assert np.isclose(joblib.load(model_path).predict_proba(X_test.iloc[[0]])[0].sum(),1)
gap12=(curve.iloc[-1].train_accuracy-curve.iloc[-1].test_accuracy)*100
results=f"""# Decision tree results

- Target: survived (0/1); features: ticket class, recorded sex, age and fare.
- Stratified holdout: {len(X_train)} training / {len(X_test)} testing. Seed 42.
- Majority baseline accuracy: **{base_score:.1%}**; depth-4 model held-out accuracy: **{accuracy:.1%}** ({(accuracy-base_score)*100:.1f} percentage-point lift).
- Training accuracy: {train_accuracy:.1%}; Brier/probability MSE: {brier:.3f} (lower is better).
- True negatives {tn}, false positives {fp}, false negatives {fn}, true positives {tp} (rows actual, columns predicted).
- Most important feature: {importance.index[0]} ({importance.iloc[0]:.1%} of cumulative impurity reduction).
- Depth-12 train/test gap: {gap12:.1f} percentage points. Deeper trees can learn training-specific patterns; generalization need not improve.
- Limitations: The historical training subset is small, some ages are missing, observed associations may reflect unmeasured confounding, and the probabilities are not calibrated for decisions about real people. Tree impurity importance is not causal. Depth 4 was predefined; test curves are illustrative only.

The complete pipeline is saved (`model.joblib`) for the interactive survival app, with its feature order and version in `model_metadata.json`.
"""
print(results)
(OUT/"results.md").write_text(results,encoding="utf-8")
