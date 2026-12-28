# %% [markdown]
# # Accuracy improvement experiment
# Aim to exceed 90% genuine generalization accuracy without altering the baseline depth-4 decision tree.
# Compare 52 configurations in repeated stratified 5-fold CV on the original 712 training passengers only.
# The 179-passenger holdout from the original experiment is kept out of model selection. Its original tree score
# was already reported, so it is an existing holdout rather than a new external test cohort.
# Do not use passenger identifiers, survival of relatives, lifeboat information, or outcome-derived features.

# %%
from pathlib import Path
import hashlib
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, VotingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, brier_score_loss, classification_report
from threadpoolctl import threadpool_limits
warnings.filterwarnings("ignore",category=FutureWarning,message="The `probability` parameter was deprecated.*")

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT=ROOT/"outputs"; OUT.mkdir(exist_ok=True)
data=pd.read_csv(ROOT/"data/titanic.csv")
base_cols=['pclass','sex','age','fare']
X=data[['Pclass','Sex','Age','Fare','SibSp','Parch','Embarked']].rename(columns=str.lower).copy()
X.sex=X.sex.map({'male':0,'female':1})
X['family_size']=X.sibsp+X.parch+1
X['fare_per_family']=X.fare/X.family_size
X['is_alone']=(X.family_size==1).astype(int)
title=data.Name.str.extract(r',\s*([^.]+)\.')[0].str.strip().replace({'Mlle':'Miss','Ms':'Miss','Mme':'Mrs'})
X['title']=title.where(title.isin(['Mr','Mrs','Miss','Master']),'Other')
X['deck']=data.Cabin.fillna('Unknown').str[0].replace({'U':'Unknown','T':'Unknown'})
X['embarked']=X.embarked.fillna('Unknown')
expanded_cols=list(X.columns)
cat=['embarked','title','deck']
num=[c for c in expanded_cols if c not in cat]
y=data.Survived.astype(int)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
assert not set(Xtr.index).intersection(Xte.index)
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=135)
print(f"Train: {len(Xtr)} | Holdout: {len(Xte)} | CV: 10 folds over 2 repeats")
print("Baseline features:", base_cols)
print("Expanded features:", expanded_cols)

# %% [markdown]
# ## Candidate construction
# Compare the four baseline input features with train-time imputation/scaling, and an expanded feature set.
# The additional features describe passenger information present before the disaster. All fitted preprocessing
# remains inside the cross-validation pipelines. The expanded feature set is not automatically assumed better.

# %%
def pipeline(clf,expanded):
    if not expanded:
        return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),clf)
    return make_pipeline(ColumnTransformer([
        ('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)]),clf)

def models():
    candidates={
        'depth4_tree':DecisionTreeClassifier(max_depth=4,random_state=42),
        'logistic_C1':LogisticRegression(C=1,max_iter=2000),
        'logistic_C0.2':LogisticRegression(C=.2,max_iter=2000),
        'rf_depth5_leaf2':RandomForestClassifier(n_estimators=250,max_depth=5,min_samples_leaf=2,random_state=42,n_jobs=1),
        'rf_depth8_leaf3':RandomForestClassifier(n_estimators=250,max_depth=8,min_samples_leaf=3,random_state=42,n_jobs=1),
        'extra_depth7_leaf3':ExtraTreesClassifier(n_estimators=250,max_depth=7,min_samples_leaf=3,random_state=42,n_jobs=1),
        'gb_depth2':GradientBoostingClassifier(n_estimators=120,max_depth=2,learning_rate=.05,random_state=42),
        'gb_depth3':GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=.035,random_state=42),
        'hist_leaf9':HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=9,min_samples_leaf=12,l2_regularization=1,random_state=42),
        'svm_C2':SVC(C=2,gamma='scale',probability=True,random_state=42),
        'svm_C5':SVC(C=5,gamma='scale',probability=True,random_state=42)
    }
    for leaf in [5,9,15]:
        for lr,its,reg in [(.05,200,1),(.1,120,2),(.08,180,4)]:
            candidates[f"hist_{leaf}_{lr}_{its}_{reg}"]=HistGradientBoostingClassifier(max_iter=its,max_leaf_nodes=leaf,min_samples_leaf=10,learning_rate=lr,l2_regularization=reg,random_state=42)
    for depth in [3,4,5,6]:
        candidates[f"tree_{depth}_leaf5"]=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=5,random_state=42)
    candidates["soft_vote"]=VotingClassifier([
        ('hist',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=9,min_samples_leaf=12,l2_regularization=1,random_state=42)),
        ('rf',RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=3,random_state=42,n_jobs=1)),
        ('et',ExtraTreesClassifier(n_estimators=200,max_depth=7,min_samples_leaf=3,random_state=42,n_jobs=1))],voting='soft',weights=[2,1,1])
    candidates["ada_stumps"]=AdaBoostClassifier(n_estimators=100,learning_rate=.05,random_state=42)
    return candidates
candidates=models()
print(len(candidates),"model configurations x 2 feature sets =",2*len(candidates),"total.")

# %% [markdown]
# ## Training-only selection
# Select strictly by mean CV accuracy (standard deviation as secondary tie-breaker).
# Avoid choosing a model by its test performance. Each row represents 10 validation runs.

# %%
records=[]
for expanded in [False,True]:
    cols=expanded_cols if expanded else base_cols
    for name,clf in candidates.items():
        with threadpool_limits(limits=2):
            scores=cross_validate(pipeline(clone(clf),expanded),Xtr[cols],ytr,cv=cv,scoring='accuracy',n_jobs=2,error_score='raise')['test_score']
        records.append({'name':name,'features':'expanded' if expanded else 'baseline','mean_cv':float(scores.mean()),'std_cv':float(scores.std())})
ranking=pd.DataFrame(records).sort_values(['mean_cv','std_cv'],ascending=[False,True]).reset_index(drop=True)
ranking.to_csv(OUT/"accuracy_benchmark.csv",index=False)
print(ranking.round(4).to_string(index=False))
winner=ranking.iloc[0]
chosen_expanded=winner.features=='expanded'
features=expanded_cols if chosen_expanded else base_cols
print("\nSelected before holdout evaluation:",winner['name'],winner.features)
print(f"Mean CV {winner.mean_cv:.2%}; fold standard deviation {winner.std_cv:.2%}")

# %% [markdown]
# ## Final comparison on the original holdout
# Fit only the selected candidate on all training examples; evaluate it on the fixed holdout.
# Report the training result separately. It must never be represented as generalization accuracy.

# %%
chosen=pipeline(clone(candidates[winner['name']]),chosen_expanded)
with threadpool_limits(limits=2):
    chosen.fit(Xtr[features],ytr)
    pred=chosen.predict(Xte[features])
    prob=chosen.predict_proba(Xte[features])[:,list(chosen.classes_).index(1)]
    train_score=accuracy_score(ytr,chosen.predict(Xtr[features]))
score=accuracy_score(yte,pred)
cm=confusion_matrix(yte,pred,labels=[0,1])
brier=brier_score_loss(yte,prob)
reference=json.loads((OUT/"model_metadata.json").read_text())
original=reference['test_accuracy']
print(f"Original tree test: {original:.2%} | Improved model: {score:.2%} | Change: {(score-original)*100:+.2f} percentage points")
print(f"Training accuracy: {train_score:.2%} | Brier score: {brier:.3f}")
print(cm)
print(classification_report(yte,pred,zero_division=0))
pd.DataFrame(cm,index=["Actual no","Actual yes"],columns=["Predicted no","Predicted yes"]).to_csv(OUT/"enhanced_confusion_matrix.csv")
fig,ax=plt.subplots(figsize=(8,4.8))
labels=['Original tree (test)','Selected model (test)','Selected model (CV)','Selected model (train)']
values=[original,score,float(winner.mean_cv),train_score]
bars=ax.barh(labels,[100*v for v in values],color=['#899CA8','#137A9A','#278B95','#D29A4E'])
ax.axvline(90,color='#A33F3F',ls='--',label='90% target',linewidth=1.5)
for index,(bar,value) in enumerate(zip(bars,values)):
    ax.text(100*value-1.5,bar.get_y()+bar.get_height()/2,f'{value:.1%}',ha='right',va='center',color='#17384A' if index in [0,3] else 'white',fontweight='bold')
ax.invert_yaxis();ax.set(xlim=(0,109),xlabel='Accuracy (%)',title='Accuracy on training and validation are distinct')
ax.text(90,1.012,'90% target',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=10,color='#A33F3F')
ax.set_title('Accuracy on training and validation are distinct',pad=28)
fig.tight_layout()
fig.savefig(OUT/"accuracy_comparison.png",dpi=170,bbox_inches='tight');plt.show();plt.close(fig)

# %% [markdown]
# ## Export the optional enhanced model
# The baseline depth-4 tree remains unchanged. The original and enhanced pipelines are separately deployable.
# The selected configuration uses only the original four features in this run, so app inputs need not change.

# %%
model_path=OUT/"enhanced_model.joblib"
joblib.dump(chosen,model_path)
meta={'features':features,'encoding':{'male':0,'female':1},'target':'survived',
      'model_name':type(chosen.steps[-1][1]).__name__,'configuration':str(winner['name']),
      'feature_set':str(winner.features),'training_rows':len(Xtr),'test_rows':len(Xte),
      'training_accuracy':float(train_score),'test_accuracy':float(score),
      'baseline_accuracy':reference['baseline_accuracy'],'original_tree_test_accuracy':float(original),
      'mean_cv_accuracy':float(winner.mean_cv),'cv_std_accuracy':float(winner.std_cv),
      'configurations_evaluated':len(ranking),'probability_mse':float(brier),'confusion_matrix':cm.tolist(),
      'sklearn_version':sklearn.__version__,'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest()}
(OUT/"enhanced_model_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
report=f"""# Accuracy improvement report

- **Target:** greater than 90% on held-out passengers; **{'achieved' if score>.9 else 'not achieved'}**.
- Original mandatory depth-4 tree: **{original:.2%}** held-out accuracy.
- Selected model: **{meta['model_name']}**, configuration `{winner['name']}`, {winner.features} feature set.
- Evaluated {len(ranking)} configurations (26 algorithms/settings × 2 feature sets), 10 repeated CV folds per configuration on the training subset only.
- Selected configuration: mean CV accuracy **{winner.mean_cv:.2%}** (SD {winner.std_cv:.2%}).
- Held-out accuracy **{score:.2%}** ({(score-original)*100:+.2f} percentage points from the baseline tree);
  {int(np.trace(cm))}/{len(yte)} correct, confusion matrix {cm.tolist()}.
- Training accuracy {train_score:.2%}; this is not a generalization score. Brier score {brier:.3f}.
- Same 80/20 stratified split, original 179-passenger holdout. The holdout was previously used for the baseline tree diagnostic, not candidate selection.
- Expanded pre-disaster features evaluated: name title, family size, siblings/spouses, parents/children, fare per family member, travelling alone, embarkation and deck. No outcome-derived variables or holdout labels were used to train/tune the candidate.
- Limitation: the dataset contains only 891 passengers and limited pre-disaster predictors. The winner's CV estimate is subject to selection optimism across configurations. A separate independent cohort would be required for stronger evidence. A >90% training result is not proof of >90% test performance.

The original `model.joblib` and `model_metadata.json` are preserved; optional enhanced model and metadata are saved separately for the interactive survival app.
"""
(OUT/"accuracy_improvement.md").write_text(report,encoding='utf-8')
print(report)
