import json, joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve
from .config import PROCESSED, CHARTS, RANDOM_STATE

NON_FEATURES={'date','target_date','target_tomorrow_unhealthy','tomorrow_aqi_max'}
def _numeric_features(df): return [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
def evaluate(y,pred,prob):
    out={'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'positive_rate':float(np.mean(y)),'predicted_positive_rate':float(np.mean(pred)),'n_test':int(len(y))}
    if pd.Series(y).nunique()==2:
        out['roc_auc']=roc_auc_score(y,prob); out['pr_auc']=average_precision_score(y,prob)
    out['confusion_matrix']=confusion_matrix(y,pred,labels=[0,1]).tolist(); return out

def train_models(df):
    if len(df)<100: raise ValueError('At least 100 dated observations are required for modeling.')
    features=_numeric_features(df)
    if set(features)&NON_FEATURES: raise AssertionError('Future/target leakage found in feature list.')
    split=int(len(df)*.70); train,test=df.iloc[:split].copy(),df.iloc[split:].copy()
    Xtr,Xte=train[features],test[features]; ytr=train.target_tomorrow_unhealthy.astype(int); yte=test.target_tomorrow_unhealthy.astype(int)
    if ytr.nunique()<2 or yte.nunique()<2: raise ValueError('Training and test periods must each contain both target classes.')
    models={
      'dummy_most_frequent':Pipeline([('impute',SimpleImputer(strategy='median')),('model',DummyClassifier(strategy='most_frequent',random_state=RANDOM_STATE))]),
      'logistic_regression':Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE))]),
      'random_forest':Pipeline([('impute',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=400,min_samples_leaf=4,class_weight='balanced_subsample',random_state=RANDOM_STATE,n_jobs=-1))])}
    metrics={'_metadata':{'prediction_cutoff':'end of current calendar day','target':'next calendar day county maximum AQI > 50','train_start':str(train.date.min().date()),'train_end':str(train.date.max().date()),'test_start':str(test.date.min().date()),'test_end':str(test.date.max().date()),'n_train':len(train),'n_test':len(test),'features':features}}
    preds=test[['date','target_date','target_tomorrow_unhealthy']].copy()
    for name,m in models.items():
        m.fit(Xtr,ytr); prob=m.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        metrics[name]=evaluate(yte,pred,prob); preds[f'{name}_prob']=prob; preds[f'{name}_prediction']=pred; joblib.dump(m,PROCESSED/f'{name}.joblib')
    preds.to_csv(PROCESSED/'predictions.csv',index=False); (PROCESSED/'metrics.json').write_text(json.dumps(metrics,indent=2))
    rf=models['random_forest'].named_steps['model']; imp=pd.DataFrame({'feature':features,'importance':rf.feature_importances_}).sort_values('importance',ascending=False); imp.to_csv(PROCESSED/'feature_importance.csv',index=False)
    return metrics,preds,imp,yte

def charts(df,metrics,preds,imp,yte):
    CHARTS.mkdir(parents=True,exist_ok=True)
    plt.figure(figsize=(10,4)); plt.plot(df.date,df.aqi_max,lw=.8); plt.axhline(50,color='orange',ls='--',label='AQI 50 threshold'); plt.legend(); plt.title('Allegheny County Daily Maximum AQI'); plt.ylabel('AQI'); plt.tight_layout(); plt.savefig(CHARTS/'aqi_over_time.png',dpi=180); plt.close()
    monthly=df.groupby(df.date.dt.month).target_tomorrow_unhealthy.mean()*100; plt.figure(figsize=(8,4)); monthly.plot(kind='bar'); plt.ylabel('Next-day AQI > 50 (%)'); plt.xlabel('Current month'); plt.title('Next-Day Elevated-AQI Rate by Current Month'); plt.tight_layout(); plt.savefig(CHARTS/'monthly_unhealthy_rate.png',dpi=180); plt.close()
    cm=np.array(metrics['random_forest']['confusion_matrix']); plt.figure(figsize=(4,4)); plt.imshow(cm,cmap='Blues'); plt.xticks([0,1],['≤50','>50']); plt.yticks([0,1],['≤50','>50']); plt.xlabel('Predicted'); plt.ylabel('Actual');
    for i in range(2):
      for j in range(2): plt.text(j,i,cm[i,j],ha='center',va='center')
    plt.title('Random Forest Confusion Matrix'); plt.tight_layout(); plt.savefig(CHARTS/'confusion_matrix.png',dpi=180); plt.close()
    p,r,_=precision_recall_curve(yte,preds.random_forest_prob); plt.figure(figsize=(5,4)); plt.plot(r,p); plt.axhline(float(np.mean(yte)),color='gray',ls='--',label='positive-rate baseline'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Random Forest Precision–Recall'); plt.legend(); plt.tight_layout(); plt.savefig(CHARTS/'precision_recall.png',dpi=180); plt.close()
    top=imp.head(15).sort_values('importance'); plt.figure(figsize=(8,5)); plt.barh(top.feature,top.importance); plt.title('Random Forest Impurity-Based Feature Importance'); plt.tight_layout(); plt.savefig(CHARTS/'feature_importance.png',dpi=180); plt.close()
