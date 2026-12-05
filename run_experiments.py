"""Download, explore, compare, tune and evaluate reproducible Titanic pipelines.

Usage: python run_experiments.py
All choices are frozen using training CV before any test predictions are made.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import platform
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
    cross_validate, GridSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder,
    StandardScaler, MinMaxScaler, RobustScaler)
from components import FeatureBuilder

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'
FIG = OUT / 'figures'
COMMIT = 'a29a0141d20e156043ec257a64c8de3b3a03fd6e'
URL = f'https://raw.githubusercontent.com/mwaskom/seaborn-data/{COMMIT}/titanic.csv'
SEED = 42
EXPECTED_SHA256 = '81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2'
RAW_FEATURES = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']
BASE_FEATURES = ['pclass', 'sibsp', 'parch', 'fare']
SCORING = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall',
           'f1': 'f1', 'roc_auc': 'roc_auc'}


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                      default=str), encoding='utf-8')


def config(name, imputation='mean', encoding='onehot', scaling='standard',
           selection=False, engineered=True):
    return dict(experiment=name, imputation=imputation, encoding=encoding,
                scaling=scaling, selection=selection, engineered=engineered)


CONFIGS = [
    config('Base', 'none', 'none', 'none', engineered=False),
    config('Exp-1'),
    config('Exp-2', 'median', 'ordinal', 'minmax', True),
    config('Exp-3', 'most_frequent', 'onehot', 'robust', True),
    config('A-Median', 'median'),
    config('A-Mode', 'most_frequent'),
    config('A-Ordinal', encoding='ordinal'),
    config('A-NoScale', scaling='none'),
    config('A-MinMax', scaling='minmax'),
    config('A-Robust', scaling='robust'),
    config('A-Select8', selection=True),
    config('A-NoDerived', engineered=False),
]


def build_pipeline(cfg, model_name):
    if cfg['experiment'] == 'Base':
        prep = ColumnTransformer([('raw_numeric', 'passthrough', BASE_FEATURES)],
                                 remainder='drop')
    else:
        nums = ['pclass', 'age', 'sibsp', 'parch', 'fare']
        cats = ['sex', 'embarked']
        if cfg['engineered']:
            nums += ['family_size', 'fare_per_person', 'is_alone']
            cats += ['age_group']
        scale = {'none': 'passthrough', 'standard': StandardScaler(),
                 'minmax': MinMaxScaler(), 'robust': RobustScaler()}[cfg['scaling']]
        encoder = (OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                   if cfg['encoding'] == 'onehot' else
                   OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        prep = ColumnTransformer([
            ('num', Pipeline([('impute', SimpleImputer(strategy=cfg['imputation'])),
                              ('scale', scale)]), nums),
            ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('encode', encoder)]), cats)
        ], remainder='drop', verbose_feature_names_out=False)
    estimator = (LogisticRegression(C=1.0, solver='liblinear', max_iter=5000,
                                    random_state=SEED)
                 if model_name == 'LogisticRegression' else
                 RandomForestClassifier(n_estimators=150, max_depth=6,
                    min_samples_leaf=2, n_jobs=1, random_state=SEED))
    return Pipeline([
        ('features', FeatureBuilder(enabled=cfg['engineered'])),
        ('preprocess', prep),
        ('select', SelectKBest(f_classif, k=8) if cfg['selection'] else 'passthrough'),
        ('model', estimator)
    ])


def metrics(y, probability):
    pred = (probability >= 0.5).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, probability))}


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=190, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_final_evaluation(y_test, predictions, winner_key):
    fig,ax=plt.subplots(1,2,figsize=(10,3.8))
    for model_name in ['LogisticRegression','RandomForest']:
        key=winner_key if winner_key.endswith('|'+model_name) else 'Tuned|'+model_name
        fpr,tpr,_=roc_curve(y_test,predictions[key])
        label=('Final RF' if model_name=='RandomForest' else 'Tuned LR')
        ax[0].plot(fpr,tpr,label=f'{label} AUC={roc_auc_score(y_test,predictions[key]):.3f}')
    ax[0].plot([0,1],[0,1],'--',c='#8899aa',lw=1)
    ax[0].set(title='Held-out ROC (179 passengers)',xlabel='False positive rate',ylabel='True positive rate')
    ax[0].legend(fontsize=8,loc='lower right')
    cm=confusion_matrix(y_test,np.asarray(predictions[winner_key])>=0.5)
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax[1])
    ax[1].set(title='CV-selected final model: confusion matrix',xlabel='Predicted (0 / 1)',ylabel='Actual (0 / 1)')
    fig.tight_layout();savefig(fig,'final_roc_cm.png')
    return cm


def eda(raw, X_train, y_train):
    """Data-dependent exploratory decisions use the training set only."""
    train = X_train.assign(survived=y_train)
    missing = pd.DataFrame({'missing': X_train.isna().sum(),
                            'percent': X_train.isna().mean() * 100})
    missing.to_csv(OUT / 'missing_train.csv', encoding='utf-8-sig')
    outliers = []
    for col in ['age', 'fare', 'sibsp', 'parch']:
        series = X_train[col].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        count = int(((series < lower) | (series > upper)).sum())
        outliers.append(dict(column=col, lower=lower, upper=upper,
                             outliers=count, observed=len(series)))
    pd.DataFrame(outliers).to_csv(OUT / 'outliers_train.csv', index=False)
    X_train.describe(include='all').to_csv(OUT / 'describe_train.csv', encoding='utf-8-sig')
    train.corr(numeric_only=True).to_csv(OUT / 'correlation_train.csv')
    train.groupby('sex')['survived'].agg(['mean','count']).to_csv(OUT/'survival_by_sex.csv')
    train.groupby('pclass')['survived'].agg(['mean','count']).to_csv(OUT/'survival_by_class.csv')
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.35))
    m = missing.sort_values('percent', ascending=False)
    sns.barplot(x=m.index, y=m['percent'], ax=ax[0], color='#15978f')
    ax[0].set(title='Missing values (training set)', ylabel='Missing (%)', xlabel='')
    ax[0].tick_params(axis='x', rotation=25)
    for i, val in enumerate(m['percent']):
        ax[0].text(i, val + 0.4, f'{val:.1f}%', ha='center', fontsize=8)
    sns.histplot(data=train, x='age', hue='survived', multiple='layer', bins=22,
                 palette=['#a3b4c6','#15978f'], ax=ax[1])
    ax[1].set(title='Age distribution by outcome', xlabel='Age (years)')
    fig.tight_layout()
    savefig(fig, 'eda_missing_age.png')
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.0))
    sns.boxplot(data=train, x='survived', y='fare', color='#70bcb5', ax=ax[0,0])
    ax[0,0].set(title='Fare outliers', xlabel='Survived (0 / 1)', ylabel='Fare')
    sns.histplot(data=train, x='fare', bins=28, color='#15978f', ax=ax[0,1])
    ax[0,1].set(title='Right-skewed fare distribution', xlabel='Fare')
    sns.heatmap(train.corr(numeric_only=True), annot=True, fmt='.2f', cmap='RdBu_r',
                vmin=-1, vmax=1, center=0, square=True, cbar=False, annot_kws={'size':8}, ax=ax[1,0])
    ax[1,0].set(title='Numeric correlation (training only)')
    sns.countplot(data=train, x='survived', color='#15978f', ax=ax[1,1])
    ax[1,1].set(title='Target distribution (training only)', xlabel='Survived (0 / 1)')
    fig.tight_layout(pad=2.0)
    savefig(fig, 'eda_box_corr_target.png')
    return missing, outliers


def main():
    start = time.perf_counter()
    for directory in [DATA, OUT, FIG]:
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
        handlers=[logging.FileHandler(OUT/'execution.log', mode='w', encoding='utf-8'),
                  logging.StreamHandler()], force=True)
    sns.set_theme(style='whitegrid', context='notebook', font='DejaVu Sans')
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 9, 'axes.titlesize': 11})
    path = DATA/'titanic.csv'
    if not path.exists():
        response = requests.get(URL, timeout=45)
        response.raise_for_status()
        path.write_bytes(response.content)
        logging.info('DOWNLOAD HTTP %s bytes=%s', response.status_code, len(response.content))
    raw_bytes = path.read_bytes()
    assert hashlib.sha256(raw_bytes).hexdigest() == EXPECTED_SHA256, 'Source checksum mismatch'
    raw = pd.read_csv(io.BytesIO(raw_bytes))
    assert raw.shape == (891, 15), 'Unexpected source snapshot'
    assert raw.survived.isin([0,1]).all()
    X = raw[RAW_FEATURES].copy()
    y = raw['survived'].astype(int)
    assert not X[BASE_FEATURES].isna().any().any()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    assert set(X_train.index).isdisjoint(X_test.index)
    split = pd.DataFrame({'row_id': X.index, 'split': np.where(X.index.isin(X_train.index),'train','test')})
    split.to_csv(OUT/'split_manifest.csv', index=False)
    cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train,y_train))
    for k, (tr,va) in enumerate(cv):
        assert set(tr).isdisjoint(va)
    missing, outliers = eda(raw, X_train, y_train)
    manifest = dict(dataset='Titanic (seaborn mirror)', dataset_url=URL, source_commit=COMMIT,
        sha256=hashlib.sha256(raw_bytes).hexdigest(), raw_shape=list(raw.shape),
        modeling_shape=[len(X),len(RAW_FEATURES)+1], target='survived',
        target_counts={str(k):int(v) for k,v in y.value_counts().sort_index().items()},
        raw_features=RAW_FEATURES, train_rows=len(X_train), test_rows=len(X_test),
        train_target={str(k):int(v) for k,v in y_train.value_counts().sort_index().items()},
        test_target={str(k):int(v) for k,v in y_test.value_counts().sort_index().items()},
        seed=SEED, cv_folds=5, generated_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), packages={m.__name__:m.__version__ for m in [np,pd,sklearn,sns,matplotlib]},
        raw_missing={k:int(v) for k,v in raw.isna().sum().items()})
    dump('manifest.json',manifest)
    pd.DataFrame(CONFIGS).to_csv(OUT/'experiment_config.csv',index=False)
    logging.info('DATA raw=%s train=%s test=%s',raw.shape,len(X_train),len(X_test))
    cv_rows, fold_rows, model_specs, fitted = [], [], {}, {}
    model_names=['LogisticRegression','RandomForest']
    for cfg in CONFIGS:
        for model_name in model_names:
            key=cfg['experiment']+'|'+model_name
            estimator=build_pipeline(cfg, model_name)
            scores=cross_validate(estimator,X_train,y_train,cv=cv,scoring=SCORING,
                return_train_score=True, n_jobs=1, error_score='raise')
            row={**cfg,'model':model_name}
            for m in SCORING:
                row['cv_'+m]=float(np.mean(scores['test_'+m]))
                row['sd_'+m]=float(np.std(scores['test_'+m],ddof=1))
                row['train_'+m]=float(np.mean(scores['train_'+m]))
            cv_rows.append(row)
            for fold in range(5):
                fold_rows.append(dict(experiment=cfg['experiment'],model=model_name,fold=fold+1,
                    **{m:float(scores['test_'+m][fold]) for m in SCORING}))
            model_specs[key]=(cfg,model_name)
            logging.info('CV %-11s %-18s AUC %.4f +/- %.4f',cfg['experiment'],
                         model_name,row['cv_roc_auc'],row['sd_roc_auc'])
    cvs=pd.DataFrame(cv_rows)
    cvs.to_csv(OUT/'cv_results.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(OUT/'cv_fold_results.csv',index=False)

    # Tune the best preprocessing for each model, using training folds only.
    tuned_rows=[]
    for model_name in model_names:
        best=cvs[cvs.model==model_name].sort_values('cv_roc_auc',ascending=False).iloc[0]
        cfg=next(c for c in CONFIGS if c['experiment']==best.experiment)
        grid=({'model__C':[0.1,1.0,10.0], 'model__class_weight':[None,'balanced']}
              if model_name=='LogisticRegression' else
              {'model__max_depth':[4,8,None], 'model__min_samples_leaf':[1,3],
               'model__max_features':['sqrt',0.8]})
        gs=GridSearchCV(build_pipeline(cfg,model_name),grid,cv=cv,scoring=SCORING,
            refit='roc_auc',return_train_score=True,n_jobs=1,error_score='raise')
        gs.fit(X_train,y_train)
        pd.DataFrame(gs.cv_results_).to_csv(OUT/('grid_'+model_name+'.csv'),index=False)
        key='Tuned|'+model_name
        fitted[key]=gs.best_estimator_
        model_specs[key]=(cfg,model_name)
        idx=gs.best_index_
        tuned_rows.append(dict(experiment='Tuned',source_experiment=cfg['experiment'],
            model=model_name,cv_roc_auc=float(gs.best_score_),
            sd_roc_auc=float(gs.cv_results_['std_test_roc_auc'][idx]),
            train_roc_auc=float(gs.cv_results_['mean_train_roc_auc'][idx]),
            params=gs.best_params_,candidates=len(gs.cv_results_['params'])))
        logging.info('GRID %s CV AUC %.4f %s',model_name,gs.best_score_,gs.best_params_)
    candidates=[dict(key=r['experiment']+'|'+r['model'],cv_roc_auc=r['cv_roc_auc']) for r in cv_rows]
    candidates += [dict(key='Tuned|'+r['model'],cv_roc_auc=r['cv_roc_auc']) for r in tuned_rows]
    winner=max(candidates,key=lambda r:r['cv_roc_auc'])
    # Persist the decision before evaluating X_test; no test-driven changes below.
    dump('selection_lock.json',dict(winner=winner,tuning=tuned_rows,
        locked_utc=datetime.now(timezone.utc).isoformat(),criterion='training 5-fold ROC-AUC only',
        note='CV is used for selection, not an unbiased estimate after searching. Test remains held out.'))
    test_rows=[]
    predictions={}
    for key,(cfg,model_name) in model_specs.items():
        estimator=fitted.get(key)
        if estimator is None:
            estimator=build_pipeline(cfg,model_name).fit(X_train,y_train)
            fitted[key]=estimator
        prob=estimator.predict_proba(X_test)[:,1]
        predictions[key]=prob
        transformed=estimator.named_steps['preprocess'].get_feature_names_out()
        selection=estimator.named_steps['select']
        n_features=len(transformed) if isinstance(selection,str) else int(selection.get_support().sum())
        test_rows.append(dict(key=key,experiment=key.split('|')[0],model=model_name,
            features=n_features,**metrics(y_test,prob)))
    tests=pd.DataFrame(test_rows)
    tests.to_csv(OUT/'test_results.csv',index=False)
    pred=pd.DataFrame({'row_id':X_test.index,'target':y_test.to_numpy(),**predictions})
    pred.to_csv(OUT/'test_predictions.csv',index=False)
    best_model=fitted[winner['key']]
    joblib.dump(best_model,OUT/'final_pipeline.joblib')

    # Show exactly which top 8 transformed features were retained.
    selector_pipe=fitted['A-Select8|LogisticRegression']
    names=selector_pipe.named_steps['preprocess'].get_feature_names_out()
    selector=selector_pipe.named_steps['select']
    selection_df=pd.DataFrame({'feature':names,'f_score':selector.scores_,
                              'selected':selector.get_support()}).sort_values('f_score',ascending=False)
    selection_df.to_csv(OUT/'selected_features.csv',index=False)
    fig,ax=plt.subplots(figsize=(9.8,3.6))
    top=selection_df.head(12).iloc[::-1]
    ax.barh(top.feature,top.f_score,color=np.where(top.selected,'#15978f','#bac4d0'))
    ax.set(title='SelectKBest: training F-scores (top 8 retained)',xlabel='ANOVA F-score')
    fig.tight_layout(); savefig(fig,'selection.png')

    # Held-out permutation importance is post-hoc explanation, not feature selection.
    perm=permutation_importance(best_model,X_test,y_test,n_repeats=20,
                               scoring='roc_auc',random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'feature':RAW_FEATURES,'auc_drop':perm.importances_mean,
                             'sd':perm.importances_std}).sort_values('auc_drop',ascending=False)
    importance.to_csv(OUT/'permutation_importance.csv',index=False)
    fig,ax=plt.subplots(figsize=(9.8,3.6))
    p=importance.iloc[::-1]
    ax.barh(p.feature,p.auc_drop,xerr=p.sd,color='#15978f',capsize=3)
    ax.axvline(0,color='#607080',lw=1)
    ax.set(title='Final pipeline: held-out permutation importance',xlabel='ROC-AUC decrease (mean +/- SD, 20 shuffles)')
    fig.tight_layout();savefig(fig,'importance.png')

    # Paired before/after differences on exactly the same folds.
    folds=pd.DataFrame(fold_rows)
    comparisons=[]
    for label, left,right in [('Imputation median','Exp-1','A-Median'),
            ('Imputation mode','Exp-1','A-Mode'),('Encoding ordinal','Exp-1','A-Ordinal'),
            ('Scaling none','Exp-1','A-NoScale'),('Scaling minmax','Exp-1','A-MinMax'),
            ('Scaling robust','Exp-1','A-Robust'),('Select top8','Exp-1','A-Select8'),
            ('Add derived','A-NoDerived','Exp-1')]:
        for model_name in model_names:
            l=folds[(folds.experiment==left)&(folds.model==model_name)].sort_values('fold')
            r=folds[(folds.experiment==right)&(folds.model==model_name)].sort_values('fold')
            diff=r.roc_auc.to_numpy()-l.roc_auc.to_numpy()
            comparisons.append(dict(comparison=label,before=left,after=right,model=model_name,
                mean_auc_change=float(diff.mean()),sd_fold_change=float(diff.std(ddof=1)),
                before_auc=float(l.roc_auc.mean()),after_auc=float(r.roc_auc.mean())))
    pd.DataFrame(comparisons).to_csv(OUT/'paired_comparisons.csv',index=False)

    fig,axes=plt.subplots(1,3,figsize=(11,3.4))
    for ax,labels,title in zip(axes,[['Exp-1','A-Median','A-Mode'],
            ['Exp-1','A-Ordinal'],['Exp-1','A-NoScale','A-MinMax','A-Robust']],
            ['Imputation','Encoding','Scaling']):
        x=np.arange(len(labels))
        for j,model_name in enumerate(model_names):
            part=cvs[cvs.model==model_name].set_index('experiment').loc[labels]
            ax.errorbar(x+(j-0.5)*0.08,part.cv_roc_auc,yerr=part.sd_roc_auc,
                        marker='o',capsize=3,label='LR' if j==0 else 'RF')
        ax.set(title=title,ylabel='Training CV ROC-AUC',xticks=x)
        ax.set_xticklabels([s.replace('A-','').replace('Exp-1','Mean/OHE/Std') for s in labels],
                           rotation=25,ha='right',fontsize=8)
        ax.legend(fontsize=8)
    fig.tight_layout();savefig(fig,'ablations.png')
    cm=plot_final_evaluation(y_test,predictions,winner['key'])
    final=tests[tests.key==winner['key']].iloc[0].to_dict()
    # Bootstrap uncertainty of the frozen final model; no refitting or reselection.
    rng=np.random.default_rng(SEED)
    ys=y_test.to_numpy(); ps=predictions[winner['key']]
    aucs=[]
    for _ in range(2000):
        idx=rng.integers(0,len(ys),len(ys))
        if np.unique(ys[idx]).size==2:
            aucs.append(roc_auc_score(ys[idx],ps[idx]))
    summary=dict(final=final,winner=winner,tuning=tuned_rows,
        auc_bootstrap_ci=[float(x) for x in np.quantile(aucs,[.025,.975])],
        confusion_matrix=cm.tolist(),selected_top8=selection_df[selection_df.selected].feature.tolist(),
        seconds=round(time.perf_counter()-start,2),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        note='Bootstrap CI conditions on the fitted model; it does not capture retraining uncertainty.')
    dump('summary.json',summary)
    logging.info('COMPLETE %s test AUC %.4f F1 %.4f elapsed %.1fs',
                 winner['key'],final['roc_auc'],final['f1'],summary['seconds'])
    print(json.dumps(summary,ensure_ascii=False,indent=2,default=str))
    return summary


if __name__=='__main__':
    main()
