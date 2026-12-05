"""Validate saved artifacts, metrics, split isolation, and an inference edge case."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from run_experiments import ROOT, OUT, RAW_FEATURES, EXPECTED_SHA256


def main():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    lock=json.loads((OUT/'selection_lock.json').read_text(encoding='utf-8'))
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    split=pd.read_csv(OUT/'split_manifest.csv')
    preds=pd.read_csv(OUT/'test_predictions.csv')
    tests=pd.read_csv(OUT/'test_results.csv')
    cv=pd.read_csv(OUT/'cv_results.csv')
    folds=pd.read_csv(OUT/'cv_fold_results.csv')
    assert hashlib.sha256((ROOT/'data/titanic.csv').read_bytes()).hexdigest()==EXPECTED_SHA256
    assert manifest['raw_shape']==[891,15]
    assert split.row_id.is_unique and len(split)==891
    assert split.split.value_counts().to_dict()=={'train':712,'test':179}
    assert set(preds.row_id)==set(split.loc[split.split=='test','row_id'])
    assert len(preds)==179 and preds.row_id.is_unique
    assert len(cv)==24 and len(tests)==26 and len(folds)==120
    assert tests.key.is_unique and not tests.isna().any().any()
    assert lock['locked_utc'] < summary['completed_utc']
    for _,r in tests.iterrows():
        p=preds[r['key']].to_numpy(); y=preds.target.to_numpy(); labels=(p>=0.5).astype(int)
        expected=[accuracy_score(y,labels), precision_score(y,labels,zero_division=0),
                  recall_score(y,labels,zero_division=0),f1_score(y,labels,zero_division=0),roc_auc_score(y,p)]
        np.testing.assert_allclose(r[['accuracy','precision','recall','f1','roc_auc']].to_numpy(dtype=float),
                                   expected,atol=1e-12)
    pipeline=joblib.load(OUT/'final_pipeline.joblib')
    raw=pd.read_csv(ROOT/'data/titanic.csv')[RAW_FEATURES]
    ordered=raw.loc[preds.row_id].copy()
    np.testing.assert_allclose(pipeline.predict_proba(ordered)[:,1],preds[summary['winner']['key']],atol=1e-12)
    probe=ordered.iloc[:3].copy()
    probe.loc[probe.index[0],'age']=np.nan
    probe.loc[probe.index[1],'embarked']='UNSEEN'
    assert np.isfinite(pipeline.predict_proba(probe)).all()
    selected=pd.read_csv(OUT/'selected_features.csv')
    assert selected.selected.sum()==8
    expected_figures=['eda_missing_age.png','eda_box_corr_target.png','selection.png',
                      'importance.png','ablations.png','final_roc_cm.png']
    assert all((OUT/'figures'/f).stat().st_size>1000 for f in expected_figures)
    result=dict(status='PASS',raw_rows=891,train_rows=712,test_rows=179,
                base_experiment_model_pairs=24,cv_fold_evaluations=120,
                test_model_pairs=26,metrics_recomputed=True,model_reload=True,
                missing_and_unseen_category_probe=True,selected_features=8,
                figures=len(expected_figures))
    (OUT/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    main()
