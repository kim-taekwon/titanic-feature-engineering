"""Build the teaching notebook; execute it to regenerate every experiment."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parent
cells=[]
def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

md('''# 특성 공학 파이프라인 구현 및 성능 비교

2243207 김태권 | Titanic 생존 여부 예측

실제 공개 승객 데이터 891행으로 결측치 처리, 범주형 인코딩, 스케일링,
파생 변수, 변수 선택과 두 분류 모델의 성능을 비교합니다.

소스코드: https://github.com/kim-taekwon/titanic-feature-engineering

`requirements.txt`를 설치한 뒤 저장소 폴더에서 이 노트북을 위에서 아래로 실행합니다.
첫 실행은 공개 CSV를 내려받습니다. 이후에는 해시를 검증한 로컬 파일을 사용합니다.
모든 숫자와 그림은 `results/`의 실행 결과에서 불러옵니다.''')
md('''## 전체 파이프라인 실행

원천 데이터 다운로드 → 학습/평가 분리 → 학습 데이터 EDA → 12개 설정 × 두 모델의
5겹 교차검증 → GridSearchCV → 교차검증으로 최종 모델 고정 → 평가 세트 성능 산출.

평가 데이터는 전처리 학습, 변수 선택, 튜닝 또는 최종 모델 선택에 사용하지 않습니다.''')
code('''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
import run_experiments as exp

summary = exp.main()
ROOT, OUT = exp.ROOT, exp.OUT''')
md('''## STEP 01. 데이터 준비

공개 데이터: seaborn-data의 Titanic CSV(고정 커밋). 예측 대상은 `survived`(0=사망, 1=생존)입니다.
원본은 891행 × 15열, 모델에는 원천 설명 변수 7개와 타겟 1개를 사용합니다.
`alive`는 타겟과 같으므로 제외하고, `class`, `embark_town`, `who`, `adult_male`, `alone`은
중복 설명을 줄이기 위해 제외합니다. `deck`은 결측이 많아 사전에 제외한 입력 목록에 포함하지 않습니다.
층화 분할로 학습 712행과 평가 179행을 고정합니다.''')
code('''raw = pd.read_csv(ROOT / "data/titanic.csv")
manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
print("원본 shape:", raw.shape)
print("모델링 shape:", raw[exp.RAW_FEATURES + ["survived"]].shape)
print("학습 / 평가:", manifest["train_rows"], "/", manifest["test_rows"])
display(raw[exp.RAW_FEATURES + ["survived"]].head())
display(raw.survived.value_counts().rename_axis("survived").to_frame("count"))''')
md('''## STEP 02. 탐색적 데이터 분석

전처리 결정에 평가 데이터가 영향을 주지 않도록 EDA 그림과 이상치 기준은 학습 데이터에서 계산합니다.
전체 타겟 분포는 사망 549명, 생존 342명으로 생존율 38.38%입니다.
나이 결측, 운임의 오른쪽 꼬리, 성별·객실 등급과 생존의 관계를 확인합니다.
IQR로 잡힌 고운임·동반 가족을 오류라고 단정하지 않고 유지합니다.''')
code('''display(pd.read_csv(OUT / "missing_train.csv", index_col=0))
display(pd.read_csv(OUT / "outliers_train.csv"))
display(Image(filename=str(OUT / "figures/eda_missing_age.png")))
display(Image(filename=str(OUT / "figures/eda_box_corr_target.png")))''')
md('''## STEP 03. 특성 공학 비교

수치형 결측: Mean / Median / Most Frequent.
범주형 결측은 모든 실험에서 학습 폴드 최빈값으로 대체합니다.
범주형 인코딩: One-Hot / Ordinal(각 범주를 정수로 매핑하는 Label 방식).
스케일링: 없음 / Standard / MinMax / Robust.

파생 변수: `family_size=sibsp+parch+1`, `fare_per_person=fare/family_size`,
`is_alone=(family_size==1)`, `age_group`(0~12, 13~17, 18~59, 60세 이상).
나이 결측은 그룹을 계산해도 결측으로 유지하고 학습 폴드의 결측 처리에 맡깁니다.

Base는 전처리 없이 두 모델에 넣을 수 있는 완전관측 숫자 변수 4개만 사용합니다.
따라서 Base 대비 차이에는 입력 정보량의 차이도 포함됩니다. 단일 효과는 `A-` 통제 실험으로 판단합니다.''')
code('''display(pd.read_csv(OUT / "experiment_config.csv"))
from components import FeatureBuilder
display(FeatureBuilder().fit_transform(raw[exp.RAW_FEATURES]).head())
display(Image(filename=str(OUT / "figures/ablations.png")))''')
md('''## STEP 04. 변수 선택

Pipeline 내부의 `SelectKBest(f_classif, k=8)`로 상위 8개 변환 특성을 선택합니다.
중요도는 각 교차검증 학습 폴드에서만 계산합니다. 아래 표는 전체 학습 712행으로 다시 적합한
선택 결과입니다. Exp-1과 A-Select8은 변수 선택 여부만 다릅니다.''')
code('''display(pd.read_csv(OUT / "selected_features.csv"))
paired = pd.read_csv(OUT / "paired_comparisons.csv")
display(paired[paired.comparison == "Select top8"])
display(Image(filename=str(OUT / "figures/selection.png")))''')
md('''## STEP 05. 모델 학습 및 평가

Logistic Regression과 Random Forest를 같은 5개 층화 폴드에서 비교합니다.
Accuracy, Precision, Recall, F1-score, ROC-AUC를 계산하고, 모델 선택 기준은 학습 CV ROC-AUC입니다.
두 모델의 GridSearchCV도 학습 데이터 안에서만 실행합니다.

선택 후 평가 세트의 모든 고정 실험을 보고하되 평가 결과를 보고 최종 모델을 바꾸지 않습니다.
교차검증 점수와 독립 평가 점수의 차이는 작은 표본의 불확실성을 포함합니다.''')
code('''cv = pd.read_csv(OUT / "cv_results.csv")
test = pd.read_csv(OUT / "test_results.csv")
display(cv[["experiment", "model", "cv_roc_auc", "sd_roc_auc", "train_roc_auc"]])
display(test[test.experiment.isin(["Base", "Exp-1", "Exp-2", "Exp-3", "Tuned"])])
display(Image(filename=str(OUT / "figures/final_roc_cm.png")))
print("학습 CV로 고정한 최종 모델:", summary["winner"])
print("최종 평가 성능:", summary["final"])
print("AUC 부트스트랩 95% 구간:", summary["auc_bootstrap_ci"])''')
md('''## 결과 해석

전처리의 단일 효과는 `paired_comparisons.csv`의 같은 폴드 비교로 확인합니다.
One-Hot이 항상 우수하지 않았으며, 이 실험에서는 Ordinal Random Forest의 학습 CV가 가장 높았습니다.
상위 8개 변수 선택은 두 모델의 CV 성능을 낮췄습니다. 파생 변수는 Random Forest에 더 유리했습니다.
평가 AUC가 더 높은 다른 모델이 관찰되어도 평가 데이터로 재선택하지 않습니다.

순열 중요도는 최종 모델을 고정한 뒤의 설명 용도로만 사용합니다. 오차 막대는 20회 순열의 표준편차이며,
인과 효과 또는 표본 불확실성의 신뢰구간이 아닙니다.''')
code('''display(pd.read_csv(OUT / "paired_comparisons.csv"))
display(Image(filename=str(OUT / "figures/importance.png")))
from validate_results import main as validate
validation = validate()''')
nb=nbf.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'}})
nbf.write(nb,ROOT/'Titanic_Feature_Engineering.ipynb')
print(ROOT/'Titanic_Feature_Engineering.ipynb')
