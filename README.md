# Titanic 특성 공학 파이프라인

실제 Titanic 승객 891명의 생존 여부를 예측하며, 결측치 처리·인코딩·스케일링·파생 변수·변수 선택을 비교합니다.

## 실행

검증 환경은 Python 3.13.9, scikit-learn 1.7.2입니다. Python 3.11~3.13 환경에서 별도 가상환경을 권장합니다.

```bash
python -m pip install -r requirements.txt
python run_experiments.py
python validate_results.py
```

Jupyter가 설치된 환경에서는 `Titanic_Feature_Engineering.ipynb`를 열어 전체 셀을 실행해도 같은 실험을 재현합니다.
노트북은 저장소 폴더에서 실행합니다. 첫 실행에 인터넷이 필요하며 이후에는 해시로 확인한 로컬 CSV를 사용합니다.
원천 데이터와 가상환경은 저장소에 포함하지 않습니다.

## 데이터 및 분할

- [Titanic 데이터 소개](https://www.kaggle.com/competitions/titanic/data)
- 실제 내려받은 CSV: [seaborn-data 고정 커밋](https://github.com/mwaskom/seaborn-data/blob/a29a0141d20e156043ec257a64c8de3b3a03fd6e/titanic.csv)
- 원본 shape `(891, 15)`, 모델 입력 7열, 타겟 `survived`.
- 학습 712행 / 평가 179행, 층화 분할, seed 42. 학습 내 고정 5겹 층화 교차검증.
- 타겟과 같은 `alive`를 제외하고, 중복 설명 열과 결측이 많은 `deck`은 사전에 정한 입력 목록에서 제외합니다.
- 모든 대체·인코딩·스케일링·변수 선택은 Pipeline 내부에서 학습 폴드에만 적합합니다.

## 비교 설계

| 실험 | 수치형 결측 | 인코딩 | 스케일링 | 변수 선택 | 파생 변수 |
|---|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | Mean | One-Hot | Standard | 없음 | 4개 |
| Exp-2 | Median | Ordinal / Label 방식 | MinMax | 상위 8개 | 4개 |
| Exp-3 | Most Frequent | One-Hot | Robust | 상위 8개 | 4개 |

Base는 결측도 범주형 인코딩도 처리하지 않고 두 모델에 넣을 수 있는 `pclass,sibsp,parch,fare` 네 숫자 열만 사용합니다.
Base 대비 성능 변화에는 입력 정보량 차이도 포함됩니다. 개별 전략의 효과는 Exp-1을 기준으로 한 조건만 바꾼 통제 실험에서 확인합니다.
범주형 결측은 모든 처리 실험에서 학습 폴드의 최빈값으로 채웁니다. OrdinalEncoder는 설명 변수의 범주를 정수로 매핑하며,
타겟 전용 LabelEncoder를 설명 변수에 잘못 적용하지 않습니다.

12개 전처리 설정 × 2개 모델 × 5개 폴드 = 120회 기본 검증을 수행합니다.
GridSearchCV는 Logistic Regression 6개, Random Forest 12개 파라미터 조합을 학습 데이터에서 탐색합니다.
최종 선택은 `results/selection_lock.json`에 기록한 후에만 평가 세트의 예측을 생성합니다.
탐색 후 CV 점수는 선택 편향이 있을 수 있으므로 독립 평가 세트 점수를 함께 제시합니다.

## 주요 결과

학습 CV로 선택한 최종 모델은 `A-Ordinal | RandomForest`입니다.
평가 결과는 정확도 0.8156, Precision 0.8214, Recall 0.6667, F1 0.7360, ROC-AUC 0.8445입니다.
평가 세트에서는 Exp-1 Logistic Regression의 AUC가 0.8572로 더 높지만, 그 결과를 이용해 최종 선택을 바꾸지 않았습니다.

파생 변수 추가에 따른 같은 폴드 CV AUC 변화는 LR +0.0001, RF +0.0086입니다.
상위 8개 선택은 LR -0.0067, RF -0.0109로 성능 향상을 보이지 않았습니다.
작은 표본에서 관찰된 수치이며 일반적인 우열이나 인과 효과를 의미하지 않습니다.

## 파일

- `components.py`: 행 단위 파생 변수 생성기
- `run_experiments.py`: 데이터 다운로드, EDA, Pipeline, 통제 실험, 튜닝, 평가
- `Titanic_Feature_Engineering.ipynb`: 실제 출력과 그래프가 포함된 실행 노트북
- `validate_results.py`: 평가 지표 재계산, 분할·모델 재로딩·결측/미관측 범주 확인
- `results/`: 실험 설정·CV·평가 지표·중요도·그림·실행 환경·분할 목록
- `make_report.py`: 저장된 실제 결과로 PDF 보고서 생성

PDF를 다시 만들려면 `python -m pip install -r report_requirements.txt` 후 `python make_report.py`를 실행합니다.

## 해석 범위

EDA의 이상치는 실제 고운임·동반 가족일 수 있어 IQR만으로 제거하지 않습니다.
순열 중요도는 고정된 모델의 사후 설명에만 사용합니다.
승객 단위 무작위 분할은 가족·동행 승객 관계를 완전히 분리하지 못하며, 새로운 가족에 대한 일반화 성능과 같다고 볼 수 없습니다.
평가 데이터 179행에 따른 불확실성도 보고서에 제시합니다.
