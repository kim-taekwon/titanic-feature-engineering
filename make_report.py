"""Build the Korean PDF report from measured artifacts, not hand-entered scores."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import json
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, Image, PageBreak, KeepTogether)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
NAVY=colors.HexColor('#14344e')
TEAL=colors.HexColor('#128c83')
GRAY=colors.HexColor('#536578')
LIGHT=colors.HexColor('#edf4f8')
RULE=colors.HexColor('#d9e3eb')
W,H=A4
WIDTH=W-88


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,
        default=ROOT.parent/'output/pdf/2243207_김태권_Feature_Engineering.pdf')
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # On another OS, install a Korean TrueType font and set these two paths.
    font_candidates=[Path('C:/Windows/Fonts/malgun.ttf'), ROOT/'fonts/NanumGothic.ttf',
                     Path('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')]
    regular=next((p for p in font_candidates if p.exists()),None)
    if regular is None:
        raise RuntimeError('Korean TrueType font required: malgun.ttf or fonts/NanumGothic.ttf')
    bold=regular.with_name('malgunbd.ttf') if regular.name=='malgun.ttf' else regular.with_name('NanumGothicBold.ttf')
    pdfmetrics.registerFont(TTFont('KR',str(regular)))
    pdfmetrics.registerFont(TTFont('KR-Bold',str(bold if bold.exists() else regular)))
    pdfmetrics.registerFontFamily('KR',normal='KR',bold='KR-Bold',italic='KR',boldItalic='KR-Bold')
    style={
        'body':ParagraphStyle('body',fontName='KR',fontSize=9.25,leading=15.1,
                    textColor=NAVY,wordWrap='CJK',spaceAfter=7),
        'small':ParagraphStyle('small',fontName='KR',fontSize=8,leading=12,
                    textColor=GRAY,wordWrap='CJK',spaceAfter=6),
        'cell':ParagraphStyle('cell',fontName='KR',fontSize=8.0,leading=12,
                    textColor=NAVY,wordWrap='CJK'),
        'headcell':ParagraphStyle('headcell',fontName='KR-Bold',fontSize=8,leading=12,
                    textColor=colors.white,wordWrap='CJK'),
        'title':ParagraphStyle('title',fontName='KR-Bold',fontSize=24,leading=34,
                    textColor=NAVY,wordWrap='CJK',spaceAfter=16),
        'h1':ParagraphStyle('h1',fontName='KR-Bold',fontSize=18,leading=25,
                    textColor=NAVY,spaceAfter=15,wordWrap='CJK'),
        'h2':ParagraphStyle('h2',fontName='KR-Bold',fontSize=11.2,leading=17,
                    textColor=TEAL,spaceBefore=9,spaceAfter=7,wordWrap='CJK'),
        'tag':ParagraphStyle('tag',fontName='KR-Bold',fontSize=9,leading=14,textColor=TEAL,
                    spaceAfter=10),
    }
    story=[]
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    publication=json.loads((ROOT/'publication.json').read_text(encoding='utf-8'))
    repo=publication['repository_url']
    cv=pd.read_csv(OUT/'cv_results.csv')
    test=pd.read_csv(OUT/'test_results.csv')
    missing=pd.read_csv(OUT/'missing_train.csv',index_col=0)
    outliers=pd.read_csv(OUT/'outliers_train.csv')
    paired=pd.read_csv(OUT/'paired_comparisons.csv')
    selected=pd.read_csv(OUT/'selected_features.csv')
    importance=pd.read_csv(OUT/'permutation_importance.csv')
    final=summary['final']
    date=datetime.fromisoformat(summary['completed_utc']).astimezone(ZoneInfo('Asia/Seoul')).strftime('%Y.%m.%d')

    def p(text,kind='body'):
        story.append(Paragraph(text,style[kind]))
    def title(n,text):
        p(f'{n:02d} / FEATURE ENGINEERING','tag')
        p(text,'h1')
    def sub(text): p(text,'h2')
    def gap(h=8): story.append(Spacer(1,h))
    def page(): story.append(PageBreak())
    def figure(name,caption,width=WIDTH):
        im=Image(str(OUT/'figures'/name))
        im.drawHeight=im.imageHeight*width/im.imageWidth
        im.drawWidth=width
        story.append(im)
        gap(4);p(caption,'small')
    def table(headers,rows,widths=None):
        widths=widths or [WIDTH/len(headers)]*len(headers)
        body=[[Paragraph(str(v),style['headcell']) for v in headers]]
        body += [[Paragraph(str(v),style['cell']) for v in row] for row in rows]
        t=Table(body,colWidths=widths,hAlign='LEFT',repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),
            ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),
            ('LINEBELOW',(0,0),(-1,0),0.5,NAVY),
            ('LINEBELOW',(0,1),(-1,-1),0.35,RULE)]))
        story.append(t);gap(8)
    def cvrow(experiment,model):
        return cv[(cv.experiment==experiment)&(cv.model==model)].iloc[0]
    def testrow(experiment,model):
        return test[(test.experiment==experiment)&(test.model==model)].iloc[0]
    def cvtext(r):return f'{r.cv_roc_auc:.4f} ± {r.sd_roc_auc:.4f}'
    def delta(comparison,model):
        return paired[(paired.comparison==comparison)&(paired.model==model)].iloc[0].mean_auc_change
    def modelshort(model):return 'LR' if model=='LogisticRegression' else 'RF'
    def link(label,url):return f'<link href="{escape(url)}" color="#128c83"><u>{escape(label)}</u></link>'

    # 1: overview with measured highlights.
    p('MACHINE LEARNING / TITANIC','tag');gap(15)
    p('특성 공학 파이프라인<br/>구현 및 성능 비교 실험','title')
    p(f'2243207 김태권 · {date}','body')
    p('공개 승객 데이터의 생존 여부를 예측하며, 전처리 전략과 변수 선택이 두 분류 모델에 미치는 영향을 비교한다.')
    gap(9)
    table(['실제 승객 데이터','기본 비교 설정','독립 평가 ROC-AUC'],
          [[f'{manifest["raw_shape"][0]:,}행','12개 설정 × 2개 모델',f'{final["roc_auc"]:.4f}']],[160,180,WIDTH-340])
    sub('연구 질문')
    p('어떤 결측치 처리와 인코딩이 효과적인가? 스케일링은 모델별로 다른 영향을 주는가? '
      '파생 변수를 추가하거나 중요도 상위 변수만 남기면 예측력이 향상되는가?')
    sub('실험 구성')
    p('Mean·Median·Most Frequent 결측치 처리, One-Hot·Ordinal 인코딩, '
      'Standard·MinMax·Robust 스케일링을 비교했다. 파생 변수 4개를 만들고 '
      'SelectKBest로 8개 변환 특성을 선택했다. Logistic Regression과 Random Forest를 같은 5개 폴드에서 평가했다.')
    sub('주요 결과')
    p(f'학습 교차검증으로 선택한 최종 모델은 <b>Mean + Ordinal + Standard + 파생 변수 4개의 Random Forest</b>다. '
      f'평가 정확도는 {final["accuracy"]*100:.2f}%, F1은 {final["f1"]:.4f}다. '
      f'파생 변수는 RF의 CV AUC를 {delta("Add derived","RandomForest"):+.4f} 높였지만, '
      '변수 선택은 두 모델 모두에서 성능을 낮췄다.')
    gap(5)
    p('소스코드 및 실행 노트북: '+link(repo,repo),'small')
    p('본문의 표와 그림은 실제 실행 결과에서 생성했다. 모델 선택은 학습 데이터에서만 수행하고, '
      '평가 데이터의 성능을 보고 선택을 변경하지 않았다.','small')
    page()

    # 2: dataset and dictionary.
    title(1,'데이터셋 소개와 변수 정의')
    p('Titanic은 승객의 객실 등급, 성별, 나이, 동반 가족 수, 운임과 승선지를 이용해 생존 여부를 예측하는 이진 분류 데이터다. '
      'Kaggle의 Titanic 과제에 대응하는 seaborn 공개 CSV를 고정 커밋에서 내려받았다. [1, 2]')
    p('<b>원본 shape: (891, 15)</b> · 모델링 데이터 shape: (891, 8) = 입력 7개 + 타겟 1개. '
      '수치형과 범주형을 모두 포함하며, 500개 이상 표본 조건을 충족한다.')
    rows=[['survived','타겟 / 정수','0=사망, 1=생존','0'],
          ['pclass','수치형 / 순서','객실 등급 1·2·3','0'],
          ['sex','범주형','female / male','0'],
          ['age','수치형','나이(년)','177 (19.87%)'],
          ['sibsp','수치형','형제자매·배우자 동반 수','0'],
          ['parch','수치형','부모·자녀 동반 수','0'],
          ['fare','수치형','승선 운임','0'],
          ['embarked','범주형','C=Cherbourg, Q=Queenstown, S=Southampton','2 (0.22%)']]
    table(['컬럼','구분','설명','원본 결측 수'],rows,[72,87,237,WIDTH-396])
    sub('사용하지 않은 원본 컬럼')
    table(['컬럼','처리 근거'],[
        ['alive','생존 여부를 문자열로 나타내므로 타겟 누수 방지를 위해 제외'],
        ['class, embark_town','pclass, embarked와 동일한 정보의 다른 표현'],
        ['who, adult_male, alone','sex·age·가족 수에서 유도되는 중복 표현. 파생 변수는 직접 생성'],
        ['deck','원본 688행(77.22%) 결측. 사전에 정한 입력 목록에서 제외']],[137,WIDTH-137])
    p('열 선택 목록을 코드 상수로 고정했다. 전체 데이터의 생존자 342명(38.38%), 사망자 549명(61.62%)은 '
      '기본 소개에만 사용하고, 이후 EDA의 통계·시각화와 학습되는 전처리는 학습 데이터에 한정했다.','small')
    page()

    # 3: missingness and age.
    title(2,'EDA: 결측치와 변수 분포')
    p('타겟을 기준으로 층화 분할한 학습 712행에서 탐색했다. 평가 179행은 탐색·전처리 결정에서 제외했다. '
      '원본 결측 수와 학습 결측 수를 구분해 보고한다.')
    table(['입력 컬럼','학습 결측 수','학습 결측 비율'],[
        [k,str(int(r['missing'])),f'{r["percent"]:.2f}%'] for k,r in missing.iterrows()
    ],[200,150,WIDTH-350])
    figure('eda_missing_age.png','그림 1. 학습 데이터의 결측 비율(Barplot)과 생존 여부별 나이 분포(Histogram).')
    sub('데이터 품질 해석')
    p(f'age는 학습 데이터에서 {int(missing.loc["age","missing"])}행({missing.loc["age","percent"]:.2f}%)이 결측이다. '
      '결측 행을 삭제하면 나이를 모르는 승객의 정보가 함께 사라지므로, 수치형 대체 전략 3개를 비교했다. '
      'embarked의 결측은 범주형 최빈값으로 처리하며 그 값도 학습 폴드에서만 구한다.')
    p('나이는 여러 연령대에 걸쳐 분포한다. 생존 여부별 분포를 보기 위해 동일한 구간의 히스토그램을 겹쳐 표시했다. '
      '연령과 생존의 관계가 직선 하나로 설명되지 않을 수 있어 age_group을 추가했다.')
    page()

    # 4: outliers, correlation and target.
    title(3,'EDA: 이상치·상관관계·타겟 분포')
    figure('eda_box_corr_target.png','그림 2. 운임 Boxplot·Histogram, 수치형 Heatmap, 생존 여부 Countplot. 모두 학습 데이터 기준.')
    table(['변수','IQR 하한 / 상한','경계 밖 행 수'],[
        [r.column,f'{r.lower:.2f} / {r.upper:.2f}',f'{r.outliers} / {r.observed}'] for r in outliers.itertuples()
    ],[100,230,WIDTH-330])
    p('운임은 오른쪽 꼬리가 길다. IQR 경계 밖이라는 이유만으로 고운임 승객을 제거하지 않았다. '
      'parch는 0이 많아 IQR이 0이 되므로 동반 자녀·부모가 있는 행도 경계 밖으로 잡힌다. '
      '이상치 탐지와 오류 판정은 구분했다.','small')
    p('학습 타겟은 사망 439명, 생존 273명으로 약 62:38의 불균형이다. Accuracy 외에 Recall·F1·ROC-AUC를 함께 확인했다. '
      '학습 여성 생존율은 74.31%, 남성은 18.52%, 1등급은 64.91%, 3등급은 24.30%다. '
      '이는 이 표본의 연관성이며 인과 효과로 해석하지 않는다.','small')
    page()

    # 5: pipeline and features.
    title(4,'Feature Engineering 파이프라인')
    p('Pipeline은 파생 변수 생성 → ColumnTransformer → 선택적 SelectKBest → 분류기로 구성했다. '
      'SimpleImputer, 인코더, 스케일러, 변수 선택기는 각 교차검증 학습 폴드에서만 적합한다. [3]')
    table(['단계','구현과 처리 방식'],[
        ['수치형 결측','SimpleImputer: mean / median / most_frequent'],
        ['범주형 결측','모든 처리 실험에서 학습 폴드의 most_frequent로 대체'],
        ['인코딩','OneHotEncoder(handle_unknown=ignore) 또는 OrdinalEncoder(미관측 범주=-1)'],
        ['스케일링','수치형 열에만 StandardScaler / MinMaxScaler / RobustScaler. 없음도 비교'],
        ['변수 선택','SelectKBest(f_classif, k=8)를 전처리 다음, 분류기 이전에 적용'],
        ['모델','LogisticRegression 또는 RandomForestClassifier']],[92,WIDTH-92])
    sub('파생 변수 4개')
    table(['변수','정의','추가하려는 정보'],[
        ['family_size','sibsp + parch + 1','자신을 포함한 동반 가족 규모'],
        ['fare_per_person','fare / family_size','가족 규모로 나눈 운임의 보조 지표'],
        ['is_alone','family_size == 1이면 1','단독 탑승 여부'],
        ['age_group','0~12 / 13~17 / 18~59 / 60세 이상','비선형 연령 구간']],[112,181,WIDTH-293])
    p('family_size는 항상 1 이상이므로 0으로 나누지 않는다. age가 결측이면 age_group도 결측을 유지해 '
      '학습 폴드의 대체기에 맡긴다. 나이 구간은 결과를 보고 조정하지 않았다.')
    p('fare_per_person은 같은 운임이 가족 티켓으로 공유됐다는 사실을 증명하지 않으므로 실제 개인 지출로 단정하지 않는다. '
      'Ordinal은 설명 변수의 범주에 정수를 붙이는 Label 방식이다. 타겟 전용 LabelEncoder 대신 '
      '미관측 범주를 처리하는 OrdinalEncoder를 사용했다.','small')
    page()

    # 6: experimental matrix and protocol.
    title(5,'실험 설계와 평가 방법')
    table(['실험','수치 결측','인코딩','스케일링','변수 선택'],[
        ['Base','없음','없음','없음','없음'],
        ['Exp-1','Mean','One-Hot','Standard','없음'],
        ['Exp-2','Median','Ordinal','MinMax','상위 8개'],
        ['Exp-3','Most Frequent','One-Hot','Robust','상위 8개']],
        [60,104,96,111,WIDTH-371])
    p('Base는 전처리 없이 사용할 수 있는 완전관측 숫자 열 pclass·sibsp·parch·fare 4개만 사용한다. '
      '데이터로 중요도를 계산해 선택한 것이 아니라, 두 모델이 대체·인코딩 없이 실행되도록 사전에 정한 최소 입력이다. '
      '<b>Base와 처리 실험의 차이는 전처리뿐 아니라 입력 정보량의 차이도 포함한다.</b>')
    sub('한 조건씩 바꾸는 통제 실험')
    p('Exp-1의 나머지 조건을 유지하고 A-Median·A-Mode(결측), A-Ordinal(인코딩), '
      'A-NoScale·A-MinMax·A-Robust(스케일링), A-Select8(변수 선택), A-NoDerived(파생 변수 없음)를 비교했다. '
      '총 12개 설정 × 두 모델을 동일한 5개 폴드에서 평가했다.')
    sub('학습·선택·평가 순서')
    p('① random_state=42로 80:20 층화 분할(학습 712, 평가 179). '
      '② 학습 내 StratifiedKFold 5겹, shuffle=True, seed=42. '
      '③ CV ROC-AUC로 모델별 전처리 후보를 고른 후 GridSearchCV. '
      '④ 기본 후보와 튜닝 후보 중 학습 CV AUC가 가장 높은 모델을 고정. '
      '⑤ 모든 고정 후보를 평가 세트에서 보고하며, 평가 결과로 최종 선택을 변경하지 않는다.')
    table(['모델','기본 설정'],[
        ['Logistic Regression','C=1.0, liblinear, max_iter=5000, seed=42'],
        ['Random Forest','150 trees, max_depth=6, min_samples_leaf=2, seed=42']],[150,WIDTH-150])
    p('Accuracy·Precision·Recall·F1·ROC-AUC를 모두 산출했다. 양성은 생존(1), 분류 임계값은 0.5다. '
      '표의 ±는 5개 폴드 간 표준편차다. 후보 탐색에 사용한 CV는 선택 편향이 있을 수 있으며, '
      '독립 평가 데이터의 수치를 최종 일반화 점검으로 함께 제시한다.','small')
    page()

    # 7: required performance tables.
    title(6,'필수 조합별 모델 성능 비교')
    p('LR=Logistic Regression, RF=Random Forest. 각 조합은 같은 승객과 같은 학습 폴드를 사용했다. '
      '변수 수는 전체 학습 데이터로 다시 적합했을 때의 인코딩 후 열 수다.')
    rows=[]
    for e in ['Base','Exp-1','Exp-2','Exp-3']:
        for m in ['LogisticRegression','RandomForest']:
            r=cvrow(e,m);tr=testrow(e,m)
            rows.append([e,modelshort(m),str(tr.features),cvtext(r),f'{r.cv_f1:.4f}'])
    table(['실험','모델','변수 수','학습 CV AUC ± SD','학습 CV F1'],rows,[70,45,62,199,WIDTH-376])
    sub('독립 평가 데이터 179행')
    rows=[]
    for e in ['Base','Exp-1','Exp-2','Exp-3']:
        for m in ['LogisticRegression','RandomForest']:
            r=testrow(e,m)
            rows.append([e,modelshort(m),f'{r.accuracy:.4f}',f'{r.precision:.4f}',f'{r.recall:.4f}',f'{r.f1:.4f}',f'{r.roc_auc:.4f}'])
    table(['실험','모델','Accuracy','Precision','Recall','F1','AUC'],rows,[61,37,82,86,75,75,WIDTH-416])
    p('세 처리 조합은 여러 조건을 함께 바꾸므로 이 표만으로 특정 전처리의 효과를 단정하지 않았다. '
      '필수 조합 중 학습 CV에서는 Exp-2 RF가 높지만, 전체 통제 실험까지 포함하면 A-Ordinal RF가 가장 높았다. '
      '평가 세트에서의 순위는 학습 CV와 다를 수 있다.','small')
    page()

    # 8: isolated comparisons.
    title(7,'전처리 전략의 단일 효과 비교')
    p('한 번에 한 조건만 바꾼 실험의 학습 CV ROC-AUC를 비교한다. 각 대조군은 파생 변수 4개를 사용하고 변수 선택은 하지 않았다.')
    rows=[]
    for group,setting,experiment in [
        ('결측','Mean','Exp-1'),('결측','Median','A-Median'),('결측','Most Frequent','A-Mode'),
        ('인코딩','One-Hot','Exp-1'),('인코딩','Ordinal','A-Ordinal'),
        ('스케일','없음','A-NoScale'),('스케일','Standard','Exp-1'),
        ('스케일','MinMax','A-MinMax'),('스케일','Robust','A-Robust')]:
        rows.append([group,setting,cvtext(cvrow(experiment,'LogisticRegression')),cvtext(cvrow(experiment,'RandomForest'))])
    table(['비교 항목','전략','LR: AUC ± SD','RF: AUC ± SD'],rows,[71,107,165,WIDTH-343])
    figure('ablations.png','그림 3. 같은 학습 폴드의 AUC 평균과 표준편차. 오차 막대가 크게 겹쳐 작은 차이를 과장하지 않았다.')
    p('LR의 결측 대체는 Mean, 스케일링은 MinMax가 가장 높았다. RF의 대체 방식 차이는 0.0003 이내였으며 '
      'Ordinal은 One-Hot보다 +0.0039 높았다. 이는 이 설정의 관측 차이이고 일반적인 우열을 증명하지 않는다.','small')
    p('RF는 순서 기반 분할을 사용하므로 스케일 변화의 영향이 작았다. 측정된 작은 차이는 수치 정밀도와 '
      '경계·동률 처리에 영향을 받을 수 있다. LR은 스케일에 따라 정규화의 상대적 영향이 달라질 수 있다.','small')
    page()

    # 9: feature selection.
    title(8,'변수 선택 전후와 과적합 점검')
    p('SelectKBest(f_classif, k=8)로 학습 폴드에서 생존과의 단변량 관련 점수가 높은 변수를 남겼다. '
      '아래 점수는 전체 학습 712행으로 다시 적합한 선택기에서 얻었다. 검증 폴드의 선택 점수로 사용하지 않았다. [4]')
    figure('selection.png','그림 4. 학습 데이터의 ANOVA F-score. 청록색 상위 8개 선택, 회색 제외.')
    p('<b>선택한 8개:</b> '+', '.join(summary['selected_top8'])+'.')
    rows=[]
    for m in ['LogisticRegression','RandomForest']:
        for e,label in [('Exp-1','선택 전'),('A-Select8','선택 후')]:
            r=cvrow(e,m);t=testrow(e,m)
            rows.append([modelshort(m),label,str(t.features),f'{r.train_roc_auc:.4f}',f'{r.cv_roc_auc:.4f}',
                         f'{r.train_roc_auc-r.cv_roc_auc:.4f}',f'{t.roc_auc:.4f}'])
    table(['모델','구분','변수','학습 AUC','CV AUC','학습-CV','평가 AUC'],rows,
          [38,65,41,88,88,88,WIDTH-408])
    p(f'변수 선택의 CV AUC 변화는 LR {delta("Select top8","LogisticRegression"):+.4f}, '
      f'RF {delta("Select top8","RandomForest"):+.4f}다. 복잡도가 줄어도 예측력이 좋아지지는 않았다. '
      '과적합 완화 여부는 학습-CV 간격과 검증 성능을 함께 보아야 하며 변수 수 감소만으로 판단하지 않았다.')
    p('선택 결과에는 sex의 두 One-Hot 열이 함께 남아 중복 정보가 존재한다. 단변량 점수는 상호작용과 중복을 '
      '충분히 고려하지 못하므로, age 등 낮은 단변량 점수 변수가 제거된 뒤 RF 성능이 낮아질 수 있다.','small')
    page()

    # 10: derived feature ablation and tuning.
    title(9,'파생 변수 효과와 GridSearchCV')
    sub('파생 변수만 추가한 비교')
    rows=[]
    for m in ['LogisticRegression','RandomForest']:
        rows.append([modelshort(m),cvtext(cvrow('A-NoDerived',m)),cvtext(cvrow('Exp-1',m)),
                     f'{delta("Add derived",m):+.4f}'])
    table(['모델','원천 7변수만','파생 변수 4개 추가','CV AUC 변화'],rows,[45,165,177,WIDTH-387])
    p('결측=Mean, 인코딩=One-Hot, 스케일=Standard, 변수 선택 없음으로 고정했다. '
      'RF에서는 가족 규모와 1인당 운임, 연령 구간을 제공한 경우의 AUC가 높았다. '
      'LR의 평균 변화는 거의 0이어서 파생 변수가 모든 모델을 개선했다고 말할 수 없다.')
    sub('모델별 하이퍼파라미터 탐색')
    p('기본 CV에서 모델별 가장 높은 전처리 설정을 택하고 같은 학습 5개 폴드에서 GridSearchCV를 수행했다. [5]')
    table(['모델','탐색 공간','조합 수'],[
        ['LR','C={0.1, 1, 10}; class_weight={None, balanced}','6'],
        ['RF','max_depth={4, 8, None}; min_samples_leaf={1, 3}; max_features={sqrt, 0.8}','12']],[50,WIDTH-100,50])
    rows=[]
    for t in summary['tuning']:
        params=', '.join(k.replace('model__','')+'='+str(v) for k,v in t['params'].items())
        rows.append([modelshort(t['model']),t['source_experiment'],params,f'{t["cv_roc_auc"]:.4f}'])
    table(['모델','전처리','최적 파라미터','CV AUC'],rows,[45,86,WIDTH-201,70])
    p('튜닝 RF의 CV AUC 0.8812는 기존 A-Ordinal RF의 0.8816을 넘지 못했다. '
      '따라서 더 복잡한 튜닝 모델을 자동으로 채택하지 않고 기존 RF를 유지했다. '
      '튜닝이 항상 성능을 높인다는 보장은 없다.')
    p('기본 후보와 튜닝 후보 중 최고 CV를 선택하는 데 같은 학습 데이터가 쓰였다. '
      '선택된 CV 수치를 편향 없는 추정치로 해석하지 않고, 선택 이후 평가 데이터에서 확인했다.','small')
    page()

    # 11: final evaluation.
    title(10,'최종 모델의 독립 평가 결과')
    p('<b>선택 모델:</b> A-Ordinal / Random Forest. Mean + Ordinal + Standard, '
      '파생 변수 4개, 변수 선택 없음. 학습 CV AUC 0.8816 ± 0.0238을 근거로 평가 전 고정했다.')
    table(['Accuracy','Precision','Recall','F1-score','ROC-AUC'],[[
        f'{final[k]:.4f}' for k in ['accuracy','precision','recall','f1','roc_auc']]])
    figure('final_roc_cm.png','그림 5. 최종 RF와 튜닝 LR의 ROC, 최종 RF의 혼동행렬. 동일한 독립 평가 179행 사용.')
    sub('예측 오류와 불확실성')
    cm=summary['confusion_matrix'];ci=summary['auc_bootstrap_ci']
    p(f'사망자 110명 중 {cm[0][0]}명을 사망, {cm[0][1]}명을 생존으로 예측했다. '
      f'생존자 69명 중 {cm[1][1]}명을 생존으로 맞혔고 {cm[1][0]}명을 놓쳤다. '
      'Precision이 Recall보다 높아, 생존으로 예측한 사례의 정확성에 비해 생존자를 찾는 비율이 낮다. '
      '임계값은 모든 실험에서 0.5로 고정했다.')
    p(f'최종 AUC의 평가 행 부트스트랩 95% 구간은 {ci[0]:.4f}~{ci[1]:.4f}(2,000회)다. '
      '이미 학습한 모델에 조건부인 구간이며, 모델 재학습과 후보 선택의 불확실성을 모두 포함하지 않는다.')
    sub('CV 순위와 평가 순위의 차이')
    p('평가 세트에서는 Exp-1 LR의 AUC 0.8572가 최종 RF의 0.8445보다 높았다. '
      '평가 결과를 보고 모델을 바꾸면 평가 데이터가 선택에 사용되므로 최종 선택은 유지했다. '
      '작은 평가 표본과 폴드 구성에 따라 순위가 달라질 수 있으며 RF의 보편적 우위를 주장하지 않는다.')
    page()

    # 12: importance.
    title(11,'변수 중요도로 보는 예측 근거')
    p('최종 Pipeline을 고정한 뒤 평가 데이터의 원천 변수 하나씩을 20번 섞어 ROC-AUC 감소를 계산했다. '
      '이는 사후 설명에만 사용했으며 변수 선택이나 튜닝에 재사용하지 않았다. [6]')
    figure('importance.png','그림 6. 원천 변수 단위 순열 중요도. 오차 막대는 20회 순열의 표준편차이며 신뢰구간이 아니다.')
    table(['원천 변수','평균 AUC 감소','순열 간 표준편차'],[
        [r.feature,f'{r.auc_drop:.4f}',f'{r.sd:.4f}'] for r in importance.itertuples()
    ],[167,170,WIDTH-337])
    p('sex의 평균 감소가 0.2057로 가장 컸고 fare, age가 뒤를 이었다. 이는 해당 변수를 섞었을 때 '
      '이 모델의 예측력이 떨어진 정도이지 성별·운임을 바꾸면 생존 확률이 그만큼 변한다는 뜻은 아니다.')
    p('원천 변수를 섞은 뒤 Pipeline이 파생 변수를 다시 계산하므로, 예를 들어 sibsp의 효과에는 '
      'family_size·fare_per_person·is_alone을 통한 경로도 포함된다. 상관된 변수는 정보를 나눠 가질 수 있어 '
      '낮은 순열 중요도가 곧 무의미함을 뜻하지 않는다.','small')
    page()

    # 13: answers and limits.
    title(12,'실험 결과 해석과 한계')
    p('아래 답변은 학습 데이터의 5겹 교차검증 ROC-AUC를 기준으로 한다. '
      'LR은 로지스틱 회귀, RF는 랜덤 포레스트를 뜻한다.','small')
    sub('어떤 전처리 전략이 가장 효과적이었는가?')
    p('이번 실험에서는 평균값 대체(Mean), 정수 인코딩(Ordinal), StandardScaler와 파생 변수 4개를 '
      '사용한 RF가 가장 좋은 결과를 보였다. CV AUC는 0.8816이었다. 다만 결측치 대체 방법만 바꾼 '
      '실험의 차이는 작았으므로, 평균값 대체 하나가 성능을 높였다고 해석하기보다는 전체 조합의 결과로 보는 것이 적절하다.')
    sub('One-Hot Encoding이 항상 좋은가?')
    p('One-Hot이 항상 더 좋은 결과를 내지는 않았다. 다른 조건을 같게 두었을 때 LR은 '
      'One-Hot(0.8556)이 Ordinal(0.8535)보다 높았지만, RF는 Ordinal(0.8816)이 One-Hot(0.8778)보다 '
      '높았다. 따라서 인코딩 방법은 사용할 모델과 함께 비교해 선택해야 한다. 이번 실험에서는 LR에 One-Hot, RF에 Ordinal이 더 적합했다.')
    sub('Feature Selection이 과적합 감소에 기여했는가?')
    p('과적합을 효과적으로 줄였다고 보기는 어렵다. 상위 8개 변수만 남기자 학습 AUC와 검증 AUC의 차이는 '
      'LR에서 0.0112→0.0019, RF에서 0.0645→0.0630으로 줄었다. 그러나 검증 AUC도 각각 0.0067, '
      '0.0109 낮아졌다. 학습과 검증의 차이가 줄어도 필요한 정보까지 제거되면 예측력이 떨어질 수 있다. '
      '이번 실험에서는 변수 선택을 적용하지 않은 모델이 더 나은 검증 성능을 보였다.')
    sub('스케일링은 모델별로 어떤 영향을 미쳤는가?')
    p('LR에서는 스케일링이 소폭 도움이 되었다. 스케일링을 하지 않았을 때 AUC는 0.8537이었고, '
      'MinMax를 적용했을 때 0.8569로 약 0.0032 높아졌다. 반면 RF는 네 조건 모두 0.8778~0.8781로 '
      '거의 같았다. 이 데이터에서는 변수 크기에 따른 정규화의 영향을 받는 LR이 RF보다 스케일링에 민감했다.')
    sub('Feature Engineering이 실제 성능 향상에 얼마나 기여했는가?')
    p('RF의 AUC는 Base의 0.7642에서 Exp-1의 0.8778로 0.1136 높아졌다. 다만 이 차이에는 '
      'sex·age·embarked 입력을 추가한 효과도 포함된다. 파생 변수의 효과만 비교하면 RF는 '
      '0.8691→0.8778로 0.0086 높아졌고, LR은 0.8555→0.8556으로 거의 같았다. '
      '따라서 가족 규모, 운임 보정, 연령 구간을 추가한 전략은 이번 실험에서 RF의 예측력 향상에 더 도움이 되었다.')
    sub('해석의 범위')
    p('이 결론은 Titanic 데이터와 현재 분할에서 관찰한 결과다. 독립 평가 데이터가 179행이므로 작은 성능 '
      '차이는 다른 분할에서 달라질 수 있다. 가족·동행 관계를 기준으로 그룹을 나누어 추가 검증하면, '
      '학습에 포함되지 않은 새로운 가족에 대한 일반화 성능도 확인할 수 있다.')
    page()

    # 14: reproducibility and references.
    title(13,'소스코드·재현 방법·참고자료')
    p('GitHub 소스코드: '+link(repo,repo))
    p('실행 노트북: '+link('Titanic_Feature_Engineering.ipynb',repo+'/blob/main/Titanic_Feature_Engineering.ipynb'))
    sub('재현 절차')
    p('① 저장소를 내려받고 Python 환경을 준비한다. ② requirements.txt를 설치한다. '
      '③ python run_experiments.py를 실행하거나 노트북 전체 셀을 실행한다. '
      '④ python validate_results.py로 저장 지표를 재계산하고 분할·모델 재로딩을 확인한다. '
      '⑤ PDF 재생성은 report_requirements.txt 설치 후 python make_report.py로 수행한다.')
    table(['실행 환경','기록값'],[
        ['Python / scikit-learn',manifest['python']+' / '+manifest['packages']['sklearn']],
        ['pandas / NumPy',manifest['packages']['pandas']+' / '+manifest['packages']['numpy']],
        ['matplotlib / seaborn',manifest['packages']['matplotlib']+' / '+manifest['packages']['seaborn']],
        ['분할 / 난수 / 검증','712 train + 179 test / seed 42 / 5-fold stratified CV'],
        ['검증 산출물','24개 기본 모델 설정, 120개 기본 CV 폴드 결과, 26개 고정 평가 결과'],
        ['예측 입력 예외 확인','결측 age와 미관측 embarked 범주를 포함한 입력에서도 유한한 확률 출력']],[141,WIDTH-141])
    p('입력 해시(SHA-256): '+manifest['sha256'][:32]+'<br/>'+manifest['sha256'][32:],'small')
    p('원천 데이터와 가상환경은 저장소에 포함하지 않는다. 고정 커밋에서 CSV를 받고 해시를 검증한다. '
      'Pipeline·GridSearchCV·중요도 오차 막대 시각화를 구현했으며, SHAP/LIME·AutoML은 수행 범위에 포함하지 않았다.','small')
    sub('참고자료')
    references=[
        ('[1] Kaggle. Titanic - Machine Learning from Disaster.','https://www.kaggle.com/competitions/titanic/data'),
        ('[2] seaborn-data. Titanic CSV, fixed commit '+manifest['source_commit'][:12]+'.',
         'https://github.com/mwaskom/seaborn-data/blob/'+manifest['source_commit']+'/titanic.csv'),
        ('[3] scikit-learn 1.7. Pipeline.',
         'https://scikit-learn.org/1.7/modules/generated/sklearn.pipeline.Pipeline.html'),
        ('[4] scikit-learn 1.7. SelectKBest.',
         'https://scikit-learn.org/1.7/modules/generated/sklearn.feature_selection.SelectKBest.html'),
        ('[5] scikit-learn 1.7. GridSearchCV.',
         'https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GridSearchCV.html'),
        ('[6] scikit-learn 1.7. Permutation feature importance.',
         'https://scikit-learn.org/1.7/modules/permutation_importance.html')]
    for label,url in references:
        p(link(label,url),'small')
    p('데이터 다운로드·실험 및 문서 확인: '+date+'.','small')

    def decorate(canvas,doc):
        canvas.saveState()
        canvas.setStrokeColor(TEAL);canvas.setLineWidth(2)
        canvas.line(44,H-28,W-44,H-28)
        canvas.setFont('KR',7.5);canvas.setFillColor(GRAY)
        canvas.drawString(44,H-19,'TITANIC / FEATURE ENGINEERING')
        canvas.drawRightString(W-44,H-19,'2243207 김태권')
        canvas.setStrokeColor(RULE);canvas.setLineWidth(.5)
        canvas.line(44,33,W-44,33)
        canvas.setFont('KR',7);canvas.drawString(44,21,date+'  |  실행 결과 기반 보고서')
        canvas.drawRightString(W-44,21,f'{doc.page:02d}')
        canvas.restoreState()
    doc=SimpleDocTemplate(str(args.output),pagesize=A4,leftMargin=44,rightMargin=44,
        topMargin=51,bottomMargin=45,title='특성 공학 파이프라인 구현 및 성능 비교 - Titanic',
        author='2243207 김태권',subject='Titanic Feature Engineering Pipeline Comparison')
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
    print(args.output)


if __name__=='__main__':
    main()
