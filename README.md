# BAF 25-2 금융팀 — 고객특성과 거시경제 요인을 활용한 변액보험 해지위험 및 고객 가치 분석

> 비어플(BAF) 2025년 2학기 금융팀 프로젝트 레포지토리입니다.
>
> **팀원:** 16기 함주헌 · 17기 박기태 · 17기 전가희

---

## 📌 한 줄 요약

미국 자동차보험 고객 데이터에 **거시경제 변수**를 결합하고, **Cox 생존분석**으로 고객의 *이탈 위험*과 *예상 유지 기간*을 추정하여 향후 10년간의 **고객 생애가치(LTV)** 를 산출 · 세분화한 프로젝트입니다.
부가적으로 **XGBoost + SHAP** 로 단기 해지(0~2년)에 영향을 주는 핵심 변수를 선별했습니다.

---

## 🎯 분석 목표

1. **이탈(Churn) 요인 규명** — 어떤 고객·경제 환경이 보험 해지로 이어지는가?
2. **유지 기간 예측** — 생존분석(Cox PH)으로 고객별 잔존 위험(hazard)을 모델링.
3. **고객 생애가치(LTV) 산출 & 세분화** — 향후 10년 기대 가치를 기준으로 고객을 티어링하고, 상품/전략 유형별 가치를 비교.

---

## 📂 레포지토리 구조

```
BAF-25-2-finance/
├── data/                                # 원본 & 외부 데이터 (용량 문제로 일부 샘플만 업로드)
│   ├── customer.csv                     # 고객 기본정보 (보험료, 가입일, 나이 등)
│   ├── address.csv                      # 주소/지역 정보 (위경도, 도시, 주, 카운티)
│   ├── demographic                      # 인구통계 (소득, 자녀, 거주기간, 주택, 학력, 신용)
│   ├── termination.csv                  # 해지(계정 정지) 일자
│   ├── insurance_churn.csv              # 위 정보가 통합된 이탈 라벨 데이터
│   ├── GDP.csv / UNRATE.csv / CPIAUCSL.csv / DGS10.csv   # 거시경제 외부 데이터(FRED)
│   ├── final_data                       # 전처리·병합 완료된 최종 모델링 데이터 샘플
│   └── coxmodel_parameter_test.ipynb    # Cox 학습기간 시나리오 & 모델 비교 검정
│
├── EDA/                                 # 탐색적 분석 & 전처리 파이프라인
│   ├── 금융_전처리_기본EDA.ipynb           # ① 5개 테이블 병합 + 변수별 EDA
│   ├── 고객데이터_가입시기80세초과_제거.ipynb  # ② 비현실적 연령 필터링 (18~80세)
│   ├── 고객데이터_파생변수생성.ipynb         # ③ 상품/전략 유형 등 파생변수 생성
│   ├── 고객데이터기반_거시경제변수도입.ipynb   # ④ 거시경제 변수 시점 매핑 결합
│   └── data_최종_매핑.ipynb               # ⑤ 최종 데이터셋 통합
│
├── shap_analysis/
│   └── 변수선정_XGboost_SHAP.ipynb        # XGBoost + SHAP 변수 선정 / 누수 점검
│
└── modeling/
    ├── Cox_model_1108.ipynb             # Cox 비례위험모형 학습 & 평가
    └── LTV_고객세분화.ipynb               # LTV 산출 & 고객 세분화
```

> ⚠️ `data/` 의 CSV는 **용량 문제로 일부 행만** 업로드되어 있습니다 (각 파일 상단 주석 참고). 전체 재현에는 원본 데이터가 필요합니다.

---

## 🗃️ 데이터 설명

### 1) 고객 데이터 (보험 이탈 데이터셋)

5개 테이블을 `INDIVIDUAL_ID`(고객) / `ADDRESS_ID`(주소) 기준으로 병합합니다.

| 테이블 | 주요 컬럼 | 설명 |
|--------|-----------|------|
| `customer` | `CURR_ANN_AMT`, `DAYS_TENURE`, `CUST_ORIG_DATE`, `AGE_IN_YEARS` | 연간 보험료, 가입 유지일수, 가입일, 나이 |
| `address` | `LATITUDE`, `LONGITUDE`, `CITY`, `STATE`, `COUNTY` | 지역 정보 |
| `demographic` | `INCOME`, `HAS_CHILDREN`, `LENGTH_OF_RESIDENCE`, `MARITAL_STATUS`, `HOME_MARKET_VALUE`, `HOME_OWNER`, `COLLEGE_DEGREE`, `GOOD_CREDIT` | 소득·가구·주거·학력·신용 |
| `termination` | `ACCT_SUSPD_DATE` | 계정 정지(해지) 일자 |
| `churn` | `Churn` | **타깃** — 이탈 여부 (0=유지, 1=해지) |

### 2) 거시경제 외부 데이터 (FRED + Yahoo Finance)

고객이 처한 **경제 환경**이 해지에 미치는 영향을 보기 위해 도입했습니다.

| 변수 | 출처 | 주기 | 가설 (이탈 방향) |
|------|------|------|------|
| `GDP` | FRED | 분기 | — |
| `UNRATE` (실업률) | FRED | 월 | 상승 → 해지 ↑ |
| `CPIAUCSL` (소비자물가) | FRED | 월 | 상승 → 해지 ↑ |
| `DGS10` (10년물 시장금리) | FRED | 일 | 상승 → 해지 ↑ |
| `S&P500` | Yahoo Finance (`yfinance`) | 일 | 상승 → 해지 ↓ |

> 금리는 *실질금리* 대신 **시장금리(DGS10)** 를 채택했습니다. 시장금리가 물가를 반영하므로 물가지수와의 **다중공선성**을 줄이기 위함입니다.

---

## 🔧 분석 파이프라인

### ① 전처리 & 기본 EDA — `EDA/금융_전처리_기본EDA.ipynb`

- **테이블 병합**: customer ← demographic ← termination ← churn(inner) ← address.
- **중복 컬럼 제거**: 대문자/소문자로 중복된 컬럼 쌍을 비교 후 정리.
- **🚨 데이터 누수(leakage) 제거**: `acct_suspd_date`(해지일자)는 **타깃 churn과 동일한 정보**이므로 학습에서 제외.
- **변수별 EDA 인사이트 요약**:
  - `days_tenure`: 가입 초기(0~1년) 해지율이 높고 이후 안정화 → **구간화**(초단기/단기/중단기/중기/중장기/장기/관측종료).
  - 최댓값 `6291일`은 데이터 컷오프에 걸린 **관측 종료(censored)** 고객 → 별도 처리.
  - `income`: 나이와 거의 무상관. 단순 수치보다 **저/중/고/매우고소득 범주화** 시 설명력↑ (고소득일수록 해지율↓).
  - `home_market_value`: 결측(≈5.4%) 고객의 해지율이 더 높음 → 제거 대신 **'Unknown' 범주**로 보존.
  - `length_of_residence`: 거주기간이 길수록 해지율 하락(안정성).
  - 위경도는 `city`/`county`로 대체 가능 → 제외.

### ② 비현실적 연령 필터링 — `EDA/고객데이터_가입시기80세초과_제거.ipynb`

- 실제 보험사 가입 정책을 반영해 **가입 시 나이 18~80세** 범위만 유지 (100세 이상 가입 등 비현실 케이스 제거).

### ③ 파생변수 & 상품/전략 유형 부여 — `EDA/고객데이터_파생변수생성.ipynb`

- `premium_to_income`(보험료/소득 비율) 등 파생변수 생성.
- 가입 연도 분포 기반으로 **한국/시장 트렌드를 반영한 로직**으로 상품·고객 성향 유형 부여.
  - 2005년 = 초기 누적 데이터(보수적) / 2006–2010 연금 중심 / 2011–2015 종신 확대 / 2016–2022 유니버셜 급증.
- **보험상품 유형**: Variable Whole Life · Variable Annuity · Variable Universal Life.
- **투자 전략 유형**: 공격형 · 혼합형 · 안정형.

### ④ 거시경제 변수 시점 매핑 — `EDA/고객데이터기반_거시경제변수도입.ipynb`

- 각 고객의 **관측 종료 시점**(`end_date = cust_orig_date + days_tenure`)을 계산.
- `pd.merge_asof(direction='backward')` 로 그 시점 **직전**의 경제지표 값을 매핑.
  - GDP(분기) / 실업률·CPI(월) / 시장금리·S&P500(일) 주기에 맞춰 결합 → `*_at_orig` 변수 생성.
- 거시경제 변수의 **반응시간·지속시간**을 고려하여 시차를 반영.

### ⑤ 변수 선정 — `shap_analysis/변수선정_XGboost_SHAP.ipynb`

- **데이터 누수 점검**: 타깃 정의에 직·간접적으로 쓰인 컬럼(`days_tenure`, `acct_suspd_date`, 날짜류)과 미래 시점 고정값 패턴(`_2022_11` 등)을 정규식으로 탐지 → 제거.
- **단기 해지 모델(Phase 1)**: `churn_2yr = (days_tenure ≤ 730) & (churn==1)` 로 0~2년 초기 이탈 타깃 정의.
- **XGBoost** 학습(7:1.5:1.5 stratified split) 후 **SHAP** 으로 변수 기여도 해석 → Cox 모델에 투입할 핵심 변수 확정.

### ⑥ Cox 생존분석 모델 — `modeling/Cox_model_1108.ipynb`

- **생존분석 정의**: `duration_years = days_tenure / 365.25`, `event = churn`.
- **시점 기반 분할**: 학습 = 가입연도 2012–2016, 평가 = 2017–2018 (미래 cohort로 일반화 검증).
- **누수 방지 표준화**: `SimpleImputer(median)` + `StandardScaler` 를 **train에만 fit**, test는 transform만.
- **모델**: `lifelines.CoxPHFitter(penalizer=0.5, l1_ratio=0.0)` (Ridge 규제).
- **평가**: **Concordance Index (C-index)** — Train/Test 모두 산출하여 과적합 여부 확인 (학습 우위는 소폭, 과적합 아님).
- **학습기간 시나리오 비교** (`data/coxmodel_parameter_test.ipynb`): 3/5/7/9/11개년 학습 구간을 비교하고, 두 모델의 ΔC-index를 **Bootstrap 검정**으로 통계적으로 비교.

### ⑦ LTV 산출 & 고객 세분화 — `modeling/LTV_고객세분화.ipynb`

- 2017–2018년 가입 고객이 **향후 10년간 낼 것으로 기대되는 LTV** 를 Cox 생존확률 × 보험료로 산출.
- LTV 분포(로그스케일 포함)·**티어별 세분화**(상자그림/막대그림)로 고객 그룹화 및 검증.
- **상품/전략 유형별 LTV 비교**:
  - 📌 **상품 유형**(Whole Life / Annuity / Universal Life)에 따라 LTV 평균이 **통계적으로 유의하게 다름** — 납입기간·수익률·보장구조 차이 때문.
  - 📌 **투자 전략 유형**(공격/혼합/안정)은 LTV에 **큰 차이를 만들지 못함** — 포트폴리오 비중일 뿐, 보험료 규모·유지기간에는 영향이 작음.

---

## 🧪 핵심 모델링 변수

```python
selected_vars = [
    "tenure_years", "cpi_at_orig", "gdp_at_orig", "length_of_residence",
    "college_degree", "age_in_years", "has_children", "premium_to_income",
    "sp500_at_orig", "curr_ann_amt", "dgs10_at_orig", "age_at_orig",
    "home_owner", "unrate_at_orig", "good_credit",
]
```

---

## 🛠️ 사용 기술 스택

| 분류 | 도구 |
|------|------|
| 데이터 처리 | `pandas`, `numpy` |
| 시각화 | `matplotlib`, `seaborn` |
| 생존분석 | `lifelines` (CoxPHFitter, concordance_index) |
| 머신러닝 / 해석 | `scikit-learn`, `xgboost`, `shap` |
| 외부 데이터 | `yfinance` (S&P500), FRED CSV |

### 설치

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap lifelines yfinance scipy
```

---

## 🚀 실행 순서

전처리부터 모델링까지 아래 순서대로 노트북을 실행합니다.

```
EDA/금융_전처리_기본EDA.ipynb
  → EDA/고객데이터_가입시기80세초과_제거.ipynb
  → EDA/고객데이터_파생변수생성.ipynb
  → EDA/고객데이터기반_거시경제변수도입.ipynb
  → EDA/data_최종_매핑.ipynb          (최종 데이터셋: final_data)
  → shap_analysis/변수선정_XGboost_SHAP.ipynb
  → modeling/Cox_model_1108.ipynb
  → modeling/LTV_고객세분화.ipynb
```

> 각 노트북 상단의 `pd.read_csv(...)` 경로는 작성 당시 로컬 경로(`/Users/...`, `C:/baf/...`)로 되어 있으니, 본인 환경에 맞게 수정 후 실행하세요.

---

## 💡 프로젝트 핵심 인사이트

1. **이탈은 가입 초기에 집중된다** — 초기 onboarding 단계 관리가 유지율의 관건.
2. **경제 환경이 이탈에 영향을 준다** — 실업률·물가·금리 상승은 해지 위험을 높이는 방향.
3. **누수 변수 차단이 신뢰성의 핵심** — 해지일자(`acct_suspd_date`)처럼 타깃과 동일한 정보를 반드시 제거.
4. **고객 가치는 '상품 구조'가 좌우한다** — 투자 성향보다 보험상품 유형이 LTV 차이를 만든다.
