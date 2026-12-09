
# 발전소 전력 생산량 예측 및 발전 조건 분석 시스템

## 1. 프로젝트 소개
본 프로젝트는 발전소의 환경 조건을 바탕으로 예상 전력 생산량을 예측하고, 서로 다른 발전 조건에 따른 예측 결과를 비교할 수 있는 프로그램입니다.

UCI Machine Learning Repository의 Combined Cycle Power Plant 데이터를 활용하여 예측 모델을 학습했습니다.

## 2. 주요 기능
1. **전력 생산량 예측**: 온도, 배기 진공도, 대기압, 상대습도를 입력하면 예상 전력 생산량을 예측합니다.
2. **발전 조건 비교**: 두 가지 발전 조건을 입력하고 각각의 예상 전력 생산량과 차이를 비교합니다.
3. **변수 중요도 분석**: 예측 모델에서 각 환경 변수가 갖는 상대적인 중요도를 확인합니다.

## 3. 사용 데이터
- 데이터 출처: [UCI Machine Learning Repository - Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined%2Bcycle%2Bpower%2Bplant)
- 원본 데이터: 9,568개
- 중복 데이터 제거 후: 9,527개
- 입력 변수: AT(온도), V(배기 진공도), AP(대기압), RH(상대습도)
- 예측 대상: PE(전력 생산량, MW)

## 4. 사용 알고리즘
다음 네 가지 회귀 알고리즘을 비교했습니다.
- Linear Regression
- Random Forest
- Extra Trees
- Gradient Boosting

비교 결과 Extra Trees가 가장 높은 교차검증 R²를 보여 최종 모델로 선정했습니다. 이후 하이퍼파라미터 튜닝을 진행했습니다.

## 5. 모델 평가 결과
- 최종 모델: Extra Trees
- 테스트 데이터 R²: 0.9602
- MAE: 2.3844 MW
- RMSE: 3.4214 MW

## 6. 실행 방법

### 필요한 라이브러리 설치
```bash
py -m pip install pandas numpy scikit-learn joblib ucimlrepo
```

### 모델 학습
```bash
py train.py
```

### 프로그램 실행
```bash
py app.py
```

※ train.py를 먼저 실행해야 예측 프로그램을 사용할 수 있습니다. 모델 파일은 학습 과정에서 models 폴더에 생성됩니다.

## 7. 파일 구성
- train.py: 데이터 전처리, 알고리즘 비교, 모델 학습 및 평가
- app.py: 전력 생산량 예측 및 발전 조건 분석 프로그램
- data/: 전처리 데이터와 모델 평가 결과
- models/: 학습된 예측 모델 저장 위치

## 8. 개발 환경
- Python
- pandas
- NumPy
- scikit-learn
- joblib
- ucimlrepo
