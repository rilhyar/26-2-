
import os
import json
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    RandomizedSearchCV
)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.inspection import permutation_importance

import joblib


# ==========================================
# 1. 폴더 준비
# ==========================================

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("=" * 50)
print("발전소 전력 생산량 예측 모델 학습 시작")
print("=" * 50)


# ==========================================
# 2. 데이터 가져오기
# ==========================================

print("\n[1단계] 발전소 데이터 가져오는 중...")

dataset = fetch_ucirepo(id=294)

X = dataset.data.features.copy()
y = dataset.data.targets.copy()

# 분석에 사용할 변수 이름 정리
X = X.iloc[:, :4]
X.columns = ["AT", "V", "AP", "RH"]
y = y.iloc[:, 0]
y.name = "PE"

df = pd.concat([X, y], axis=1)

# 숫자형 데이터로 변환
df = df.apply(pd.to_numeric, errors="coerce")

# 결측치와 중복 데이터 확인
print("원본 데이터 크기:", df.shape)
print("결측치 개수:", df.isnull().sum().sum())
print("중복 데이터 개수:", df.duplicated().sum())

# 결측치 제거
df = df.dropna()

# 중복 데이터 제거
df = df.drop_duplicates()

# 데이터 저장
df.to_csv("data/power_plant.csv", index=False)

X = df[["AT", "V", "AP", "RH"]]
y = df["PE"]

print("최종 데이터 크기:", df.shape)


# ==========================================
# 3. 학습 데이터와 테스트 데이터 분리
# ==========================================

print("\n[2단계] 학습 데이터와 테스트 데이터 분리 중...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("학습 데이터:", len(X_train))
print("테스트 데이터:", len(X_test))


# ==========================================
# 4. 예측 알고리즘 성능 비교
# ==========================================

print("\n[3단계] 여러 예측 알고리즘 비교 중...")

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    )
}

comparison_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    mean_score = scores.mean()

    comparison_results.append({
        "Algorithm": name,
        "Mean CV R2": mean_score
    })

    print(f"{name}: R2 = {mean_score:.4f}")

comparison_df = pd.DataFrame(comparison_results)
comparison_df = comparison_df.sort_values(
    by="Mean CV R2",
    ascending=False
)

comparison_df.to_csv(
    "data/model_comparison.csv",
    index=False
)

best_name = comparison_df.iloc[0]["Algorithm"]

print("\n가장 성능이 좋은 알고리즘:", best_name)


# ==========================================
# 5. 최적의 하이퍼파라미터 찾기
# ==========================================

print("\n[4단계] 최적의 모델 설정 찾는 중...")

param_grids = {
    "Linear Regression": {
        "fit_intercept": [True, False]
    },

    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },

    "Extra Trees": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    },

    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4],
        "min_samples_split": [2, 5, 10]
    }
}

best_model = models[best_name]

search = RandomizedSearchCV(
    estimator=best_model,
    param_distributions=param_grids[best_name],
    n_iter=12,
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

final_model = search.best_estimator_

print("최적의 설정:", search.best_params_)
print("교차검증 최고 R2:", round(search.best_score_, 4))


# ==========================================
# 6. 최종 모델 평가
# ==========================================

print("\n[5단계] 최종 모델 평가 중...")

predictions = final_model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\n===== 최종 평가 결과 =====")
print(f"R2 점수: {r2:.4f}")
print(f"MAE: {mae:.4f} MW")
print(f"RMSE: {rmse:.4f} MW")


# ==========================================
# 7. 변수 중요도 분석
# ==========================================

print("\n[6단계] 변수 중요도 분석 중...")

importance = permutation_importance(
    final_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="r2",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    "data/feature_importance.csv",
    index=False
)

print(importance_df)


# ==========================================
# 8. 학습된 모델과 평가 결과 저장
# ==========================================

print("\n[7단계] 학습 결과 저장 중...")

joblib.dump(
    final_model,
    "models/best_model.joblib"
)

evaluation = {
    "algorithm": best_name,
    "r2_score": float(r2),
    "mae": float(mae),
    "rmse": float(rmse),
    "best_parameters": search.best_params_
}

with open(
    "data/evaluation_result.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        evaluation,
        file,
        ensure_ascii=False,
        indent=4
    )


# ==========================================
# 9. 완료
# ==========================================

print("\n" + "=" * 50)
print("모델 학습이 완료되었습니다!")
print("학습된 모델: models/best_model.joblib")
print("평가 결과: data/evaluation_result.json")
print("알고리즘 비교: data/model_comparison.csv")
print("변수 중요도: data/feature_importance.csv")
print("=" * 50)
