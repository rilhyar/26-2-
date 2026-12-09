
import os
import joblib
import pandas as pd

# ==========================================
# 1. 학습된 모델 불러오기
# ==========================================

MODEL_PATH = "models/best_model.joblib"
IMPORTANCE_PATH = "data/feature_importance.csv"

if not os.path.exists(MODEL_PATH):
    print("학습된 모델이 없습니다. 먼저 train.py를 실행해 주세요.")
    exit()

model = joblib.load(MODEL_PATH)

features = ["AT", "V", "AP", "RH"]

# 발전소 데이터의 실제 입력 범위
input_ranges = {
    "AT": (1.81, 37.11),
    "V": (25.36, 81.56),
    "AP": (992.89, 1033.30),
    "RH": (25.56, 100.16)
}


# ==========================================
# 2. 사용자 입력 함수
# ==========================================

def get_conditions(number=""):

    print(f"\n[발전 조건 {number} 입력]")

    values = []

    labels = {
        "AT": "온도 (AT, ℃)",
        "V": "배기 진공도 (V, cmHg)",
        "AP": "대기압 (AP, mbar)",
        "RH": "상대습도 (RH, %)"
    }

    for feature in features:

        minimum, maximum = input_ranges[feature]

        while True:
            try:
                value = float(input(
                    f"{labels[feature]} [{minimum} ~ {maximum}]: "
                ))

                if minimum <= value <= maximum:
                    values.append(value)
                    break

                print("데이터의 입력 범위를 벗어났습니다. 다시 입력해 주세요.")

            except ValueError:
                print("숫자로 입력해 주세요.")

    return pd.DataFrame([values], columns=features)


# ==========================================
# 3. 기능 1: 전력 생산량 예측
# ==========================================

  
def predict_generation():
    print("\n===== 전력 생산량 예측 =====")
    conditions = get_conditions()
    prediction = model.predict(conditions)[0]

    labels = {
        "AT": "온도 (℃)",
        "V": "배기 진공도 (cmHg)",
        "AP": "대기압 (mbar)",
        "RH": "상대습도 (%)"
    }

    print("\n===== 입력한 발전 조건 =====")
    for feature, label in labels.items():
        print(f"{label}: {conditions.iloc[0][feature]}")

    print("\n===== 예측 결과 =====")
    print(f"예상 전력 생산량: {prediction:.2f} MW")



# ==========================================
# 4. 기능 2: 두 발전 조건 비교
# ==========================================


def compare_conditions():
    print("\n===== 발전 조건 비교 =====")
    condition_a = get_conditions("A")
    condition_b = get_conditions("B")

    prediction_a = model.predict(condition_a)[0]
    prediction_b = model.predict(condition_b)[0]

    difference = prediction_b - prediction_a

    labels = {
        "AT": "온도 (℃)",
        "V": "배기 진공도 (cmHg)",
        "AP": "대기압 (mbar)",
        "RH": "상대습도 (%)"
    }

    print("\n===== 발전 조건별 입력값 비교 =====")
    for feature, label in labels.items():
        value_a = condition_a.iloc[0][feature]
        value_b = condition_b.iloc[0][feature]
        print(f"{label}: A {value_a:.2f} / B {value_b:.2f}")

    print("\n===== 조건 비교 결과 =====")
    print(f"조건 A 예상 발전량: {prediction_a:.2f} MW")
    print(f"조건 B 예상 발전량: {prediction_b:.2f} MW")
    print(f"예상 발전량 차이: {abs(difference):.2f} MW")
    print(f"B 기준 발전량 변화: {difference:+.2f} MW")

    if difference > 0:
        print("조건 B의 예상 발전량이 더 높습니다.")
    elif difference < 0:
        print("조건 A의 예상 발전량이 더 높습니다.")
    else:
        print("두 조건의 예상 발전량이 같습니다.")

    print("\n※ 입력 조건에 따른 모델 예측값 비교이며, 실제 발전량의 인과관계를 의미하지 않습니다.")



# ==========================================
# 5. 기능 3: 변수 중요도 분석
# ==========================================


def show_importance():
    print("\n===== 발전 조건별 변수 중요도 =====")

    if not os.path.exists(IMPORTANCE_PATH):
        print("변수 중요도 파일이 없습니다.")
        return

    importance_df = pd.read_csv(IMPORTANCE_PATH)
    importance_df = importance_df.sort_values(
        by="Importance", ascending=False
    )

    names = {
        "AT": "온도",
        "V": "배기 진공도",
        "AP": "대기압",
        "RH": "상대습도"
    }

    max_importance = max(float(importance_df["Importance"].max()), 0)

    print("\n===== 변수 중요도 순위 =====")

    for rank, (_, row) in enumerate(importance_df.iterrows(), start=1):
        feature = row["Feature"]
        importance = float(row["Importance"])

        if max_importance > 0:
            bar_length = int(max(importance, 0) / max_importance * 20)
        else:
            bar_length = 0

        bar = "■" * bar_length

        print(
            f"{rank}위 {names[feature]}: "
            f"{importance:.4f} | {bar}"
        )

    top_feature = importance_df.iloc[0]["Feature"]

    print(f"\n가장 높은 중요도를 보인 변수: {names[top_feature]}")
    print("막대 길이는 가장 높은 중요도를 기준으로 나타낸 상대적 크기입니다.")
    print("중요도는 현재 학습된 모델의 예측에 대한 상대적인 영향력을 나타냅니다.")
    print("변수 중요도가 인과관계를 의미하는 것은 아닙니다.")


# ==========================================
# 6. 메인 메뉴
# ==========================================

def main():

    while True:

        print("\n" + "=" * 45)
        print(" 발전소 전력 생산량 예측 및 조건 분석 시스템")
        print("=" * 45)

        print("1. 전력 생산량 예측")
        print("2. 두 발전 조건 비교")
        print("3. 변수 중요도 분석")
        print("4. 프로그램 종료")

        choice = input("\n원하는 기능의 번호를 선택하세요: ")

        if choice == "1":
            predict_generation()

        elif choice == "2":
            compare_conditions()

        elif choice == "3":
            show_importance()

        elif choice == "4":
            print("\n프로그램을 종료합니다.")
            break

        else:
            print("\n잘못된 입력입니다. 1~4 중에서 선택해 주세요.")


if __name__ == "__main__":
    main()
