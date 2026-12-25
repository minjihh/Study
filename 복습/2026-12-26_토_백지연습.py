# 2026-12-26 (토) 백지 연습: 함수 8개를 직접 채우고 실행하면 자동으로 채점됩니다.
# 실행 : python 복습/2026-12-26_토_백지연습.py
# 필요 : numpy, pandas, scikit-learn (GPU, API 키 필요 없음)
# 방법 : raise NotImplementedError 를 지우고 코드를 쓴다. 정답은 같은 날짜 .md 의 4번에 있다.

import numpy as np
import pandas as pd


# 1. 데코레이터 (python/p04_Deco_timer.py 응용)
#    함수 실행 전에 log 리스트에 "시작", 실행 후에 "끝"을 넣는다.
#    인자가 있는 함수에도 쓸 수 있고, 원래 함수의 반환값도 돌려줘야 한다.
log = []

def deco(func):
    raise NotImplementedError


# 2. 경사하강법 (keras2/keras78_gradient2.py)
#    f(x) = x**2 - 4x + 6 에서 x를 epochs번 갱신한 뒤의 x를 반환
def descent(x, lr, epochs):
    raise NotImplementedError


# 3. 시계열 자르기 (keras/keras56_split1.py)
#    size개씩 잘라 앞의 size-1개는 x, 마지막 1개는 y
def split_xy(dataset, size):
    raise NotImplementedError


# 4. softmax (keras2/keras78_09_softmax.py 응용)
#    (행, 클래스) 2차원 입력에서 "행마다" 합이 1이 되게 한다.
def softmax(x):
    raise NotImplementedError


# 5. 이상치 (pandas/pd07_outlier2.py)
#    IQR * 1.5 경계를 벗어난 값을 경계값으로 바꾼 배열을 반환
def clip_outlier(data):
    raise NotImplementedError


# 6. 조건 + 컬럼 선택 (pandas/pd06_loc_iloc3_조건.py)
#    '시가'가 price 이상인 행의 '종가'만, loc 한 번으로 뽑는다.
def pick_close(df, price):
    raise NotImplementedError


# 7. 전처리 (ml/m03_kfold_train_test_split00_iris.py)
#    MinMaxScaler의 기준을 train에서만 정하고 (x_train, x_test)를 변환해 반환
def scale(x_train, x_test):
    raise NotImplementedError


# 8. 스태킹용 새 train 데이터 (ml/m17_Stacking_생코딩01_cancer.py 개선)
#    모델마다 "자기가 학습하지 않은 행"에 대한 예측(5-fold)을 한 컬럼씩 쌓아 (행, 모델 수)로 반환
def make_oof(models, x_train, y_train):
    raise NotImplementedError


# ==================== 아래는 채점 코드 (고치지 않기) ====================
def t1():
    log.clear()

    @deco
    def add(a, b):
        log.append("실행")
        return a + b

    assert add(1, b=2) == 3, "반환값이 3이어야 함 (wrapper에서 return 했나요?)"
    assert log == ["시작", "실행", "끝"], f"순서가 다름: {log}"


def t2():
    assert np.isclose(descent(100.0, 0.1, 1), 80.4), "1번 갱신하면 80.4"
    assert np.isclose(descent(100.0, 0.1, 50), 2.0013987), "50번 갱신하면 2.0014"
    assert np.isclose(descent(100.0, 1.0, 1), -96.0), "lr=1.0이면 -96"


def t3():
    x, y = split_xy(np.arange(1, 11), 5)
    x, y = np.array(x), np.array(y)
    assert x.shape == (6, 4) and y.shape == (6,), f"shape: {x.shape}, {y.shape}"
    assert x[-1].tolist() == [6, 7, 8, 9] and y[-1] == 10, "마지막 창이 다름"


def t4():
    r = softmax(np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]]))
    assert r.shape == (2, 3), f"shape: {r.shape}"
    assert np.allclose(r.sum(axis=1), 1), "행마다 합이 1이어야 함 (axis, keepdims 확인)"
    assert np.allclose(r[1], 1 / 3), "같은 값이면 확률도 같아야 함"


def t5():
    a = np.array([-10, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 50])
    r = clip_outlier(a)
    assert r[0] == -5 and r[-1] == 19, f"경계는 -5와 19: {r[0]}, {r[-1]}"
    assert r[1:-1].tolist() == a[1:-1].tolist(), "정상값은 바뀌면 안 됨"


def t6():
    df = pd.DataFrame(
        [["삼성", 1000, 2000], ["현대", 1100, 3000], ["LG", 2000, 500],
         ["아모레", 3500, 6000], ["네이버", 100, 1500]],
        index=["031", "059", "033", "045", "023"], columns=["종목명", "시가", "종가"])
    r = pick_close(df, 1100)
    assert isinstance(r, pd.Series), f"Series여야 함: {type(r)}"
    assert r.to_dict() == {"059": 3000, "033": 500, "045": 6000}, f"결과: {r.to_dict()}"


def t7():
    a, b = scale(np.array([[0.0], [10.0]]), np.array([[5.0], [20.0]]))
    assert a.ravel().tolist() == [0, 1], "train은 0~1"
    assert b.ravel().tolist() == [0.5, 2.0], f"test는 train 기준이라 1을 넘을 수 있음: {b.ravel()}"


def t8():
    from sklearn.datasets import load_breast_cancer
    from sklearn.tree import DecisionTreeClassifier
    x, y = load_breast_cancer(return_X_y=True)
    r = make_oof([DecisionTreeClassifier(random_state=0),
                  DecisionTreeClassifier(max_depth=3, random_state=0)], x, y)
    assert r.shape == (569, 2), f"(행, 모델 수)여야 함: {r.shape} (.T 했나요?)"
    acc = (r[:, 0] == y).mean()
    assert acc < 0.99, f"정확도 {acc:.3f}: 학습한 행을 다시 예측했음 (누수)"
    assert acc > 0.85, f"정확도 {acc:.3f}: 행 순서가 섞이지 않았는지 확인"


if __name__ == "__main__":
    score = 0
    for i, t in enumerate([t1, t2, t3, t4, t5, t6, t7, t8], start=1):
        try:
            t()
            score += 1
            print(f"{i}번 정답")
        except NotImplementedError:
            print(f"{i}번 아직 안 씀")
        except Exception as e:
            print(f"{i}번 오답 -> {type(e).__name__}: {e}")
    print(f"점수 : {score} / 8")
