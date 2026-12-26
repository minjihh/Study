# 2026-12-27 (일) 디버깅 연습: 고장 난 함수 8개를 고치고 실행하면 자동으로 채점됩니다.
# 실행 : python 복습/2026-12-27_일_디버깅연습.py
# 필요 : numpy, pandas, scikit-learn (GPU, API 키 필요 없음)
# 방법 : 먼저 그대로 실행해서 에러 메시지를 읽고, 함수 안만 고친다. 정답은 같은 날짜 .md 의 5번에 있다.
#        1~6번은 에러가 나는 버그, 7~8번은 에러 없이 값만 틀리는 버그.

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


# 1. keras/keras28_Scaler07_santander.py : 제출용 데이터까지 스케일링해서 (x_train, test_csv)를 반환
def scale_submit(x_train, test_csv):
    scaler = MinMaxScaler()
    scaler = scaler.fit(x_train)
    x_train = scaler.transform(x_train)
    x_test = scaler.transform(x_test)
    return x_train, test_csv


# 2. keras/keras23_softmax1_OneHot_iris.py : 1차원 y를 (행, 클래스 수) numpy 배열로 바꾼다
def one_hot(y):
    ohe = OneHotEncoder()
    return ohe.fit_transform(y)


# 3. pandas/pd06_loc_iloc3_조건.py 응용 : 시가 1100 이상이면서 종가 3000 이상인 행만 뽑는다
def pick(df):
    return df[df['시가'] >= 1100 and df['종가'] >= 3000]


# 4. ml/m03_kfold_train_test_split01_california.py : 회귀 예측을 평가한다 (회귀에 맞는 점수로)
def evaluate(y_test, y_predict):
    return accuracy_score(y_test, y_predict)


# 5. keras/keras36_cnn3_mnist.py : 날짜는 지금 넣고, epoch와 val_loss 자리는 keras가 채우도록 남겨 둔다
#    기대 결과 예) './_save/1227_0710-{epoch:04d}-{val_loss:.4f}.keras'
def make_filepath(date):
    filename = '{epoch:4d}-{date:.4f}.keras'
    return "".join(['./_save/', date, '-', filename])


# 6. ml/m02_kfold_00_iris.py 응용 : 교차검증 평균 점수와 x_test 예측값을 함께 반환
def cv_and_predict(model, x_train, y_train, x_test):
    score = cross_val_score(model, x_train, y_train, cv=5).mean()
    return score, model.predict(x_test)


# 7. pandas/pd03_bogan3_inputer.py : 결측치를 '중위값'으로 채운다 (에러는 안 난다)
def fill_median(data):
    imputer = SimpleImputer()
    imputer3 = SimpleImputer(strategy='median')
    return imputer.fit_transform(data)


# 8. RMSE : y_test는 (행,), model.predict 결과는 (행, 1) 이다 (에러는 안 난다)
def rmse(y_test, y_predict):
    return np.sqrt(np.mean((y_test - y_predict) ** 2))


# ==================== 아래는 채점 코드 (고치지 않기) ====================
def t1():
    a, b = scale_submit(np.array([[0.], [10.]]), np.array([[5.], [20.]]))
    assert np.allclose(a, [[0.], [1.]]), "x_train은 0~1이어야 함"
    assert np.allclose(b, [[0.5], [2.]]), "test_csv도 x_train 기준으로 변환되어야 함 (5 -> 0.5)"


def t2():
    r = one_hot(np.array([0, 2, 1, 2]))
    assert isinstance(r, np.ndarray), f"numpy 배열이어야 함. 지금은 {type(r).__name__}"
    assert r.tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]]


def t3():
    df = pd.DataFrame(
        [['삼성', 1000, 2000], ['현대', 1100, 3000], ['LG', 2000, 500],
         ['아모레', 3500, 6000], ['네이버', 100, 1500]],
        columns=['종목명', '시가', '종가'])
    assert list(pick(df)['종목명']) == ['현대', '아모레']


def t4():
    y = np.array([1.5, 2.5, 3.5, 4.5])
    p = np.array([1.4, 2.7, 3.3, 4.6])
    assert np.isclose(evaluate(y, p), r2_score(y, p)), "회귀의 기본 점수는 r2"


def t5():
    path = make_filepath("1227_0710")
    out = path.format(epoch=7, val_loss=0.12345)
    assert out == "./_save/1227_0710-0007-0.1235.keras" or out == "./_save/1227_0710-0007-0.1234.keras", out


def t6():
    x, y = load_iris(return_X_y=True)
    a, b, c, d = train_test_split(x, y, train_size=0.8, random_state=333, stratify=y)
    s, p = cv_and_predict(DecisionTreeClassifier(random_state=0), a, c, b)
    assert 0.8 < s <= 1 and p.shape == (30,)
    assert (p == d).mean() > 0.8, "x_train 전체로 학습한 모델이어야 함"


def t7():
    d = pd.DataFrame({'x': [1, 2, 100, np.nan]})
    r = fill_median(d)[3, 0]
    assert np.isclose(r, 2), f"중위값은 2인데 {r:.2f}로 채워짐"


def t8():
    y = np.array([1., 2., 3.])
    r = rmse(y, y.reshape(-1, 1))
    assert np.isclose(r, 0), f"완벽한 예측이면 0이어야 하는데 {r:.3f}"


score = 0
for i, t in enumerate([t1, t2, t3, t4, t5, t6, t7, t8], start=1):
    try:
        t()
        print(f"{i}번 정답")
        score += 1
    except Exception as e:
        print(f"{i}번 오답 -> {type(e).__name__}: {str(e)[:150]}")
print(f"점수 : {score} / 8")
