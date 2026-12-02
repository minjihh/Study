# Bagging : 한가지 모델만 사용해서 데이터 활용해보는 방법
# 데이터셋에서 중복을 허용한 무작위 샘플링(Bootstrap Sampling) 방식으로 데이터를 나눠 여러 개의 서브셋을 생성.

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor

#1. 데이터

x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.8, random_state = 444,
    # stratify = y,
    )

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델

# model = DecisionTreeRegressor()
# model = BaggingRegressor(
#     DecisionTreeRegressor(),
#     n_estimators = 100,   # epochs과 비슷
#     random_state = 333,
#     n_jobs = -1,
#     max_samples = 0.8,
#     # bootstrap = True, # 디폴트   # 데이터 중복 허용
#     bootstrap = False,        # 데이터 중복 허용x
# )

model = RandomForestRegressor()



#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수 :', result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print('r2: ', r2)

# DecisionTreeRegressor
# 최종 점수 : 0.6001348133893762
# r2:  0.6001348133893762

# BaggingRegressor -> bootstrap = True
# 최종 점수 : 0.7730051619658873
# r2:  0.7730051619658873

# BaggingRegressor -> bootstrap = False
# 최종 점수 : 0.778049689012927
# r2:  0.778049689012927

# RandomForestRegressor
# 최종 점수 : 0.7982560156541565
# r2:  0.7982560156541565