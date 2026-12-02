# regressor 는 hard voting이 없음 기본이 soft이므로 voting argument 자체가 없음
# 맹


import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import BaggingClassifier, BaggingRegressor
from sklearn.ensemble import VotingClassifier, VotingRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor


#1. 데이터

# x, y = load_diabetes(return_X_y=True)

datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.8, random_state = 4444,
    # stratify = y,
    )

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델

xgb = XGBRegressor()
lg = LGBMRegressor()
rf = RandomForestRegressor() 
cat = CatBoostRegressor()

model = VotingRegressor(
    estimators = [('XGB', xgb), ('RF', rf), ('CAT', cat), ('LG', lg)],
    # voting = 'hard', # 디폴트 : 'hard'
    # voting = 'soft',
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수 :', result)


y_pred = model.predict(x_test)
# y_pred = np.round(y_pred)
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

# Voting
# 최종 점수 : 0.848814398263376
# r2:  0.848814398263376


