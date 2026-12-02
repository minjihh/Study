# 맹


import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer 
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

datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.8, random_state = 4444,
    stratify = y,
    )

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델

xgb = XGBClassifier()
lg = LGBMClassifier()
rf = RandomForestClassifier() 
cat = CatBoostClassifier()

model = VotingClassifier(
    estimators = [('XGB', xgb), ('RF', rf), ('CAT', cat), ('LG', lg)],
    # voting = 'hard', # 디폴트 : 'hard'
    voting = 'soft',
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수 :', result)


y_pred = model.predict(x_test)
# y_pred = np.round(y_pred)
acc = accuracy_score(y_test, y_pred)
print("acc: ", acc)

# DecisionTreeClassifier
# 최종 점수 : 0.9210526315789473
# acc:  0.9210526315789473

# BaggingClassifier -> bootstrap = True
# 최종 점수 : 0.9298245614035088
# acc:  0.9298245614035088

# BaggingClassifier -> bootstrap = False
# 최종 점수 : 0.9298245614035088
# acc:  0.9298245614035088

# RandomForestClassifier
# 최종 점수 : 0.9385964912280702
# acc:  0.9385964912280702

# Voting : 'hard'
# 최종 점수 : 0.956140350877193
# acc:  0.956140350877193

# Voting : 'soft'
# 최종 점수 : 0.9649122807017544
# acc:  0.9649122807017544