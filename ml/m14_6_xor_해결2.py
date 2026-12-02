# m11_5 카피

import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization
from sklearn.tree import DecisionTreeClassifier
import tensorflow as tf


tf.random.set_seed(333)
np.random.seed(333)
print(tf.__version__)  # 2.21.0

#1. 데이터
x_data = np.array([[0, 0], [0,1], [1,0], [1,1]])
y_data = np.array([0, 1, 1, 0])

#2. 모델
# model = Perceptron()
# model = LinearSVC()
model = DecisionTreeClassifier()
# model.add(Dense(100000, input_dim = 2,))
# # model.add(BatchNormalization())
# # model.add(Dense(10))
# # model.add(BatchNormalization())
# model.add(Dense(5,))
# model.add(Dense(5, ))
# model.add(Dense(5, ))
# model.add(Dense(5, ))
# model.add(Dense(5,))


# model.add(Dense(1, activation = 'sigmoid'))

#3. 컴파일 훈련
# model.compile(loss = 'binary_crossentropy', optimizer = 'adam',
#               metrics = ['acc'])
model.fit(x_data, y_data)

#4. 평가, 예측
y_predict = model.predict(x_data)
result = model.score(x_data, y_data)
print("acc :", result)

acc = accuracy_score(y_data, np.round(y_predict))
print("accuracy_score :", acc)

# acc : 1.0
# accuracy_score : 1.0