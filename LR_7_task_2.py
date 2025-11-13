# LR_7_task_2.py
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt
import pickle


input_file = 'data_regr_1.txt'

# --- Далі код повністю аналогічний завданню 7.1 ---
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

num_training = int(0.8 * len(X))
num_test = len(X) - num_training

X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)
y_test_pred = regressor.predict(X_test)

plt.scatter(X_test, y_test, color='blue', label='Тестові дані')
plt.plot(X_test, y_test_pred, color='red', linewidth=2, label='Лінія регресії')
plt.title('Завдання 7.2')
plt.xlabel('Вхідна змінна')
plt.ylabel('Вихідна змінна')
plt.legend()
plt.show()

print("Linear regressor performance:")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))