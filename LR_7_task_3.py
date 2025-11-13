# LR_7_task_3.py
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

# Завантаження даних з кількома змінними
input_file = 'data_multivar_regr.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розбивка даних
num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# --- Частина 1: Лінійна регресія ---
linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)
y_test_pred = linear_regressor.predict(X_test)

print("Linear Regressor performance:")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))

# --- Частина 2: Поліноміальна регресія ---
# Створюємо поліноміальний регресор ступеня 10
polynomial = PolynomialFeatures(degree=10)

# Перетворюємо тренувальні дані, додаючи поліноміальні ознаки
X_train_transformed = polynomial.fit_transform(X_train)

# Створюємо нову модель і навчаємо її на перетворених даних
poly_linear_model = linear_model.LinearRegression()
poly_linear_model.fit(X_train_transformed, y_train)

# --- Частина 3: Порівняння прогнозів для однієї точки ---
# Тестова точка з лабораторної роботи
datapoint = [[7.75, 6.35, 5.56]]

# Прогноз за допомогою лінійного регресора
linear_prediction = linear_regressor.predict(datapoint)
print("\nLinear regression prediction:", round(linear_prediction[0], 2))

# Перетворюємо тестову точку на поліноміальну
poly_datapoint = polynomial.transform(datapoint)

# Прогноз за допомогою поліноміального регресора
polynomial_prediction = poly_linear_model.predict(poly_datapoint)
print("Polynomial regression prediction:", round(polynomial_prediction[0], 2))