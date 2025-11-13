# LR_7_task_1.py
# --- Імпорт необхідних бібліотек ---
import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt
import pickle

# --- Крок 1: Завантаження та підготовка даних ---
# Вхідний файл, який містить дані
input_file = 'data_singlevar_regr.txt'

# Завантаження даних з файлу
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# --- Крок 2: Розбивка даних на навчальний та тестовий набори ---
# Використовуємо 80% даних для навчання і 20% для тестування
num_training = int(0.8 * len(X))
num_test = len(X) - num_training

# Тренувальні дані
X_train, y_train = X[:num_training], y[:num_training]

# Тестові дані
X_test, y_test = X[num_training:], y[num_training:]

# --- Крок 3: Створення, навчання та прогнозування ---
# Створення об'єкта лінійного регресора
regressor = linear_model.LinearRegression()

# Навчання моделі на тренувальних даних
regressor.fit(X_train, y_train)

# Прогнозування результату для тестового набору даних
y_test_pred = regressor.predict(X_test)

# --- Крок 4: Візуалізація та оцінка якості ---
# Побудова графіка
plt.scatter(X_test, y_test, color='green', label='Тестові дані')
plt.plot(X_test, y_test_pred, color='black', linewidth=2, label='Лінія регресії')
plt.title('Лінійна регресія однієї змінної')
plt.xlabel('Вхідна змінна')
plt.ylabel('Вихідна змінна')
plt.legend()
plt.show()

# Обчислення метричних параметрів регресора
print("Linear regressor performance:")
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred), 2))
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_test_pred), 2))
print("Median absolute error =", round(sm.median_absolute_error(y_test, y_test_pred), 2))
print("Explained variance score =", round(sm.explained_variance_score(y_test, y_test_pred), 2))
print("R2 score =", round(sm.r2_score(y_test, y_test_pred), 2))

# --- Крок 5: Збереження та завантаження моделі ---
# Файл для збереження навченої моделі
output_model_file = 'model.pkl'

# Збереження моделі за допомогою pickle
with open(output_model_file, 'wb') as f:
    pickle.dump(regressor, f)

# Завантаження моделі з файлу
with open(output_model_file, 'rb') as f:
    regressor_model = pickle.load(f)

# Перевірка роботи завантаженої моделі
y_test_pred_new = regressor_model.predict(X_test)
print("\nПрогноз за допомогою завантаженої моделі:")
print("New mean absolute error =", round(sm.mean_absolute_error(y_test, y_test_pred_new), 2))