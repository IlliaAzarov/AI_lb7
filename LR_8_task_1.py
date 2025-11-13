# LR_8_task_1.py
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- Крок 1: Завантаження та підготовка даних ---
# Завантаження вбудованого набору даних по діабету
diabetes = datasets.load_diabetes()
X, y = diabetes.data, diabetes.target

# Розділення даних на навчальну та тестову вибірки (50% на тест)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)

# --- Крок 2: Навчання моделі та оцінка ---
# Створення та навчання моделі лінійної регресії
regr = linear_model.LinearRegression()
regr.fit(X_train, y_train)

# Прогноз по тестовій вибірці
y_pred = regr.predict(X_test)

# Виведення коефіцієнтів регресії та метрик якості
print('Coefficients:', regr.coef_)
print('Intercept:', regr.intercept_)
print('Mean absolute error (MAE): %.2f' % mean_absolute_error(y_test, y_pred))
print('Mean squared error (MSE): %.2f' % mean_squared_error(y_test, y_pred))
print('Coefficient of determination (R2): %.2f' % r2_score(y_test, y_pred))

# --- Крок 3: Візуалізація результатів ---
# Графік показує відповідність між реальними (виміряними)
# та прогнозованими (передбаченими) значеннями
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, edgecolors=(0, 0, 0), alpha=0.7)
# Пряма лінія показує ідеальний випадок, коли y_test = y_pred
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('Виміряно')
plt.ylabel('Передбачено')
plt.title('Відповідність прогнозу реальним даним')
plt.show()