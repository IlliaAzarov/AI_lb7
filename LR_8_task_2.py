# LR_8_task_2.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# --- Крок 1: Генерація даних ---
# !!! УВАГА: Оберіть свій варіант з таблиці 2.2 !!!
# --- Приклад для Варіанту 1 ---
m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1) # y = 0.5x^2 + x + 2 + шум
# -----------------------------

# --- Крок 2: Побудова та аналіз лінійної моделі ---
# Навчання простої лінійної моделі
lin_reg = LinearRegression()
lin_reg.fit(X, y)

# Візуалізація лінійної моделі
plt.figure(figsize=(10, 6))
plt.scatter(X, y, label='Згенеровані дані')
plt.plot(X, lin_reg.predict(X), color='red', linewidth=2, label='Лінійна регресія')
plt.title('Лінійна модель на нелінійних даних (погана апроксимація)')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()

# --- Крок 3: Побудова та аналіз поліноміальної моделі ---
# Перетворення ознак: додаємо квадрат ознаки X (оскільки дані квадратичні)
poly_features = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly_features.fit_transform(X)

# Навчання моделі на перетворених даних
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)

# Візуалізація поліноміальної моделі
# Створюємо плавний діапазон значень для побудови кривої
X_new = np.linspace(-5, 1, 100).reshape(100, 1)
X_new_poly = poly_features.transform(X_new)
y_new = poly_reg.predict(X_new_poly)

plt.figure(figsize=(10, 6))
plt.scatter(X, y, label='Згенеровані дані')
plt.plot(X_new, y_new, "r-", linewidth=2, label="Поліноміальний прогноз (d=2)")
plt.title('Поліноміальна модель на нелінійних даних (добра апроксимація)')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()

# --- Крок 4: Вивід рівнянь ---
print("Модельне рівняння (яке ми генерували): y = 0.5*x^2 + 1.0*x + 2.0 + шум")
# Коефіцієнти: [коефіцієнт при x, коефіцієнт при x^2]
# Intercept - це вільний член (b0)
b0 = poly_reg.intercept_[0]
b1 = poly_reg.coef_[0][0]
b2 = poly_reg.coef_[0][1]
print(f"Отримане рівняння регресії: y = {b2:.2f}*x^2 + {b1:.2f}*x + {b0:.2f}")