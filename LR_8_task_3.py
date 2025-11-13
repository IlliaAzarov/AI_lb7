# LR_8_task_3.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# --- Функція для побудови кривих навчання ---
def plot_learning_curves(model, X, y, title):
    # Розділяємо дані на навчальні та валідаційні (для перевірки)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=10)
    train_errors, val_errors = [], []

    # Ітеруємо по зростаючому розміру навчального набору
    for m in range(1, len(X_train)):
        model.fit(X_train[:m], y_train[:m])
        y_train_predict = model.predict(X_train[:m])
        y_val_predict = model.predict(X_val)
        train_errors.append(mean_squared_error(y_train[:m], y_train_predict))
        val_errors.append(mean_squared_error(y_val, y_val_predict))

    # Побудова графіка
    plt.figure(figsize=(10, 6))
    # Використовуємо корінь з MSE (RMSE) для кращої інтерпретації
    plt.plot(np.sqrt(train_errors), "r-+", linewidth=2, label="Навчальний набір")
    plt.plot(np.sqrt(val_errors), "b-", linewidth=3, label="Перевірочний набір")
    plt.legend(loc="upper right")
    plt.xlabel("Розмір навчального набору")
    plt.ylabel("RMSE")
    plt.title(title)
    plt.ylim(0, 3) # Обмежимо вісь Y для кращої візуалізації
    plt.show()

# --- Генерація даних (аналогічно завданню 8.2, варіант 1) ---
m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# --- Графік 1: Криві навчання для лінійної моделі (недонавчання) ---
lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X, y, "Криві навчання для лінійної моделі (недонавчання)")

# --- Графік 2: Криві навчання для складної поліноміальної моделі (перенавчання) ---
# Використовуємо Pipeline для об'єднання кроків
polynomial_regression_overfit = Pipeline([
    ("poly_features", PolynomialFeatures(degree=10, include_bias=False)),
    ("lin_reg", LinearRegression()),
])
plot_learning_curves(polynomial_regression_overfit, X, y, "Криві навчання для поліноміальної моделі d=10 (перенавчання)")


# --- Графік 3: Криві навчання для оптимальної поліноміальної моделі ---
polynomial_regression_good = Pipeline([
    ("poly_features", PolynomialFeatures(degree=2, include_bias=False)),
    ("lin_reg", LinearRegression()),
])
plot_learning_curves(polynomial_regression_good, X, y, "Криві навчання для поліноміальної моделі d=2 (оптимальна)")