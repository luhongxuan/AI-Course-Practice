import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, SGDRegressor, Ridge
from sklearn.model_selection import train_test_split

np.random.seed(42)

# ------------------------------------------
# 1. 亂數給定一個四次方(包括0, 1, 2, 3, 4次方)的函數
# ------------------------------------------
m = 500
X = 6 * np.random.rand(m, 1) - 3

# 設定四次方方程式: y = 0.5x^4 - x^3 - 2x^2 + x + 5 + noise
y = 0.5 * X**4 - X**3 - 2 * X**2 + X + 5 + np.random.randn(m, 1) * 3

# 將資料分成訓練集和測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
m = len(X_train)

poly_features = PolynomialFeatures(degree=4, include_bias=False)
X_poly_train = poly_features.fit_transform(X_train)
X_poly_test = poly_features.transform(X_test)

# 加上 x0 = 1 的常數項
X_b_train = np.c_[np.ones((m, 1)), X_poly_train]
X_b_test = np.c_[np.ones((len(X_test), 1)), X_poly_test]

# ------------------------------------------
# 2. 用 Normal Equation 求解
# ------------------------------------------
# 【數學公式法】: Normal Equation的公式: theta_hat = (X^T * X)^(-1) * X^T * y
theta_ne = np.linalg.inv(X_b_train.T.dot(X_b_train)).dot(X_b_train.T).dot(y_train)

# 【套件法】: LinearRegression()
lin_reg = LinearRegression()
lin_reg.fit(X_poly_train, y_train)

# ------------------------------------------
# 3. 用 Batch Gradient Descent (BGD) 求解
# ------------------------------------------
# 這裡的學習率和迭代次數原本是與老師寫的一樣，不過我發現圖形畫出來沒有看到線，
# 經過研究後才發現四次方的數值太大了，導致梯度發散了，這裡好像是需要使用特徵縮放，不過因為老師沒有提到，
# 所以這裡我改用將學習率調小，迭代次數調大，才終於可以看到線
eta = 0.00001
n_iterations = 500000

# 【數學公式法】
theta_bgd = np.random.randn(5, 1)
for iteration in range(n_iterations):
    # cost function 的梯度: (1/m) * X^T * (X * theta - y)
    gradients = 1 / m * X_b_train.T.dot(X_b_train.dot(theta_bgd) - y_train) 
    theta_bgd = theta_bgd - eta * gradients

# ------------------------------------------
# 4. 加上 Regularization，並用 Normal Equation 求解 (Ridge)
# ------------------------------------------
alpha_reg = 1.0 # 正規化強度

# 【數學公式法】
A = np.eye(5)
# Bias 項不懲罰，所以 A[0, 0] = 0
A[0, 0] = 0 
# Normal Equation 加上 Ridge 的公式是: theta = (X^T * X + alpha * A)^(-1) * X^T * y
theta_ridge_ne = np.linalg.inv(X_b_train.T.dot(X_b_train) + alpha_reg * A).dot(X_b_train.T).dot(y_train)

# 【套件法】: Ridge()
ridge_reg = Ridge(alpha=alpha_reg, solver="cholesky")
ridge_reg.fit(X_poly_train, y_train)

# ------------------------------------------
# 5. 加上 Regularization，並用 Batch Gradient Descent 求解
# ------------------------------------------
# 【數學公式法】
eta = 0.00001
n_iterations = 500000

theta_ridge_bgd = np.random.randn(5, 1)
for iteration in range(n_iterations):
    penalty = np.copy(theta_ridge_bgd)
    penalty[0] = 0 # Bias 項不用懲罰
    
    # 梯度加入 L2 正規化項的公式: (1/m) * X^T * (X * theta - y) + (alpha / m) * penalty
    gradients_ridge = 1 / m * X_b_train.T.dot(X_b_train.dot(theta_ridge_bgd) - y_train) + (alpha_reg / m) * penalty
    theta_ridge_bgd = theta_ridge_bgd - eta * gradients_ridge

# 【套件法】: SGDRegressor(penalty="l2")
sgd_reg = SGDRegressor(penalty="l2", alpha=0.1, max_iter=10000, tol=1e-5, learning_rate='constant', eta0=0.00001)
sgd_reg.fit(X_poly_train, y_train.ravel())

# ------------------------------------------
# 6. 將上述的點及四種解法的線於圖形中畫出
# ------------------------------------------
X_new = np.linspace(-3, 3, 100).reshape(-1, 1)
X_new_poly = poly_features.transform(X_new)
X_new_b = np.c_[np.ones((100, 1)), X_new_poly]

y_predict_ne = X_new_b.dot(theta_ne)
y_predict_bgd = X_new_b.dot(theta_bgd)
y_predict_ridge_ne = X_new_b.dot(theta_ridge_ne)
y_predict_ridge_bgd = X_new_b.dot(theta_ridge_bgd)

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, color='blue', alpha=0.6, label='Train Data')
plt.scatter(X_test, y_test, color='orange', alpha=0.8, label='Test Data')

plt.plot(X_new, y_predict_ne, 'r-', linewidth=3, label='1. Normal Equation')
plt.plot(X_new, y_predict_bgd, 'g--', linewidth=3, label='2. Batch GD')
plt.plot(X_new, y_predict_ridge_ne, 'y-.', linewidth=2, label='3. Ridge (Normal Equation)')
plt.plot(X_new, y_predict_ridge_bgd, 'm:', linewidth=2, label='4. Ridge (Batch GD)')

plt.xlabel('X')
plt.ylabel('y')
plt.title('Polynomial Regression (Degree=4) with 4 Methods')
plt.legend(loc="upper left")
plt.show()