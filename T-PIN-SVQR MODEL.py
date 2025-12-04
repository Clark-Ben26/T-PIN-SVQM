import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 或者 'Agg', 'Qt5Agg' 等
import matplotlib.pyplot as plt
import scipy
import seaborn as sns
import math
from scipy.stats import skewnorm, expon
from sklearn.svm  import SVR
from sklearn.linear_model  import LinearRegression
from scipy.optimize  import minimize
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics  import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from scipy.stats import gaussian_kde
from scipy.integrate import quad
from scipy.stats import kurtosis
# 自定义损失函数的凸部分 L1(x) 和凹部分 L2(x)
def L1(residual, params):
    """凸部分: ε-不敏感 Pinball 损失"""
    tau = params['tau']
    epsilon = params['epsilon']
    return np.piecewise(residual,
                        [residual >= epsilon,
                         (residual >= -epsilon) & (residual <= epsilon),
                         residual <= -epsilon],
                        [lambda x: tau * (x - epsilon),
                         0,
                         lambda x: (1 - tau) * (-x - epsilon)])
def L2(residual, params):
    """凹部分: 截断损失函数"""
    tau = params['tau']
    eta = params['eta']
    return np.piecewise(residual,
                        [residual >= -eta,
                         residual < -eta],
                        [0, lambda x: -(1 - tau) * (x + eta)])
def total_loss(beta, X, y_noisy, params):
    """结合凸部分 L1 和 凹部分 L2，带正则化项"""
    y_pred = X @ beta  # 预测值
    residual = y_noisy - y_pred  # 残差
    loss = L1(residual, params) - L2(residual, params)
    regularization = params['alpha'] * np.sum(beta  ** 2)  # L2正则化
    return np.sum(loss)  + regularization
def gradient_h(beta, X, y_noisy, params):
    """计算凹部分 h(beta) 的梯度"""
    residual = y_noisy - X @ beta  # 残差
    dh = np.where(residual  < -params['eta'], (1 - params['tau']) * (-1), 0)
    grad = -X.T @ dh
    return grad
def cccp_objective(beta_var, X, y_noisy, grad_h, params):
    """CCCP优化目标函数"""
    y_pred = X @ beta_var
    residual = y_noisy - y_pred  # 残差
    loss = L1(residual, params)
    regularization = params['alpha'] * np.sum(beta_var  ** 2)
    linear_term = grad_h @ beta_var
    return np.sum(loss)  + regularization - linear_term
def cccp_optimizer(X, y_noisy, params, max_iter=100, tol=1e-6):
    """CCCP优化方法的实现"""
    beta = np.zeros(X.shape[1])   # 初始化beta
    for iteration in range(max_iter):
        beta_old = beta.copy()
        grad_h_value = gradient_h(beta, X, y_noisy, params)

        # 定义CCCP优化目标
        res = minimize(cccp_objective, beta, args=(X, y_noisy, grad_h_value, params), method='SLSQP',
                       options={'disp': False})

        if not res.success:
            print(f"优化在迭代{iteration}时未收敛: {res.message}")
            break
        beta = res.x
        delta = np.linalg.norm(beta  - beta_old)
        if delta < tol:
            print(f"CCCP在迭代{iteration}时收敛。")
            break
    else:
        print("CCCP达到最大迭代次数。")
    return beta
# 示例数据生成
np.random.seed(0)
x = np.linspace(0,  6, 600).reshape(-1, 1)
# 根据公式y=2x+1计算y值
y = 2 * x + 1
# 生成均值为0，标准差为2的左偏噪声（负偏度）
noise = skewnorm.rvs(a=-8, loc=2, scale=2, size=x.shape)
# 将噪声添加到y值中，得到最终的y值
y_noisy = y + noise
# 利用SVR拟合效果的平移性，获取噪声的偏度和峰度信息
# 去趋势处理
model_trend = LinearRegression()
model_trend.fit(x,  y_noisy)
y_trend = model_trend.predict(x)
y_denoised = y_noisy - y_trend
# 计算偏度
skew = stats.skew(y_denoised)
print(f"Skewness: {skew}")
# 计算数据的峰度
kurt = kurtosis(y_denoised)
print("Kurtosis:", kurt)
# 构造与tau相关的变量
p = skew*(1 / np.pi) * (np.pi + np.arctan(kurt))
# 设置绘图风格
sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))
sns.histplot(noise, bins=30, kde=True, color='skyblue')
plt.title('Distribution of Noise')
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.show()
def modified_function(p):
    # 原始函数值
    original_value = (1 / np.pi) * (np.pi / 2 - np.arctan((p)/2))

    # 判断条件并应用平滑过渡
    if original_value <= 0.4:
        return (1 / np.pi) * (np.pi / 2 - np.arctan((p)/2))
    elif original_value >= 0.6:
        return (1 / np.pi) * (np.pi / 2 - np.arctan((p)/2))
    else:
        transition_value = -0.25*p**3+0.5
        return transition_value
tau = modified_function(p)
# 设置不敏感带宽度 epsilon
max_deviation = np.max(y_denoised)
epsilon = 0
# 确定截断点 eta
max_deviation = np.max(y_denoised)
eta = abs(np.percentile(y_denoised, 10))
# 更新参数字典
params = {
    'tau': tau,
    'epsilon': epsilon,
    'eta': eta,
    'alpha': 0.0  # 正则化系数
}
# 标准化数据
scaler_x = StandardScaler()
scaler_y = StandardScaler()
x_scaled = scaler_x.fit_transform(x)
y_scaled = scaler_y.fit_transform(y_noisy.reshape(-1,  1)).flatten()

# 添加截距项到特征矩阵
X_design = np.hstack([x_scaled,  np.ones((x_scaled.shape[0],  1))])

# 调整参数并训练模型
beta_opt = cccp_optimizer(X_design, y_scaled, params)

# 预测
y_pred_scaled = X_design @ beta_opt
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1,  1)).flatten()
# 使用SVR进行拟合
svr_model = SVR(kernel='linear')
svr_model.fit(X_design,  y_scaled)
y_svr_pred_scaled = svr_model.predict(X_design)
y_svr_pred = scaler_y.inverse_transform(y_svr_pred_scaled.reshape(-1,  1)).flatten()

# 评估模型性能
mse_cccp = np.mean((y.flatten() - y_pred) ** 2)
s=mean_squared_error(y,y_pred)
rmse_cccp = np.sqrt(mse_cccp)
mae_cccp = mean_absolute_error(y.flatten(), y_pred)
r2_cccp = r2_score(y.flatten(), y_pred)

mse_svr = np.mean((y.flatten() - y_svr_pred) ** 2)
rmse_svr = np.sqrt(mse_svr)
mae_svr = mean_absolute_error(y.flatten(), y_svr_pred)
r2_svr = r2_score(y.flatten(), y_svr_pred)

# 打印评估结果
print("CCCP Model Performance:")
print(f"MSE: {mse_cccp:.4f}, RMSE: {rmse_cccp:.4f}, MAE: {mae_cccp:.4f}, R2: {r2_cccp:.4f}")
print("\nSVR Model Performance:")
print(f"MSE: {mse_svr:.4f}, RMSE: {rmse_svr:.4f}, MAE: {mae_svr:.4f}, R2: {r2_svr:.4f}")
# 打印 epsilon 和 eta
print(f"epsilon: {epsilon:.4f}")
print(f"eta: {eta:.4f}")
print(f"tau: {tau}")
print("p:", p)
# 绘图
plt.figure(figsize=(10,  5))
plt.plot(x,  y_pred, 'b-', label="Predicted (CCCP Optimized)", linewidth=2)
plt.plot(x,  y, 'k--', label='Original Data (y=5x+1)', linewidth=2)
plt.scatter(x,  y_noisy, color='red', alpha=0.3, label='Noisy Data')
plt.plot(x,  y_svr_pred, 'g-', label='SVR Fit', linewidth=2)
plt.title('Comparison  of CCCP Optimized Model and SVR')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()