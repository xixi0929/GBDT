import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt


class SimpleGBDTRegressor:
    def __init__(self, n_estimators=50, learning_rate=0.05, max_depth=4):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.f0 = None

    def fit(self, X, y):
        # 1. 初始化 f0: 对于平方损失，初始化为 y 的均值
        self.f0 = np.mean(y)
        f_current = np.full(len(y), self.f0)

        for i in range(self.n_estimators):
            # 2. 计算残差 (Residual) / 负梯度
            # 对于平方损失 L = 1/2 * (y - f)^2, -g = y - f
            residual = y - f_current

            # 3. 训练一棵回归树去拟合这个残差
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, residual)

            # 4. 更新当前的预测值 (加法模型)
            # f_t = f_{t-1} + lr * h_t(x)
            f_current += self.learning_rate * tree.predict(X)

            # 保存这棵树
            self.trees.append(tree)

            print(f"第 {i + 1} 轮迭代完成，当前均方误差: {np.mean((y - f_current) ** 2):.4f}")

    def predict(self, X):
        # 最终预测 = f0 + sum(learning_rate * tree_predict)
        y_pred = np.full(len(X), self.f0)
        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred


# --- 测试代码 ---
if __name__ == "__main__":
    # 创建正弦波数据并加入噪声
    X = np.linspace(0, 10, 100).reshape(-1, 1)
    y = np.sin(X).ravel() + np.random.normal(0, 0.1, 100)

    # 实例化并训练模型
    model = SimpleGBDTRegressor(n_estimators=50, learning_rate=0.1, max_depth=2)
    model.fit(X, y)

    # 预测并绘图
    y_pred = model.predict(X)

    plt.scatter(X, y, label="Actual Data", color='gray', alpha=0.5)
    plt.plot(X, y_pred, label="GBDT Prediction", color='red', linewidth=2)
    plt.title("Simple GBDT Regressor Implementation")
    plt.legend()
    plt.show()