"""分类器的一个“头”：训练均值填补 → 逐特征标准化 → LDA 或线性 SVM。全部只用当前训练部分拟合。"""
import warnings  # 把不收敛警告变成错误
import numpy as np  # 数值计算
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # 收缩 LDA
from sklearn.svm import LinearSVC  # 线性 SVM
from sklearn.exceptions import ConvergenceWarning  # 不收敛警告


class ModelFailure(RuntimeError):
    """训练不足、不收敛、出现非有限值等情况。按协议要停下来报告，不能悄悄跳过。"""


class Head:
    """一个分类头。fit 只接触训练数据；decision 和 distance 只应用已固定的参数。"""

    def __init__(self, family, params, C=None):
        self.family = family  # "LDA" 或 "SVM"
        self.params = params  # 冻结参数
        self.C = C  # SVM 的正则参数；LDA 不用

    def fit(self, X, y):
        q = self.params["quality"]  # 质量与填补规则
        finite = np.isfinite(X)  # 哪些位置有有效值
        cnt = finite.sum(axis=0)  # 每个特征的有效训练样本数
        self.inactive_ = cnt == 0  # 训练里全缺失的特征
        with np.errstate(invalid="ignore"):  # 全缺失列的除法不报警
            self.fill_ = np.where(self.inactive_, 0.0, np.where(finite, X, 0.0).sum(axis=0) / np.maximum(cnt, 1))  # 训练有效值的均值；全缺失填 0
        Xi = np.where(finite, X, self.fill_)  # 用训练均值替代缺失
        self.mean_ = np.where(self.inactive_, 0.0, Xi.mean(axis=0))  # 逐特征均值；全缺失列为 0
        std = Xi.std(axis=0)  # 逐特征总体标准差
        self.scale_ = np.where(self.inactive_ | (std <= q["std_floor"]), 1.0, std)  # 过小或全缺失时尺度取 1
        Z = (Xi - self.mean_) / self.scale_  # 标准化
        if self.family == "LDA":  # 收缩 LDA
            m = self.params["models"]["LDA"]  # LDA 的冻结设置
            self.model_ = LinearDiscriminantAnalysis(solver=m["solver"], shrinkage=m["shrinkage"], priors=m["priors"])  # 按冻结设置创建
            self.model_.fit(Z, y)  # 拟合
        elif self.family == "SVM":  # 线性 SVM
            m = self.params["models"]["SVM"]  # SVM 的冻结设置
            self.model_ = LinearSVC(penalty=m["penalty"], loss=m["loss"], dual=m["dual"], C=self.C,
                                    class_weight=m["class_weight"], tol=m["tol"], max_iter=m["max_iter"],
                                    random_state=m["random_state"])  # 按冻结设置创建
            with warnings.catch_warnings():  # 把不收敛当成失败
                warnings.simplefilter("error", ConvergenceWarning)  # 警告升级为异常
                try:
                    self.model_.fit(Z, y)  # 拟合
                except ConvergenceWarning as exc:  # 没有收敛
                    raise ModelFailure("线性 SVM 未收敛") from exc  # 停下报告
        else:  # 不认识的分类器
            raise ModelFailure("未知分类器家族：" + str(self.family))  # 停止
        if list(self.model_.classes_) != [0, 1]:  # 类别顺序必须是 静息 0、心算 1
            raise ModelFailure("类别映射不是 [0,1]")  # 停止
        self.w_ = np.asarray(self.model_.coef_, dtype=np.float64).reshape(-1)  # 标准化空间里的权重
        self.b_ = float(np.asarray(self.model_.intercept_).reshape(-1)[0])  # 偏置
        self.norm_ = float(np.linalg.norm(self.w_))  # 权重范数
        if not (np.isfinite(self.w_).all() and np.isfinite(self.b_)):  # 出现非有限的模型参数
            raise ModelFailure("模型参数非有限")  # 停止
        return self  # 返回自身，便于链式调用

    def transform(self, X):
        """用训练时固定的均值和尺度处理新数据。"""
        Xi = np.where(np.isfinite(X), X, self.fill_)  # 缺失处填训练均值
        return (Xi - self.mean_) / self.scale_  # 标准化

    def decision(self, X):
        """原始决策值 f = w·z + b；大于 0 判为心算。"""
        f = self.transform(X) @ self.w_ + self.b_  # 线性决策值
        if not np.isfinite(f).all():  # 出现非有限分数
            raise ModelFailure("决策值非有限")  # 停止
        return f  # 返回决策值

    def distance(self, X):
        """标准化空间里到分界面的有符号距离 d = f / ||w||，决策层融合用。"""
        if self.norm_ <= self.params["fusion"]["DEC_min_norm"]:  # 权重范数过小
            raise ModelFailure("决策头权重范数过小")  # 停止
        return self.decision(X) / self.norm_  # 返回有符号距离

    def export(self):
        """导出模型参数，写进输出文件。"""
        return {"family": self.family, "C": self.C, "weights": self.w_.tolist(), "bias": self.b_, "weight_norm": self.norm_,
                "fill": self.fill_.tolist(), "mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
                "inactive_features": int(self.inactive_.sum()),  # 训练里全缺失的特征个数
                "inactive_feature_indices": np.flatnonzero(self.inactive_).tolist(),  # 这些特征在该头输入中的列号（从 0 计数）
                "intercept_regularized": self.family == "SVM"}  # LinearSVC 默认对偏置项也做正则化；LDA 不涉及
