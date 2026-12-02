"""逐行标准化（DL-01 v1.1 第 3.2 节与 R2）：统计量只从当前训练部分的有效值拟合；训练中零有效值的行记为 inactive，始终置 0。"""
import numpy as np  # 数值计算

STD_FLOOR = 1e-6  # 标准差下限（与物理质量门分开，不改变接受集合）


class RowStandardizer:
    """对 (试验, 行, 时间) 的输入逐行标准化。valid 为 (试验, 行) 的有效性。"""

    def fit(self, X, valid):
        """只用传入的（训练部分、被接受的）试验和有效行拟合。"""
        n_rows = X.shape[1]  # 行数
        self.mean_ = np.zeros(n_rows); self.scale_ = np.ones(n_rows)  # 默认：均值 0、尺度 1
        self.count_ = np.zeros(n_rows, dtype=np.int64)  # 有效值个数
        self.inactive_ = np.zeros(n_rows, dtype=bool); self.floor_hit_ = np.zeros(n_rows, dtype=bool)  # 标记
        for r in range(n_rows):  # 逐行
            sel = valid[:, r]  # 该行有效的试验
            if not sel.any():  # 训练部分中没有任何有效值
                self.inactive_[r] = True  # 记为 inactive（均值 0、尺度 1，始终置 0）
                continue  # 下一行
            v = X[sel, r, :]  # 有效值
            if not np.isfinite(v).all():  # 有效值出现非有限
                raise RuntimeError("标准化拟合时有效值出现非有限值，已停止")  # 停止
            self.count_[r] = v.size  # 计数
            self.mean_[r] = float(v.mean())  # 均值
            sd = float(v.std())  # 总体标准差（ddof=0）
            self.floor_hit_[r] = sd <= STD_FLOOR  # 是否触及下限
            self.scale_[r] = max(sd, STD_FLOOR)  # 尺度
        return self  # 返回自身

    def transform(self, X, valid):
        """标准化；无效位置与 inactive 行按掩码直接赋 0，不参与算术，输出保证有限。"""
        keep = valid & ~self.inactive_[None, :]  # 参与计算的（试验，行）
        out = np.zeros(X.shape, dtype=np.float64)  # 先全部置 0
        t, r = np.nonzero(keep)  # 位置
        vals = X[t, r, :]  # 取值
        if not np.isfinite(vals).all():  # 有效值出现非有限
            raise RuntimeError("标准化时有效值出现非有限值，已停止")  # 停止
        out[t, r, :] = (vals - self.mean_[r][:, None]) / self.scale_[r][:, None]  # 标准化
        return out  # 返回

    def record(self):
        """保存的记录：每一行的有效值计数、inactive、是否触及下限、均值与尺度。"""
        return {"count": self.count_.tolist(), "inactive": self.inactive_.tolist(), "floor_hit": self.floor_hit_.tolist(),
                "mean": self.mean_.tolist(), "scale": self.scale_.tolist()}  # 返回
