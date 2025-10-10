# costes_coloc/costes_algorithm.py
import cupy as cp

class CostesColocalization:
    '''
    传入参数为两张图片的矩阵。
    调用
    '''
    def __init__(self, channel1, channel2):
        """
        初始化 Costes 共定位分析器
        channel1, channel2: numpy arrays (2D)
        """
        # 转换为 CuPy 数组并展平
        self.ch1 = cp.asarray(channel1).flatten()
        self.ch2 = cp.asarray(channel2).flatten()

        # 移除零值像素（可选）
        non_zero_mask = (self.ch1 > 0) | (self.ch2 > 0)
        self.ch1 = self.ch1[non_zero_mask]
        self.ch2 = self.ch2[non_zero_mask]

        self.ch1_min = int(cp.min(self.ch1).item())
        self.ch1_max = int(cp.max(self.ch1).item())
        self.ch2_min = int(cp.min(self.ch2).item())
        self.ch2_max = int(cp.max(self.ch2).item())

    def linear_regression(self, ch1_data=None, ch2_data=None):
        """计算线性回归参数 y = a*x + b"""
        if ch1_data is None:
            ch1_data, ch2_data = self.ch1, self.ch2

        # 使用最小二乘法计算回归系数
        A = cp.vstack([ch1_data, cp.ones(len(ch1_data))]).T
        a, b = cp.linalg.lstsq(A, ch2_data, rcond=None)[0]
        return float(a), float(b)

    def pearson_below_threshold(self, thr1, thr2):
        """计算低于给定阈值的像素的皮尔逊相关系数"""
        mask = (self.ch1 <= thr1) & (self.ch2 <= thr2)
        if cp.sum(mask) < 2:
            return 1.0  # 如果点数太少，返回1

        ch1_below = self.ch1[mask]
        ch2_below = self.ch2[mask]

        if len(ch1_below) < 2:
            return 1.0

        try:
            r = cp.corrcoef(ch1_below, ch2_below)[0, 1]
            return float(r) if not cp.isnan(r) else 1.0
        except:
            return 1.0

    def find_costes_thresholds(self):
        """使用 Costes 方法找到最优阈值"""
        # 第一步：全局线性回归
        a, b = self.linear_regression()

        # 确定搜索范围
        if a != 0:
            loop_min = max(self.ch1_min, int((self.ch2_min - b) / a))
            loop_max = min(self.ch1_max, int((self.ch2_max - b) / a))
        else:
            loop_min, loop_max = self.ch1_min, self.ch1_max

        loop_min = max(int(loop_min), self.ch1_min)
        loop_max = min(int(loop_max), self.ch1_max)

        if loop_min >= loop_max:
            loop_min, loop_max = self.ch1_min, self.ch1_max

        # 在搜索范围内寻找使皮尔逊系数最小的阈值
        min_r = float('inf')
        best_thr1 = self.ch1_max
        best_thr2 = self.ch2_max

        # 存储结果用于绘图
        thresholds = []
        correlations = []

        for thr1 in range(loop_max, loop_min - 1, -1):
            thr2 = int(a * thr1 + b)
            r = self.pearson_below_threshold(thr1, thr2)

            thresholds.append(thr1)
            correlations.append(r)

            if r < min_r:
                min_r = r
                best_thr1 = thr1
                best_thr2 = thr2
        self.best_thr1, self.best_thr2, self.thresholds, self.correlations = best_thr1, best_thr2, thresholds, correlations
        return best_thr1, best_thr2, thresholds, correlations

    def calculate_metrics(self, thr1, thr2):
        """计算各种共定位指标"""
        # Mander's overlap coefficient
        sum_ch1_sq = cp.sum(self.ch1 ** 2)
        sum_ch2_sq = cp.sum(self.ch2 ** 2)
        sum_product = cp.sum(self.ch1 * self.ch2)

        if sum_ch1_sq > 0 and sum_ch2_sq > 0:
            overlap_coeff = (sum_product / cp.sqrt(sum_ch1_sq * sum_ch2_sq)).item()
        else:
            overlap_coeff = 0.0

        # Pearson correlation above thresholds
        mask_above = (self.ch1 > thr1) & (self.ch2 > thr2)
        if cp.sum(mask_above) > 1:
            r_above = cp.corrcoef(self.ch1[mask_above], self.ch2[mask_above])[0, 1].item()
        else:
            r_above = 0.0

        # M1 and M2 coefficients
        sum_ch1 = cp.sum(self.ch1)
        sum_ch2 = cp.sum(self.ch2)
        sum_ch1_above = cp.sum(self.ch1[mask_above])
        sum_ch2_above = cp.sum(self.ch2[mask_above])

        m1 = (sum_ch1_above / sum_ch1).item() if sum_ch1 > 0 else 0.0
        m2 = (sum_ch2_above / sum_ch2).item() if sum_ch2 > 0 else 0.0

        return {
            'overlap_coefficient': overlap_coeff,
            'pearson_above': r_above,
            'pearson_below': self.pearson_below_threshold(thr1, thr2),
            'M1': m1,
            'M2': m2
        }