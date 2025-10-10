# costes_coloc/costes_algorithm.py
import cupy as cp
import numpy as np
from typing import List, Tuple, Optional

class CostesColocalization:
    '''
    传入参数为两张图片的矩阵。
    调用
    '''
    def __init__(self, channel1, channel2,batch_size):
        """
        初始化 Costes 共定位分析器
        channel1, channel2: numpy arrays (2D)
        """
        # 转换为 CuPy 数组并展平
        self.ch1 = cp.asarray(channel1).flatten()
        self.ch2 = cp.asarray(channel2).flatten()
        self.batch_size = batch_size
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

    def batch_pearson_below_threshold(self, thresholds1: cp.ndarray, thresholds2: cp.ndarray):
        """批量计算多个阈值组合的皮尔逊相关系数"""
        n_thresholds = len(thresholds1)
        results = cp.zeros(n_thresholds, dtype=cp.float32)
        
        for i in range(0, n_thresholds, self.batch_size):
            batch_end = min(i + self.batch_size, n_thresholds)
            batch_thr1 = thresholds1[i:batch_end]
            batch_thr2 = thresholds2[i:batch_end]
            
            # 创建掩码矩阵 [batch_size, n_pixels]
            mask_matrix = (self.ch1[None, :] <= batch_thr1[:, None]) & (self.ch2[None, :] <= batch_thr2[:, None])
            
            # 计算每个阈值组合的相关系数
            batch_results = self._compute_batch_correlations(self.ch1, self.ch2, mask_matrix)
            results[i:batch_end] = batch_results
        
        return results

    def _compute_batch_correlations(self, ch1_data: cp.ndarray, ch2_data: cp.ndarray, mask_matrix: cp.ndarray):
        """计算批次相关系数"""
        n_batch, n_pixels = mask_matrix.shape
        
        # 计算均值
        valid_counts = cp.sum(mask_matrix, axis=1)
        valid_counts = cp.maximum(valid_counts, 1)  # 避免除零
        
        ch1_means = cp.sum(ch1_data[None, :] * mask_matrix, axis=1) / valid_counts
        ch2_means = cp.sum(ch2_data[None, :] * mask_matrix, axis=1) / valid_counts
        
        # 中心化数据
        ch1_centered = ch1_data[None, :] - ch1_means[:, None]
        ch2_centered = ch2_data[None, :] - ch2_means[:, None]
        
        # 应用掩码
        ch1_masked = ch1_centered * mask_matrix
        ch2_masked = ch2_centered * mask_matrix
        
        # 计算协方差和标准差
        covariances = cp.sum(ch1_masked * ch2_masked, axis=1)
        var1 = cp.sum(ch1_masked * ch1_masked, axis=1)
        var2 = cp.sum(ch2_masked * ch2_masked, axis=1)
        
        # 计算相关系数
        denominators = cp.sqrt(var1 * var2)
        correlations = cp.where(denominators > 0, covariances / denominators, 1.0)
        
        # 处理点数太少的情况
        correlations = cp.where(valid_counts < 2, 1.0, correlations)
        correlations = cp.where(cp.isnan(correlations), 1.0, correlations)
        
        correlations = cp.abs(correlations)

        return correlations

    def pearson_below_threshold(self, thr1, thr2):
        """计算低于给定阈值的像素的皮尔逊相关系数（保留原始方法用于兼容）"""
        mask = (self.ch1 <= thr1) & (self.ch2 <= thr2)
        if cp.sum(mask) < 2:
            return 1.0  # 如果点数太少，返回1

        ch1_below = self.ch1[mask]
        ch2_below = self.ch2[mask]

        if len(ch1_below) < 2:
            return 1.0

        try:
            r = cp.corrcoef(ch1_below, ch2_below)[0, 1]
            r = cp.abs(r)
            return float(r) if not cp.isnan(r) else 1.0
        except:
            return 1.0

    def find_costes_thresholds(self):
        """使用 Costes 方法找到最优阈值，支持批量处理"""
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

        # 生成所有阈值组合
        all_thr1 = cp.arange(loop_max, loop_min - 1, -1, dtype=cp.int32)
        all_thr2 = cp.array([int(a * thr1 + b) for thr1 in all_thr1], dtype=cp.int32)

        # 批量计算相关系数
        correlations = self.batch_pearson_below_threshold(all_thr1, all_thr2)
        
        # 找到最小相关系数的索引
        min_idx = cp.argmin(correlations)
        min_r = correlations[min_idx].item()
        best_thr1 = all_thr1[min_idx].item()
        best_thr2 = all_thr2[min_idx].item()

        # 转换为列表用于返回
        thresholds = all_thr1.get().tolist()
        correlation_values = correlations.get().tolist()

        self.best_thr1, self.best_thr2, self.thresholds, self.correlations = best_thr1, best_thr2, thresholds, correlation_values
        return best_thr1, best_thr2, thresholds, correlation_values
    
    def debug_data_types(self):
        """调试数据类型信息"""
        print("=== 数据类型调试信息 ===")
        print(f"self.ch1.dtype: {self.ch1.dtype}")
        print(f"self.ch1.shape: {self.ch1.shape}")
        print(f"self.ch1.size: {self.ch1.size}")
        print(f"self.ch1 memory usage: {self.ch1.nbytes / 1024**2:.2f} MB")
        print(f"self.ch2.dtype: {self.ch2.dtype}")
        print(f"self.ch2.shape: {self.ch2.shape}")
        print(f"self.ch2.size: {self.ch2.size}")
        print(f"self.ch2 memory usage: {self.ch2.nbytes / 1024**2:.2f} MB")
        
        # 检查数值范围
        print(f"self.ch1 range: [{self.ch1_min}, {self.ch1_max}]")
        print(f"self.ch2 range: [{self.ch2_min}, {self.ch2_max}]")
        
        return {
            'ch1_dtype': self.ch1.dtype,
            'ch1_shape': self.ch1.shape,
            'ch1_size': self.ch1.size,
            'ch2_dtype': self.ch2.dtype,
            'ch2_shape': self.ch2.shape,
            'ch2_size': self.ch2.size
        }

    def calculate_metrics(self, thr1, thr2):
        """计算各种共定位指标"""
        # Mander's overlap coefficient
        sum_ch1_sq = cp.sum(self.ch1 ** 2)
        sum_ch2_sq = cp.sum(self.ch2 ** 2)
        sum_product = cp.sum(self.ch1 * self.ch2)
        #self.debug_data_types()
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

