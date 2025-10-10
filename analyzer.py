# costes_coloc/analyzer.py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from frame_processor import process_video_colocalization_numpy


def analyze_video_colocalization_numpy(ch1_array, ch2_array, max_frames=None, num_threads=4, plot_results=True,batch_size = 150):
    """
    主函数：分析双通道视频共定位（使用 numpy 数组）
    """
    print("开始处理双通道视频共定位分析...")

    # 处理视频
    results = process_video_colocalization_numpy(
        ch1_array,
        ch2_array,
        max_frames=max_frames,
        num_threads=num_threads,
        batch_size = batch_size
    )

    # 整理结果
    frame_numbers = []
    thresholds_ch1 = []
    thresholds_ch2 = []
    metrics_data = []
    correlations_data = []

    for result in results:
        if 'error' not in result:
            frame_numbers.append(result['frame'])
            thresholds_ch1.append(result['threshold_ch1'])
            thresholds_ch2.append(result['threshold_ch2'])
            metrics_data.append(result['metrics'])
            correlations_data.append(result['correlations'])

    # 创建 DataFrame
    df_results = pd.DataFrame({
        'frame': frame_numbers,
        'threshold_ch1': thresholds_ch1,
        'threshold_ch2': thresholds_ch2
    })

    # 添加指标列
    metric_names = ['overlap_coefficient', 'pearson_above', 'pearson_below', 'M1', 'M2']
    for metric_name in metric_names:
        df_results[metric_name] = [metrics.get(metric_name, 0) for metrics in metrics_data]

    # 显示结果统计
    print("\n=== 共定位分析结果统计 ===")
    print(f"处理帧数: {len(frame_numbers)}")
    print(f"平均阈值 - 通道1: {np.mean(thresholds_ch1):.2f}")
    print(f"平均阈值 - 通道2: {np.mean(thresholds_ch2):.2f}")
    print(f"平均重叠系数: {df_results['overlap_coefficient'].mean():.3f}")
    print(f"平均M1系数: {df_results['M1'].mean():.3f}")
    print(f"平均M2系数: {df_results['M2'].mean():.3f}")

    # 可视化结果
    if plot_results and len(frame_numbers) > 0:
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 阈值变化
        axes[0, 0].plot(frame_numbers, thresholds_ch1, 'b-', label='Channel 1', alpha=0.7)
        axes[0, 0].plot(frame_numbers, thresholds_ch2, 'r-', label='Channel 2', alpha=0.7)
        axes[0, 0].set_xlabel('Frame')
        axes[0, 0].set_ylabel('Threshold')
        axes[0, 0].set_title('Costes Thresholds Over Time')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 相关系数（高于阈值）
        axes[0, 1].plot(frame_numbers, df_results['pearson_above'], 'g-', alpha=0.7)
        axes[0, 1].set_xlabel('Frame')
        axes[0, 1].set_ylabel('Pearson Correlation')
        axes[0, 1].set_title('Pearson Correlation Above Threshold')
        axes[0, 1].grid(True, alpha=0.3)

        # 相关系数（低于阈值）
        axes[0, 2].plot(frame_numbers, df_results['pearson_below'], 'orange', alpha=0.7)
        axes[0, 2].set_xlabel('Frame')
        axes[0, 2].set_ylabel('Pearson Correlation')
        axes[0, 2].set_title('Pearson Correlation Below Threshold')
        axes[0, 2].grid(True, alpha=0.3)

        # M1/M2系数
        axes[1, 0].plot(frame_numbers, df_results['M1'], 'purple', label='M1', alpha=0.7)
        axes[1, 0].plot(frame_numbers, df_results['M2'], 'brown', label='M2', alpha=0.7)
        axes[1, 0].set_xlabel('Frame')
        axes[1, 0].set_ylabel('Coefficient')
        axes[1, 0].set_title('Mander\'s Coefficients Over Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 重叠系数
        axes[1, 1].plot(frame_numbers, df_results['overlap_coefficient'], 'm-', alpha=0.7)
        axes[1, 1].set_xlabel('Frame')
        axes[1, 1].set_ylabel('Overlap Coefficient')
        axes[1, 1].set_title('Overlap Coefficient Over Time')
        axes[1, 1].grid(True, alpha=0.3)

        # 相关系数变化范围
        axes[1, 2].hist(df_results['pearson_above'], bins=20, alpha=0.7, label='Above Threshold', color='green')
        axes[1, 2].hist(df_results['pearson_below'], bins=20, alpha=0.7, label='Below Threshold', color='orange')
        axes[1, 2].set_xlabel('Pearson Correlation')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].set_title('Correlation Distribution')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        # 显示第一帧的相关系数曲线（如果可用）
        if correlations_data and correlations_data[0]:
            thresholds, correlations = correlations_data[0]
            if len(thresholds) > 0:
                plt.figure(figsize=(10, 6))
                plt.plot(thresholds, correlations, 'b-', linewidth=2)
                plt.xlabel('Channel 1 Threshold')
                plt.ylabel('Pearson Correlation (Below Threshold)')
                plt.title('Costes Algorithm - Correlation vs Threshold (Frame 0)')
                plt.grid(True, alpha=0.3)
                plt.show()

    return df_results, results