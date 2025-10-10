# costes_coloc/analyzer.py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from frame_processor import process_video_colocalization_numpy


def analyze_video_colocalization_numpy(ch1_array, ch2_array, max_frames=None, num_threads=4, plot_results_path=None, batch_size=150, correlation_frames="0"):
    """
    主函数：分析双通道视频共定位（使用 numpy 数组）
    
    Parameters:
    - correlation_frames: 字符串，指定要显示相关系数曲线的帧，支持Python列表和切片语法（如 "0", "0,1,2", "0:5", "::2"）
    """
    print("开始处理双通道视频共定位分析...")

    # 处理视频
    results = process_video_colocalization_numpy(
        ch1_array,
        ch2_array,
        max_frames=max_frames,
        num_threads=num_threads,
        batch_size=batch_size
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
    if plot_results_path is not None and len(frame_numbers) > 0:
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
        plt.savefig(plot_results_path)
        if correlation_frames is not None:
            # 显示指定帧的相关系数曲线
            if correlations_data and len(correlations_data) > 0:
                # 解析帧索引字符串
                selected_frames = parse_frame_indices(correlation_frames, len(correlations_data))
                
                if selected_frames:
                    display_correlation_curves(correlations_data, selected_frames, frame_numbers)

    return df_results, results


def parse_frame_indices(frame_str, total_frames):
    """
    解析帧索引字符串，支持Python列表和切片语法（无方括号）
    
    Parameters:
    - frame_str: 字符串，如 "0", "0,1,2", "0:5", "0:10:2", "::2" 等
    - total_frames: 总帧数，用于边界检查
    
    Returns:
    - selected_frames: 解析后的帧索引列表
    """
    try:
        frame_str = frame_str.strip()
        
        # 检查是否是切片语法（包含冒号）
        if ':' in frame_str:
            # 解析切片语法
            parts = frame_str.split(':')
            if len(parts) == 2:
                start = int(parts[0]) if parts[0] != '' else None
                stop = int(parts[1]) if parts[1] != '' else None
                step = None
            elif len(parts) == 3:
                start = int(parts[0]) if parts[0] != '' else None
                stop = int(parts[1]) if parts[1] != '' else None
                step = int(parts[2]) if parts[2] != '' else None
            else:
                raise ValueError(f"无效的切片格式: {frame_str}")
            
            # 创建切片对象
            slice_obj = slice(start, stop, step)
            selected_frames = list(range(total_frames))[slice_obj]
        else:
            # 解析列表语法（逗号分隔）
            if ',' in frame_str:
                # 多个数字，逗号分隔
                frame_indices = [int(x.strip()) for x in frame_str.split(',')]
            else:
                # 单个数字
                frame_indices = [int(frame_str)]
            
            selected_frames = frame_indices
        
        # 过滤有效的帧索引（在范围内且不重复）
        valid_frames = []
        for frame_idx in selected_frames:
            if 0 <= frame_idx < total_frames and frame_idx not in valid_frames:
                valid_frames.append(frame_idx)
        
        return sorted(valid_frames)
    
    except Exception as e:
        print(f"解析帧索引字符串时出错: {e}")
        print(f"使用默认值: [0]")
        return [0]


def display_correlation_curves(correlations_data, selected_frames, frame_numbers):
    """
    显示指定帧的相关系数曲线
    
    Parameters:
    - correlations_data: 相关系数数据
    - selected_frames: 要显示的帧索引列表
    - frame_numbers: 帧号列表
    """
    if not selected_frames:
        return
    
    # 计算子图布局（最多显示30帧，合理分行）
    n_frames = len(selected_frames)
    max_cols = 3  # 最多3列
    n_cols = min(max_cols, n_frames)
    n_rows = (n_frames + n_cols - 1) // n_cols  # 向上取整
    
    if n_frames == 1:
        # 单个图
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        axes = [ax]
    else:
        # 多个子图
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        if n_frames == 1:
            axes = [axes]
        elif n_rows == 1 and n_cols > 1:
            axes = axes if n_cols > 1 else [axes]
        elif n_rows > 1 and n_cols == 1:
            axes = [axes] if n_rows == 1 else axes.flatten()
        else:
            axes = axes.flatten() if n_rows > 1 or n_cols > 1 else [axes]
    
    # 绘制每个选定帧的相关系数曲线
    for i, frame_idx in enumerate(selected_frames):
        if i < len(axes):  # 防止索引越界
            ax = axes[i]
            
            if frame_idx < len(correlations_data) and correlations_data[frame_idx]:
                thresholds, correlations = correlations_data[frame_idx]
                if len(thresholds) > 0:
                    ax.plot(thresholds, correlations, 'b-', linewidth=2)
                    ax.set_xlabel('Channel 1 Threshold')
                    ax.set_ylabel('Pearson Correlation')
                    ax.set_title(f'Frame {frame_numbers[frame_idx] if frame_idx < len(frame_numbers) else frame_idx}')
                    ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, f'No data\nFrame {frame_numbers[frame_idx]}', 
                           horizontalalignment='center', verticalalignment='center',
                           transform=ax.transAxes, fontsize=12)
                    ax.set_title(f'Frame {frame_numbers[frame_idx] if frame_idx < len(frame_numbers) else frame_idx}')
            else:
                ax.text(0.5, 0.5, f'No data\nFrame {frame_numbers[frame_idx]}', 
                       horizontalalignment='center', verticalalignment='center',
                       transform=ax.transAxes, fontsize=12)
                ax.set_title(f'Frame {frame_numbers[frame_idx] if frame_idx < len(frame_numbers) else frame_idx}')
    
    # 隐藏多余的子图
    for i in range(n_frames, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()