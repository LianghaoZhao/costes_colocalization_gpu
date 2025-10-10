# costes_coloc/frame_processor.py
from costes_algorithm import CostesColocalization


def process_frame(frame_data):
    """处理单个帧的函数"""
    frame_idx, ch1_frame, ch2_frame,batch_size = frame_data

    try:
        # 创建 Costes 分析器
        costes = CostesColocalization(ch1_frame, ch2_frame,batch_size)

        # 计算阈值
        thr1, thr2, thresholds, correlations = costes.find_costes_thresholds()

        # 计算指标
        metrics = costes.calculate_metrics(thr1, thr2)

        # 创建掩码图像（可选）
        mask = (ch1_frame > thr1) & (ch2_frame > thr2)

        return {
            'frame': frame_idx,
            'threshold_ch1': thr1,
            'threshold_ch2': thr2,
            'metrics': metrics,
            'mask': mask,
            'correlations': (thresholds, correlations)  # 保存相关系数曲线数据
        }
    except Exception as e:
        print(f"Error processing frame {frame_idx}: {e}")
        return {
            'frame': frame_idx,
            'threshold_ch1': 0,
            'threshold_ch2': 0,
            'metrics': {},
            'mask': None,
            'correlations': None,
            'error': str(e)
        }


def process_video_colocalization_numpy(ch1_array, ch2_array, max_frames=None, num_threads=4,batch_size=150):
    """
    处理双通道视频的共定位分析（使用 numpy 数组）

    Parameters:
    ch1_array: numpy array of shape (frames, height, width) - 通道1
    ch2_array: numpy array of shape (frames, height, width) - 通道2
    max_frames: 最大处理帧数（None表示处理所有帧）
    num_threads: 线程数
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm

    # 检查输入数组
    if ch1_array.shape != ch2_array.shape:
        raise ValueError("两个通道的数组形状必须相同")

    frames, height, width = ch1_array.shape

    if max_frames:
        frames = min(frames, max_frames)

    print(f"视频信息: {frames} 帧, 形状: {height}x{width}")

    # 准备帧数据
    frame_data_list = []
    for i in range(frames):
        ch1_frame = ch1_array[i]  # 形状: (height, width)
        ch2_frame = ch2_array[i]  # 形状: (height, width)
        frame_data_list.append((i, ch1_frame, ch2_frame,batch_size))

    # 多线程处理
    results = []
    print("设定的进程数目为", num_threads)
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # 提交任务
        future_to_frame = {
            executor.submit(process_frame, frame_data): frame_data[0]
            for frame_data in frame_data_list
        }

        # 收集结果
        for future in tqdm(as_completed(future_to_frame),
                           total=len(frame_data_list),
                           desc="Processing frames"):
            result = future.result()
            results.append(result)

    # 按帧排序结果
    results.sort(key=lambda x: x['frame'])

    return results