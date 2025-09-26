# costes_coloc/utils.py
import os


def set_gpu_device(device_id=0):
    """设置使用的GPU设备"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)


def validate_input_arrays(ch1_array, ch2_array):
    """验证输入数组的有效性"""
    if ch1_array.shape != ch2_array.shape:
        raise ValueError(f"两个通道的数组形状必须相同: {ch1_array.shape} vs {ch2_array.shape}")

    if len(ch1_array.shape) != 3:
        raise ValueError(f"输入数组必须是3维 (frames, height, width): {ch1_array.shape}")

    return True