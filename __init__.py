# costes_coloc/__init__.py
from .costes_algorithm import CostesColocalization
from .frame_processor import process_video_colocalization_numpy, process_frame
from .analyzer import analyze_video_colocalization_numpy
from .utils import set_gpu_device, validate_input_arrays

__version__ = "1.0.0"
__author__ = "Zhao Lianghao"
__description__ = "GPU-accelerated Costes colocalization analysis for fluorescence microscopy images"

# 默认设置GPU 0
from .utils import set_gpu_device
set_gpu_device(0)