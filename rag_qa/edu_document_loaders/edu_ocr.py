import ctypes
import os
import platform
from typing import TYPE_CHECKING

'''
paddleocr：解析图片中的文字，也可以进行表格识别
rapidocr_paddle 和 rapidocr_onnxruntime 两种导入方式
主要区别在于它们所使用的推理引擎和硬件支持
选择哪种方式最合适取决于你的硬件环境和性能需求。
当你有 GPU 且追求速度时：使用 rapidocr_paddle。PaddlePaddle 原生支持在 GPU 上推理 PaddleOCR 模型，速度更快。
当只有 CPU 且需要高效推理时：使用 rapidocr_onnxruntime。它在 CPU 上进行了优化，资源占用较低.
'''


def preload_msvc_runtime():
    """在 Windows 上预加载 System32 中较新的 MSVC 运行库。

    Anaconda 根目录自带的 msvcp140.dll / vcruntime140.dll 版本较旧(14.27)，
    会遮蔽 System32 中较新的版本(14.4x)，导致 onnxruntime(用 VS2022 编译)
    加载时 DLL 初始化失败(WinError 1114)。导入 OCR 引擎前先显式加载新版本即可解决。
    """
    if platform.system() != "Windows":
        return
    system_root = os.environ.get("SystemRoot") or r"C:\Windows"
    system32 = os.path.join(system_root, "System32")
    for dll in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                "vcruntime140.dll", "vcruntime140_1.dll"):
        try:
            ctypes.CDLL(os.path.join(system32, dll))
        except OSError:
            pass


def get_ocr(use_cuda: bool = True) -> "RapidOCR":
    preload_msvc_runtime()
    try:
        from rapidocr_paddle import RapidOCR
        '''
        det_use_cuda=True：启用检测模型的GPU加速。cls_use_cuda=True：启用分类模型的GPU加速。rec_use_cuda=True：启用识别模型的GPU加速。
        '''
        ocr = RapidOCR(det_use_cuda=use_cuda, cls_use_cuda=use_cuda, rec_use_cuda=use_cuda)
    except ImportError:
        #
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    return ocr
