# base/logger.py
# 导入日志库
import logging
# 导入路径操作库
import os
# 导入系统标准流库
import sys
# 导入配置类
from base.config import Config


def setup_logging(log_file=Config().LOG_FILE):
    # 创建日志目录
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    # 获取日志器
    logger = logging.getLogger("EduRAG")
    # 设置日志级别
    logger.setLevel(logging.INFO)
    # 避免重复添加处理器
    if not logger.handlers:
        # 日志格式
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # 创建文件处理器
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        # 设置文件处理器级别
        file_handler.setLevel(logging.INFO)
        # 为文件处理器设置格式
        file_handler.setFormatter(formatter)
        # 添加文件处理器
        logger.addHandler(file_handler)

        # 普通日志（DEBUG/INFO/WARNING）输出到 stdout，终端显示为正常颜色
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        # 只保留 ERROR 以下的日志，ERROR 及以上交给 error_handler
        console_handler.addFilter(lambda record: record.levelno < logging.ERROR)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # 报错日志（ERROR/CRITICAL）输出到 stderr，终端显示为红色
        error_handler = logging.StreamHandler(sys.stderr)
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        logger.addHandler(error_handler)
    # 返回日志器
    return logger

# 初始化日志器
logger = setup_logging()
