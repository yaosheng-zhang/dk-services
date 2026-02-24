# utils/logger.py
"""
集中式日志管理模块

功能:
- 控制台彩色输出
- 文件按天轮转，保留30天
- 请求追踪: trace_id 贯穿 MQTT 消息完整处理链路
- 操作耗时计量
- 格式: [时间] [级别] [模块名] [trace_id] 消息
"""

import logging
import logging.handlers
import os
import time
import uuid
import threading
from contextlib import contextmanager

# 线程级 trace_id 存储
_trace_context = threading.local()


def generate_trace_id() -> str:
    """生成短格式 trace_id"""
    return uuid.uuid4().hex[:12]


def get_trace_id() -> str:
    """获取当前线程的 trace_id"""
    return getattr(_trace_context, 'trace_id', '-')


def set_trace_id(trace_id: str):
    """设置当前线程的 trace_id"""
    _trace_context.trace_id = trace_id


def clear_trace_id():
    """清除当前线程的 trace_id"""
    _trace_context.trace_id = '-'


class TraceIdFilter(logging.Filter):
    """自动注入 trace_id 到每条日志记录"""
    def filter(self, record):
        record.trace_id = get_trace_id()
        return True


class ColorFormatter(logging.Formatter):
    """控制台彩色格式化器"""
    COLORS = {
        'DEBUG':    '\033[36m',     # 青色
        'INFO':     '\033[32m',     # 绿色
        'WARNING':  '\033[33m',     # 黄色
        'ERROR':    '\033[31m',     # 红色
        'CRITICAL': '\033[1;31m',   # 加粗红色
    }
    RESET = '\033[0m'

    def format(self, record):
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname_colored = f"{color}{record.levelname:<8}{self.RESET}"
        return super().format(record)


@contextmanager
def log_duration(logger, operation: str, level=logging.INFO):
    """
    操作耗时计量上下文管理器

    用法:
        with log_duration(logger, "调用 SAM3 API"):
            result = requests.post(...)
    """
    start = time.time()
    logger.log(level, f"{operation} - 开始")
    try:
        yield
    except Exception:
        elapsed = time.time() - start
        logger.error(f"{operation} - 失败 ({elapsed:.2f}s)")
        raise
    else:
        elapsed = time.time() - start
        logger.log(level, f"{operation} - 完成 ({elapsed:.2f}s)")


def setup_logging(level: str = "INFO", log_dir: str = "./logs"):
    """
    初始化日志系统

    Args:
        level: 全局日志级别 (DEBUG, INFO, WARNING, ERROR)
        log_dir: 日志文件目录
    """
    os.makedirs(log_dir, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # 清除已有 handler，防止重复
    root_logger.handlers.clear()

    trace_filter = TraceIdFilter()

    # 控制台 handler（彩色）
    console_fmt = ColorFormatter(
        fmt='%(asctime)s %(levelname_colored)s [%(name)-18s] [%(trace_id)s] %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_fmt)
    console_handler.addFilter(trace_filter)
    root_logger.addHandler(console_handler)

    # 文件 handler（按天轮转）
    file_fmt = logging.Formatter(
        fmt='%(asctime)s [%(levelname)-8s] [%(name)s] [%(trace_id)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler = logging.handlers.TimedRotatingFileHandler(
        filename=os.path.join(log_dir, 'mqtt-services.log'),
        when='midnight',
        interval=1,
        backupCount=30,
        encoding='utf-8'
    )
    file_handler.setFormatter(file_fmt)
    file_handler.addFilter(trace_filter)
    root_logger.addHandler(file_handler)

    # 抑制第三方库噪音日志
    logging.getLogger('paho.mqtt').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('watchdog').setLevel(logging.WARNING)

    root_logger.info(f"日志系统初始化完成 (level={level}, dir={log_dir})")


def get_logger(name: str) -> logging.Logger:
    """获取命名 logger"""
    return logging.getLogger(name)
