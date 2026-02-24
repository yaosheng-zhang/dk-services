import psutil
import subprocess
from utils.logger import get_logger

logger = get_logger('SystemMonitor')


class SystemMonitor:
    """系统资源监控类"""

    @staticmethod
    def get_cpu_usage():
        try:
            cpu_percent = psutil.cpu_percent(interval=0.5) / 100.0
            return round(cpu_percent, 3)
        except Exception as e:
            logger.debug(f"获取CPU使用率失败: {e}")
            return 0.0

    @staticmethod
    def get_memory_usage():
        try:
            mem = psutil.virtual_memory()
            return round(mem.percent / 100.0, 3)
        except Exception as e:
            logger.debug(f"获取内存使用率失败: {e}")
            return 0.0

    @staticmethod
    def get_gpu_usage():
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                line = result.stdout.strip().split('\n')[0]
                used, total = [float(x.strip()) for x in line.split(',')]
                if total > 0:
                    return round(used / total, 3)
            return 0.0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return 0.0
        except Exception as e:
            logger.debug(f"获取GPU使用率失败: {e}")
            return 0.0

    @staticmethod
    def get_system_status():
        return {
            "cpu_usage": SystemMonitor.get_cpu_usage(),
            "memory_usage": SystemMonitor.get_memory_usage(),
            "gpu_usage": SystemMonitor.get_gpu_usage()
        }
