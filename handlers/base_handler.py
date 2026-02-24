# handlers/base_handler.py
"""
Handler 基类 - 纯 API 模式，支持独立配置
"""
from abc import ABC, abstractmethod
import inspect
import os
import time
import yaml
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from utils.oss_uploader import OSSUploader

from utils.logger import get_logger


class MessageHandler(ABC):
    """
    Handler 基类，支持元数据驱动的插件化架构

    元数据 (meta) 来自 handler.yaml，包含:
    - service_id: 服务配置路径标识
    - service_name: 显示名称
    - subscribe_suffix: 订阅主题后缀
    - publish_suffix: 发布主题后缀
    - enabled: 是否启用
    """

    _meta: dict = None

    def __init__(self, config, meta: dict = None):
        """
        初始化 Handler

        Args:
            config: 全局配置对象
            meta: handler.yaml 中的元数据
        """
        self.config = config
        self._meta = meta or {}

        # 日志
        self.logger = get_logger(self.service_name)

        # 加载 handler 自己的 config.yaml
        self._handler_config = self._load_handler_config()

        # 任务统计
        self._last_success_time = time.time()
        self._total_tasks = 0
        self._failed_tasks = 0
        self._task_start_time = None

    def _load_handler_config(self) -> dict:
        """加载当前 handler 目录下的 config.yaml"""
        handler_dir = os.path.dirname(inspect.getfile(type(self)))
        config_path = os.path.join(handler_dir, 'config.yaml')
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    return yaml.safe_load(f) or {}
            except Exception as e:
                self.logger.warning(f"加载 handler config.yaml 失败: {e}")
        return {}

    # ==================== 元数据驱动的属性 ====================

    @property
    def service_id(self) -> str:
        """服务配置路径标识，如 'label_service'"""
        return self._meta.get('service_id', '')

    @property
    def service_name(self) -> str:
        """服务显示名称"""
        return self._meta.get('service_name', self.__class__.__name__)

    @property
    def subscribe_suffix(self) -> str:
        """订阅主题后缀"""
        return self._meta.get('subscribe_suffix', '')

    @property
    def publish_suffix(self) -> str:
        """发布主题后缀"""
        return self._meta.get('publish_suffix', '')

    @property
    def subscribe_topic(self) -> str:
        """自动构建订阅主题"""
        if not self._meta:
            raise NotImplementedError("subscribe_topic must be implemented when meta is not provided")
        prefix = self.config.get('mqtt.topic_prefix', '/ai/sam3')
        dev_id = self.config.get_required('mqtt.dev_id')
        suffix = self.subscribe_suffix
        return f"{prefix}/{dev_id}{suffix}"

    def get_response_topic(self, dev_id: str) -> str:
        """自动构建响应主题"""
        prefix = self.config.get('mqtt.topic_prefix', '/ai/sam3')
        suffix = self.publish_suffix
        return f"{prefix}/{dev_id}{suffix}"

    def get_name(self) -> str:
        """返回服务显示名称"""
        return self.service_name

    # ==================== 配置访问方法 ====================

    def get_service_config(self, key: str, default=None):
        """
        获取当前服务的配置（从 handler 自己的 config.yaml 读取）

        Args:
            key: 配置键，如 'inference.threshold' 或 'api.host'
            default: 默认值
        """
        keys = key.split('.')
        value = self._handler_config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value if value is not self._handler_config else default

    def get_oss_config(self, key: str) -> str:
        """
        获取 OSS 配置（从 handler 自己的 config.yaml 读取）

        Args:
            key: 配置项名称，如 'access_key_id', 'endpoint' 等
        """
        oss_config = self._handler_config.get('oss', {})
        return oss_config.get(key, '')

    def create_oss_uploader(self) -> 'OSSUploader':
        """创建当前服务的 OSS 上传器"""
        from utils.oss_uploader import OSSUploader
        return OSSUploader(
            access_key_id=self.get_oss_config('access_key_id'),
            access_key_secret=self.get_oss_config('access_key_secret'),
            endpoint=self.get_oss_config('endpoint'),
            bucket_name=self.get_oss_config('bucket_name')
        )

    # ==================== 抽象方法 ====================

    @abstractmethod
    def on_message(self, dev_id, data, publish): pass

    def check_api_ready(self) -> tuple:
        """
        启动时检查后端 API 服务是否可用。
        返回 (is_ready: bool, message: str)
        子类应重写此方法以检查自己的 API 依赖。
        """
        return True, "无 API 依赖"

    def health_check(self):
        """健康检查方法"""
        now = time.time()
        time_since_last_success = now - self._last_success_time
        task_in_progress = self._task_start_time is not None
        task_duration = now - self._task_start_time if task_in_progress else 0

        if self._total_tasks == 0:
            status = "healthy"
            message = "服务就绪，未处理任务"
            healthy = True
        elif task_in_progress:
            status = "healthy"
            message = f"正在处理任务（已运行{int(task_duration)}秒）"
            healthy = True
        else:
            status = "healthy"
            if time_since_last_success > 3600:
                message = f"空闲中（上次处理: {int(time_since_last_success/60)}分钟前）"
            else:
                message = "服务正常运行"
            healthy = True

        if self._total_tasks > 10 and self._failed_tasks / self._total_tasks > 0.5:
            status = "unhealthy"
            message = f"失败率过高: {self._failed_tasks}/{self._total_tasks}"
            healthy = False

        return {
            "healthy": healthy,
            "status": status,
            "message": message,
            "last_success_time": self._last_success_time,
            "total_tasks": self._total_tasks,
            "failed_tasks": self._failed_tasks,
            "task_in_progress": task_in_progress
        }

    def _record_task_start(self):
        """记录任务开始"""
        self._task_start_time = time.time()
        self.logger.info("任务开始处理")

    def _record_task_success(self):
        """记录任务成功"""
        duration = time.time() - self._task_start_time if self._task_start_time else 0
        self._last_success_time = time.time()
        self._total_tasks += 1
        self._task_start_time = None
        self.logger.info(f"任务处理成功 ({duration:.2f}s)")

    def _record_task_failure(self):
        """记录任务失败"""
        duration = time.time() - self._task_start_time if self._task_start_time else 0
        self._total_tasks += 1
        self._failed_tasks += 1
        self._task_start_time = None
        self.logger.error(f"任务处理失败 ({duration:.2f}s)")
