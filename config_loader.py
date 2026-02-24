import os
import yaml
from pathlib import Path


class Config:
    """
    统一配置管理类（单例模式）

    仅保留全局配置（MQTT、日志）的属性访问器。
    服务专属配置由各 Handler 通过自己的 config.yaml 加载。
    """

    def __init__(self, config_path="config.yaml"):
        self.config_path = config_path
        self._config = self._load_config()

    def _load_config(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"配置文件不存在: {os.path.abspath(self.config_path)}\n"
                "请确保 config.yaml 在项目根目录，或指定正确路径"
            )
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    # ==================== 通用配置访问方法 ====================

    def get(self, key, default=None):
        """
        通用配置获取方法，支持点分隔的嵌套键

        Args:
            key: 配置键，如 'mqtt.broker_address'
            default: 默认值
        """
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def get_required(self, key):
        """获取必需配置项，不存在则抛出异常"""
        value = self.get(key)
        if value is None:
            raise ValueError(f"缺少必需配置项: {key}")
        return value

    # ==================== MQTT 配置 ====================

    @property
    def mqtt_broker(self):
        return self.get_required('mqtt.broker_address')

    @property
    def mqtt_port(self):
        return self.get('mqtt.broker_port', 1883)

    @property
    def mqtt_keep_alive(self):
        return self.get('mqtt.keep_alive', 60)

    @property
    def mqtt_username(self):
        return self.get('mqtt.username')

    @property
    def mqtt_password(self):
        return self.get('mqtt.password')

    @property
    def mqtt_dev_id(self):
        return self.get_required('mqtt.dev_id')

    @property
    def mqtt_heartbeat_interval(self):
        return self.get('mqtt.heartbeat_interval', 10)

    @property
    def mqtt_heartbeat_topic(self):
        return self.get('mqtt.heartbeat_topic', '/ai/devstate')

    @property
    def mqtt_topic_prefix(self):
        return self.get('mqtt.topic_prefix', '/ai/sam3')

    # ==================== 日志配置 ====================

    @property
    def log_level(self):
        return self.get('logging.level', 'INFO')

    @property
    def show_payload(self):
        return self.get('logging.show_payload', False)


# ==================== 单例全局实例 ====================
_global_config = None


def get_config(config_path="config.yaml"):
    global _global_config
    if _global_config is None:
        _global_config = Config(config_path)
    return _global_config
