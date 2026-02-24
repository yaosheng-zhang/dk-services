# handlers/registry.py
"""
Handler 注册中心，支持自动发现、加载和热加载
"""
import os
import yaml
import importlib
import threading
from pathlib import Path
from utils.logger import get_logger

logger = get_logger('Registry')


class HandlerRegistry:
    """Handler 注册中心，支持热加载"""

    def __init__(self, config, mqtt_client):
        self.config = config
        self.mqtt_client = mqtt_client
        self.handlers = {}  # service_id -> handler_instance
        self.lock = threading.Lock()
        self._observer = None

    def discover_and_load_all(self):
        """扫描并加载所有 Handler"""
        handlers_dir = Path(__file__).parent
        loaded_count = 0

        for subdir in sorted(handlers_dir.iterdir()):
            if subdir.is_dir() and not subdir.name.startswith('_'):
                handler = self._load_handler(subdir)
                if handler:
                    loaded_count += 1

        logger.info(f"共加载 {loaded_count} 个 Handler")

        if loaded_count == 0:
            raise RuntimeError("没有任何 Handler 加载成功，请检查 API 服务是否已启动")

        return loaded_count

    def _load_handler(self, handler_dir: Path):
        """加载单个 Handler"""
        meta_file = handler_dir / 'handler.yaml'
        if not meta_file.exists():
            return None

        try:
            # 1. 加载元数据
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = yaml.safe_load(f)

            service_id = meta.get('service_id')
            if not service_id:
                logger.warning(f"{handler_dir.name}/handler.yaml 缺少 service_id")
                return None

            # 2. 检查是否启用
            enabled = meta.get('enabled', True)
            if not enabled:
                logger.info(f"{meta.get('service_name', service_id)} 已禁用")
                return None

            # 3. 动态导入 Handler 类
            module_name = f"handlers.{handler_dir.name}"
            handler_class_name = meta.get('handler_class')
            if not handler_class_name:
                logger.warning(f"{handler_dir.name}/handler.yaml 缺少 handler_class")
                return None

            try:
                module = importlib.import_module(module_name)
                handler_class = getattr(module, handler_class_name)
            except (ImportError, AttributeError) as e:
                logger.error(f"导入 {module_name}.{handler_class_name} 失败: {e}")
                return None

            # 4. 创建实例
            instance = handler_class(self.config, meta)

            # 5. 启动时 API 连通性检查
            is_ready, msg = instance.check_api_ready()
            if not is_ready:
                logger.error(f"{meta.get('service_name', service_id)} 启动失败: {msg}")
                return None

            # 6. 注册到 MQTT 客户端
            with self.lock:
                if service_id in self.handlers:
                    old_handler = self.handlers[service_id]
                    self.mqtt_client.unregister_handler(old_handler)

                self.handlers[service_id] = instance
                self.mqtt_client.register_handler(instance)

            logger.info(f"已加载: {meta.get('service_name', service_id)}")
            return instance

        except Exception as e:
            logger.error(f"加载 {handler_dir.name} 失败: {e}", exc_info=True)
            return None

    def _unload_handler(self, service_id: str):
        """卸载 Handler"""
        with self.lock:
            if service_id in self.handlers:
                handler = self.handlers.pop(service_id)
                self.mqtt_client.unregister_handler(handler)
                logger.info(f"已卸载: {handler.get_name()}")

    def start_hot_reload(self):
        """启动热加载监控"""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            logger.warning("watchdog 未安装，热加载功能不可用 (pip install watchdog)")
            return

        handlers_dir = Path(__file__).parent
        registry = self

        class HandlerFileWatcher(FileSystemEventHandler):
            def __init__(self):
                self._debounce_timers = {}

            def _debounce(self, event_path, callback, delay=1.0):
                if event_path in self._debounce_timers:
                    self._debounce_timers[event_path].cancel()
                timer = threading.Timer(delay, callback)
                self._debounce_timers[event_path] = timer
                timer.start()

            def on_created(self, event):
                if event.src_path.endswith('handler.yaml'):
                    handler_dir = Path(event.src_path).parent
                    logger.info(f"[HotReload] 检测到新 Handler: {handler_dir.name}")
                    self._debounce(event.src_path, lambda: registry._load_handler(handler_dir))

            def on_modified(self, event):
                filename = os.path.basename(event.src_path)
                if filename in ('handler.yaml', 'config.yaml'):
                    handler_dir = Path(event.src_path).parent
                    logger.info(f"[HotReload] 检测到配置变更: {handler_dir.name}/{filename}")
                    self._debounce(event.src_path, lambda: registry._load_handler(handler_dir))

            def on_deleted(self, event):
                if event.src_path.endswith('handler.yaml'):
                    handler_dir = Path(event.src_path).parent
                    logger.info(f"[HotReload] 检测到 Handler 移除: {handler_dir.name}")
                    for service_id, handler in list(registry.handlers.items()):
                        if handler_dir.name in str(type(handler).__module__):
                            registry._unload_handler(service_id)
                            break

        self._observer = Observer()
        self._observer.schedule(
            HandlerFileWatcher(),
            str(handlers_dir),
            recursive=True
        )
        self._observer.start()
        logger.info("热加载监控已启动")

    def stop_hot_reload(self):
        """停止热加载监控"""
        if self._observer:
            self._observer.stop()
            self._observer.join()
            self._observer = None

    def get_all_handlers(self):
        """获取所有已加载的 Handler 实例"""
        with self.lock:
            return list(self.handlers.values())

    def get_handler(self, service_id: str):
        """根据 service_id 获取 Handler 实例"""
        with self.lock:
            return self.handlers.get(service_id)

    def get_loaded_services(self) -> list:
        """获取已加载的服务名称列表"""
        with self.lock:
            return [h.get_name() for h in self.handlers.values()]
