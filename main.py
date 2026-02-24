#!/usr/bin/env python3
# main.py
"""
MQTT-SAM3 服务入口

启动流程:
1. 加载全局配置
2. 初始化日志系统
3. 创建 MQTT 客户端和 Handler 注册中心
4. 自动发现并加载所有 Handler
5. 启动热加载监控
6. 启动 MQTT 监听
"""


def main():
    import sys
    from config_loader import get_config
    from utils.logger import setup_logging, get_logger

    config = get_config()
    setup_logging(level=config.log_level, log_dir='./logs')
    logger = get_logger('Main')

    logger.info(f"SAM3 AI Node 启动 | ID: {config.mqtt_dev_id[:8]}")

    from mqtt import MQTTClient
    from handlers.registry import HandlerRegistry

    client = MQTTClient(config)
    registry = HandlerRegistry(config, client)

    try:
        registry.discover_and_load_all()
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)

    registry.start_hot_reload()

    services_list = registry.get_loaded_services()
    logger.info(f"就绪服务: {', '.join(services_list)}")
    logger.info("正在监听 MQTT 消息... (Ctrl+C 停止)")

    try:
        client.start()
    except KeyboardInterrupt:
        logger.info("正在关闭...")
    finally:
        registry.stop_hot_reload()
        client.stop()
        logger.info("安全退出")


if __name__ == "__main__":
    main()
