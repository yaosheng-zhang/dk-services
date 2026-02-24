import json
import time
import threading
import paho.mqtt.client as mqtt
from task_queue import get_task_queue
from system_monitor import SystemMonitor
from utils.logger import get_logger, generate_trace_id, set_trace_id, clear_trace_id
import numpy as np

logger = get_logger('MQTT')


class MQTTClient:
    def __init__(self, config):
        self.config = config
        self.task_queue = get_task_queue()
        self.handlers = {}  # topic -> handler
        self._subscribed_topics = set()

        # 状态管理
        self.is_busy = False
        self.busy_lock = threading.Lock()

        self.client_id = f"sam3_{int(time.time())}"
        self.client = mqtt.Client(client_id=self.client_id, protocol=mqtt.MQTTv311)

        if config.mqtt_username:
            self.client.username_pw_set(config.mqtt_username, config.mqtt_password)

        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.on_publish = self.on_publish
        self.client.on_disconnect = self.on_disconnect

        self.heartbeat_running = False
        self.publish_lock = threading.Lock()

    def set_busy(self, busy: bool):
        with self.busy_lock:
            self.is_busy = busy

    def get_device_status(self):
        with self.busy_lock:
            return 2 if self.is_busy else 1

    def register_handler(self, handler):
        topic = handler.subscribe_topic
        self.handlers[topic] = handler

        if topic not in self._subscribed_topics and self.client.is_connected():
            self.client.subscribe(topic)
            self._subscribed_topics.add(topic)

        logger.info(f"注册 → {handler.get_name():12} | {topic}")

    def unregister_handler(self, handler):
        topic = handler.subscribe_topic
        if topic in self.handlers:
            del self.handlers[topic]

            if topic in self._subscribed_topics:
                self.client.unsubscribe(topic)
                self._subscribed_topics.discard(topic)

            logger.info(f"注销 → {handler.get_name():12} | {topic}")

    def on_message(self, client, userdata, msg):
        trace_id = generate_trace_id()
        set_trace_id(trace_id)

        try:
            data = json.loads(msg.payload)
            parts = msg.topic.split('/')
            if len(parts) < 4:
                return
            dev_id = parts[3]

            handler = self._match_handler(msg.topic)
            if not handler:
                logger.warning(f"未匹配到 Handler: {msg.topic}")
                return

            logger.info(f"收到消息: {handler.get_name()} | dev={dev_id}")

            # 检查是否应该入队
            if hasattr(handler, 'should_enqueue'):
                should_enqueue, reason, cache_data = handler.should_enqueue(data)

                if not should_enqueue:
                    if reason == "cache_hit":
                        logger.info(f"缓存命中: {handler.get_name()}")
                        self.publish(
                            topic=handler.get_response_topic(dev_id),
                            data=cache_data
                        )
                    else:
                        logger.info(f"拒绝入队: {handler.get_name()} - {reason}")
                        self.publish(
                            topic=handler.get_response_topic(dev_id),
                            data={
                                "success": False,
                                "error": reason,
                                "timestamp": time.time() * 1000
                            }
                        )
                    return

            # 获取入队前的队列状态
            waiting_before = self.task_queue.qsize()
            active_before = self.task_queue.active_tasks()
            total_before = waiting_before + active_before

            # 放入队列，传递 trace_id
            self.task_queue.put(
                self._run_task,
                handler, dev_id, data, self.publish, trace_id
            )

            current_position = total_before + 1

            # 回复已入队通知
            self._publish_status(handler, dev_id, "queued", {
                "queue_position": current_position,
                "waiting": waiting_before,
                "active": active_before,
                "message": f"任务已进入队列，前面还有 {total_before} 个任务" if total_before > 0 else "任务已进入队列，即将开始处理"
            })

            logger.info(f"任务入队: {handler.get_name()} | 位置: #{current_position} (等待: {waiting_before}, 执行中: {active_before})")

        except Exception as e:
            logger.error(f"消息处理异常: {e}", exc_info=True)
        finally:
            clear_trace_id()

    def _run_task(self, handler, dev_id, data, publish, trace_id):
        """在 task_queue 的工作线程中执行"""
        set_trace_id(trace_id)
        try:
            self.set_busy(True)
            start_time = time.time()
            logger.info(f"开始执行: {handler.get_name()} | dev={dev_id}")

            handler.on_message(dev_id, data, publish)

            elapsed = time.time() - start_time
            logger.info(f"执行完成: {handler.get_name()} | 耗时: {elapsed:.2f}s")
        except Exception as e:
            logger.error(f"执行异常: {handler.get_name()} - {e}", exc_info=True)
        finally:
            self.set_busy(False)
            clear_trace_id()

    def _publish_status(self, handler, dev_id, status, extra_data):
        """发送任务中间状态（如排队中）"""
        topic = handler.get_response_topic(dev_id)
        payload = {
            "success": True,
            "status": status,
            "timestamp": int(time.time() * 1000)
        }
        payload.update(extra_data)
        self.publish(topic, payload)

    def _heartbeat_loop(self):
        """心跳中增加队列信息和服务健康状态"""
        while self.heartbeat_running:
            time.sleep(self.config.mqtt_heartbeat_interval)
            try:
                status = SystemMonitor.get_system_status()
                dev_status = self.get_device_status()

                total_pending = self.task_queue.total_pending()
                waiting_tasks = self.task_queue.qsize()
                active_tasks = self.task_queue.active_tasks()

                # 收集所有服务的健康状态
                services_health = {}
                for topic, handler in self.handlers.items():
                    service_name = handler.get_name()
                    health = handler.health_check()
                    services_health[service_name] = {
                        "healthy": health["healthy"],
                        "status": health["status"],
                        "message": health["message"],
                        "total_tasks": health["total_tasks"],
                        "failed_tasks": health["failed_tasks"]
                    }

                all_healthy = all(h["healthy"] for h in services_health.values()) if services_health else True

                payload = {
                    "cmd": "devstate",
                    "gateway": self.config.mqtt_dev_id,
                    "data": {
                        "cpuUsage": round(status['cpu_usage'], 3),
                        "memoryUsage": round(status['memory_usage'], 3),
                        "gpuUsage": round(status['gpu_usage'], 3),
                        "devicestatus": dev_status,
                        "queueLength": total_pending,
                        "waitingTasks": waiting_tasks,
                        "activeTasks": active_tasks,
                        "servicesHealth": services_health,
                        "allServicesHealthy": all_healthy
                    },
                    "timestamp": int(time.time() * 1000)
                }
                self.publish(f"{self.config.mqtt_heartbeat_topic}/{self.config.mqtt_dev_id}", payload)

                status_str = "忙碌" if dev_status == 2 else "空闲"
                health_str = "健康" if all_healthy else "异常"
                logger.info(f"心跳 | {status_str} | 服务: {health_str} | 队列: {total_pending} (等待:{waiting_tasks}, 执行:{active_tasks}) | CPU: {status['cpu_usage']*100:.1f}% | GPU: {status['gpu_usage']*100:.1f}%")

                if not all_healthy:
                    for service_name, health in services_health.items():
                        if not health["healthy"]:
                            logger.warning(f"服务异常: {service_name} - {health['status']} - {health['message']}")

            except Exception as e:
                logger.error(f"心跳异常: {e}", exc_info=True)

    def _match_handler(self, topic):
        if topic in self.handlers:
            return self.handlers[topic]
        import re
        for pattern, h in self.handlers.items():
            if re.match(pattern.replace('+', '[^/]+').replace('#', '.*') + '$', topic):
                return h
        return None

    def publish(self, topic, data, qos=1):
        def convert(o):
            if isinstance(o, (np.integer, np.int64, np.int32)):
                return int(o)
            if isinstance(o, (np.floating, np.float64, np.float32)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(f"Cannot serialize {type(o)}")
        payload = json.dumps(data, ensure_ascii=False, default=convert)
        self.client.publish(topic, payload, qos=qos)

    def on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            logger.info(f"已连接 MQTT Broker | 订阅 {len(self.handlers)} 个主题")
            for topic in self.handlers:
                client.subscribe(topic)
                self._subscribed_topics.add(topic)
        else:
            logger.error(f"MQTT 连接失败: rc={rc}")

    def on_publish(self, client, userdata, mid):
        pass

    def on_disconnect(self, client, userdata, rc):
        if rc != 0:
            logger.warning(f"MQTT 连接断开: rc={rc}")

    def _start_heartbeat(self):
        self.heartbeat_running = True
        threading.Thread(target=self._heartbeat_loop, daemon=True).start()

    def _stop_heartbeat(self):
        self.heartbeat_running = False

    def start(self):
        self.client.connect(self.config.mqtt_broker, self.config.mqtt_port, 60)
        self.client.loop_start()
        self._start_heartbeat()
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        self._stop_heartbeat()
        self.client.loop_stop()
        self.client.disconnect()
