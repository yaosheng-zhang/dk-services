# MQTT-SAM3 AI Node

基于 MQTT 协议的无人机 AI 推理节点服务，采用插件化 Handler 架构，支持自动发现、热加载和多服务并行处理。

## 架构概览

```
                      MQTT Broker
                          |
                     MQTTClient (mqtt.py)
                          |
                  HandlerRegistry (自动发现 + 热加载)
                          |
           +---------+---------+---------+--------+---------+
           |         |         |         |        |         |
        Label     Geo     ChangeDet    GS       IR     Location
        Handler   Handler  Handler   Handler  Handler  Handler
           |         |         |         |        |         |
        SAM3 API  SAM3 API  SAM3+PE   Sharp   RoMa    Depth+SAM3
                             API       API     API       API
```

**核心设计**：

- **Handler** 负责 MQTT 消息收发和业务编排，不持有 AI 模型
- **API Service** 独立进程运行，封装 AI 模型推理，通过 HTTP REST 通信
- Handler 与 API 之间通过 **base64** 传输图片数据，不依赖共享文件系统
- 支持 Handler/API 分离部署到不同机器

## 项目结构

```
mqtt-services/
├── main.py                  # 服务入口
├── config.yaml              # 全局配置 (MQTT, 日志)
├── config_loader.py         # 配置加载器
├── mqtt.py                  # MQTT 客户端
├── task_queue.py            # 线程池任务队列 (4 workers)
├── system_monitor.py        # 系统监控 (CPU/GPU/内存)
│
├── handlers/                # Handler 插件目录
│   ├── registry.py          # 自动发现 + 热加载注册中心
│   ├── base_handler.py      # Handler 基类
│   ├── label_handler/       # 自动标注
│   ├── geo_handler/         # 地理标注
│   ├── change_detection_handler/  # 变化检测
│   ├── gs_handler/          # Gaussian Splatting
│   ├── ir_handler/          # 红外配准
│   └── location_handler/    # 目标定位
│
├── services/                # 独立 API 服务
│   ├── sam3_api/            # SAM3 目标分割 (FastAPI)
│   ├── pe_api/              # PE 语义编码器 (FastAPI)
│   ├── ir_api/              # RoMa 红外配准 (FastAPI)
│   ├── sharp_api/           # Sharp 3DGS 预测 (FastAPI)
│   └── location_api/        # Depth Pro 深度定位 (FastAPI)
│
└── utils/                   # 公共工具
    ├── logger.py            # 日志 (trace_id 跨线程追踪)
    ├── oss_uploader.py      # OSS 云存储上传
    ├── image_downloader.py  # 图片下载 + base64 编解码
    └── ply_to_sog.py        # PLY → SOG 格式转换
```

## 快速启动

### 1. 安装核心依赖

```bash
pip install -r requirements.txt
```

### 2. 配置全局参数

编辑 `config.yaml`：

```yaml
mqtt:
  broker_address: "your-mqtt-broker"
  broker_port: 1883
  username: "your-username"
  password: "your-password"
  dev_id: "your-device-uuid"
  heartbeat_interval: 10
  heartbeat_topic: "/ai/devstate"
  topic_prefix: "/ai/sam3"

logging:
  level: "INFO"
  show_payload: false
```

### 3. 启动 API 服务

每个 API 服务独立运行（可在不同机器上）：

```bash
# SAM3 API (端口 8100)
python services/sam3_api/sam3_api_service.py

# PE API (端口 8101)
python services/pe_api/pe_api_service.py

# IR API (端口 8002)
python services/ir_api/ir_api_service.py

# Sharp API (端口 8000)
python services/sharp_api/sharp_api_service.py

# Location API (端口 8001)
python services/location_api/location_api_service.py
```

### 4. 启动 MQTT 节点

```bash
python main.py
```

启动时会自动扫描 `handlers/` 目录下所有 Handler，检查对应 API 是否可用，仅加载 API 就绪的 Handler。

## 现有服务

| 服务 | Handler | API Service | 功能描述 |
|------|---------|-------------|----------|
| 自动标注 | `label_handler` | SAM3 API | 图片目标检测 → YOLO 格式标签 |
| 地理标注 | `geo_handler` | SAM3 API | 目标检测 + 地理坐标计算 |
| 变化检测 | `change_detection_handler` | SAM3 + PE API | 双时相图像变化区域检测 |
| Gaussian Splatting | `gs_handler` | Sharp API | 多视角图片 → 3D 高斯点云 |
| 红外配准 | `ir_handler` | IR (RoMa) API | 红外/可见光图像配准融合 |
| 目标定位 | `location_handler` | Location API | 深度估计 + 目标地理坐标 |

## MQTT 消息协议

### 主题格式

```
订阅: {topic_prefix}/{dev_id}{subscribe_suffix}
响应: {topic_prefix}/{dev_id}{publish_suffix}

示例:
订阅: /ai/sam3/986b02c3-f11d-4102-b150-9ca1fb9b7b65/AutoLabel
响应: /ai/sam3/986b02c3-f11d-4102-b150-9ca1fb9b7b65/AutoLabel_Res
```

### 通用响应格式

```json
{
  "success": true,
  "timestamp": "2025-01-01T12:00:00",
  "status": "queued",
  "queue_position": 1,
  "...": "服务特定字段"
}
```

任务提交后会先收到 `status: "queued"` 排队通知，处理完成后收到最终结果。

### 心跳消息

每隔 10 秒发送到 `/ai/devstate/{dev_id}`，包含 CPU/GPU/内存使用率、队列状态、各服务健康状况。

---

## Handler 扩展开发教程

添加新服务只需在 `handlers/` 下创建一个目录，包含 4 个文件。系统会自动发现并加载。

### 目录结构

```
handlers/
└── my_handler/
    ├── handler.yaml        # 元数据声明
    ├── config.yaml         # 服务配置
    ├── __init__.py         # 模块导出
    └── my_handler.py       # 处理器实现
```

### 第 1 步：创建 `handler.yaml`

声明 Handler 的元数据，Registry 据此自动发现和注册：

```yaml
# 服务唯一标识（不可重复）
service_id: my_service

# 显示名称（用于日志和心跳上报）
service_name: 我的服务

# Handler 类名（需与 __init__.py 中导出的类名一致）
handler_class: MyHandler

# MQTT 主题后缀
subscribe_suffix: /MyService         # 订阅主题后缀
publish_suffix: /MyService_Res       # 响应主题后缀

# 是否启用
enabled: true
```

完整的订阅主题会自动拼接为：`{topic_prefix}/{dev_id}/MyService`

### 第 2 步：创建 `config.yaml`

Handler 私有配置，通过 `self.get_service_config()` 访问：

```yaml
# 后端 API 服务地址
api:
  host: "127.0.0.1"
  port: 9000
  timeout: 60

# 推理参数
inference:
  threshold: 0.5
  max_results: 100

# 图片基础路径（拼接相对路径用）
image_base_url: "https://your-oss.com/"

# OSS 上传配置（可选）
oss:
  access_key_id: ""
  access_key_secret: ""
  endpoint: ""
  bucket_name: ""
```

### 第 3 步：创建 `__init__.py`

导出 Handler 类：

```python
from .my_handler import MyHandler

__all__ = ['MyHandler']
```

### 第 4 步：实现 Handler 类

继承 `MessageHandler` 基类，实现核心方法：

```python
import requests
from datetime import datetime
from ..base_handler import MessageHandler
from utils import image_to_base64
from utils.logger import log_duration


class MyHandler(MessageHandler):
    """我的服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        # 从 config.yaml 读取 API 地址
        api_host = self.get_service_config('api.host', '127.0.0.1')
        api_port = self.get_service_config('api.port', 9000)
        self.api_url = f"http://{api_host}:{api_port}"
        self.api_timeout = self.get_service_config('api.timeout', 60)

        # 创建 OSS 上传器（可选）
        self.oss_uploader = self.create_oss_uploader()

        self.logger.info(f"初始化完成 | API: {self.api_url}")

    def check_api_ready(self):
        """
        启动时 API 连通性检查（必须实现）。
        返回 (is_ready: bool, message: str)。
        如果返回 False，Handler 不会被加载。
        """
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "API 就绪"
            return False, f"API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"API 无法连接: {self.api_url}"
        except Exception as e:
            return False, f"API 检查失败: {e}"

    def should_enqueue(self, data):
        """
        入队前校验（可选）。在 MQTT 接收线程中调用，应快速返回。
        返回 (should_enqueue: bool, reason: str, cache_data: dict|None)

        - 返回 (True, None, None) 表示允许入队
        - 返回 (False, "原因", None) 表示拒绝，向客户端回复原因
        - 返回 (False, "cache_hit", cached_data) 表示缓存命中，直接回复
        """
        image_path = data.get("image_path")
        if not image_path:
            return False, "缺少必需参数: image_path", None
        return True, None, None

    def on_message(self, dev_id, data, publish):
        """
        核心处理方法（必须实现）。在工作线程中调用。

        Args:
            dev_id: 设备 ID（从 MQTT topic 中解析）
            data: 消息 JSON 数据
            publish: 发布函数 publish(topic, data)
        """
        try:
            image_path = data.get("image_path")
            base_url = self.get_service_config('image_base_url', '') or ""

            # 图片转 base64（支持 URL 和本地路径）
            self._record_task_start()
            with log_duration(self.logger, "图片转 base64"):
                img_base64 = image_to_base64(image_path, base_url)

            # 调用后端 API
            with log_duration(self.logger, "API 调用"):
                response = requests.post(
                    f"{self.api_url}/process",
                    json={"image_base64": img_base64},
                    timeout=self.api_timeout
                )
                response.raise_for_status()
                result = response.json()

            if not result.get("success"):
                self._publish_error(dev_id, result.get("error", "API 处理失败"), publish)
                self._record_task_failure()
                return

            # 发布结果
            publish(
                topic=self.get_response_topic(dev_id),
                data={
                    "success": True,
                    "result": result.get("data"),
                    "timestamp": datetime.now().isoformat()
                }
            )
            self._record_task_success()

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _publish_error(self, dev_id, error_msg, publish):
        """发送错误响应"""
        publish(
            topic=self.get_response_topic(dev_id),
            data={
                "success": False,
                "error": error_msg,
                "timestamp": datetime.now().isoformat()
            }
        )
```

### 基类提供的功能

| 方法/属性 | 说明 |
|-----------|------|
| `self.logger` | 以 service_name 为名的日志器 |
| `self.get_service_config(key, default)` | 读取 handler 的 config.yaml，支持 `a.b.c` 嵌套键 |
| `self.get_response_topic(dev_id)` | 自动构建响应主题 |
| `self.create_oss_uploader()` | 根据 config.yaml 中的 oss 配置创建上传器 |
| `self._record_task_start()` | 记录任务开始（用于健康检查统计） |
| `self._record_task_success()` | 记录任务成功 |
| `self._record_task_failure()` | 记录任务失败 |
| `self.health_check()` | 返回当前 Handler 健康状态 |

### 热加载

系统通过 watchdog 监控 `handlers/` 目录变更：

- **新增 Handler**：在 `handlers/` 下创建新目录并添加 `handler.yaml`，自动加载
- **修改配置**：修改 `handler.yaml` 或 `config.yaml` 后，自动重新加载该 Handler
- **删除 Handler**：删除 `handler.yaml` 后，自动卸载
- **禁用 Handler**：在 `handler.yaml` 中设置 `enabled: false`

### 任务排队机制

所有任务通过 `TaskQueue`（4 个工作线程）异步执行：

1. MQTT 消息到达 → 调用 `should_enqueue()` 校验
2. 校验通过 → 放入队列，向客户端回复排队位置
3. 工作线程取出任务 → 调用 `on_message()` 执行
4. 执行完成 → 通过 `publish()` 回复结果

如果需要去重（避免同一请求重复处理），可在 `should_enqueue()` 和 `on_message()` 中维护 `processing_tasks` 集合，参考 `gs_handler` 或 `ir_handler` 的实现。

## 运维

### 日志

日志输出到 `./logs/` 目录，格式包含 trace_id，方便追踪跨线程的完整请求链：

```
2025-01-01 12:00:00 [INFO] [abc123] AutoLabel - 开始处理: 10 张图片
```

### 健康监控

心跳消息中包含各服务的运行状态（任务数、失败率等），当失败率超过 50% 时标记为 unhealthy。

### OSS 上传

支持阿里云 OSS 和腾讯云 COS，在各 Handler 的 `config.yaml` 中配置 `oss` 段即可。
