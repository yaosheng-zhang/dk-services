# Location Handler 使用说明

## 功能概述

Location Handler 提供目标定位服务，支持两种工作模式：

1. **text_prompt 模式**：通过 SAM3 进行提示词分割，检测图像中所有匹配的目标并计算地理位置
2. **coord 模式**：直接计算指定像素点的地理位置

## MQTT 消息格式

### 订阅主题
```
/ai/sam3/{dev_id}/Location
```

### 响应主题
```
/ai/sam3/{dev_id}/Location_Res
```

## 请求参数

### 必填参数
- `image_path` (string): 图片路径（必填）
- `text_prompt` (string) **或** `coord` (object/array): 二选一（必填）

### 可选参数
- `threshold` (float): SAM3 检测阈值，默认从配置读取
- `mask_threshold` (float): SAM3 掩码阈值，默认从配置读取
- `depth_scale_factor` (float): 深度缩放系数，默认从配置读取

## 使用示例

### 模式 1：text_prompt 模式

通过提示词检测目标并计算地理位置。

**请求示例：**
```json
{
  "image_path": "images/drone_photo.jpg",
  "text_prompt": "car",
  "threshold": 0.3,
  "mask_threshold": 0.3,
  "depth_scale_factor": 1.0
}
```

**响应示例：**
```json
{
  "success": true,
  "mode": "text_prompt",
  "image_path": "images/drone_photo.jpg",
  "result": {
    "file_info": {
      "filename": "drone_photo.jpg",
      "process_time": "2026-01-08 10:30:45",
      "prompt": "car"
    },
    "drone_metadata": {
      "latitude": 30.123456,
      "longitude": 104.123456,
      "relative_altitude_m": 120.5,
      "gimbal_yaw_deg": 0.0,
      "gimbal_pitch_deg": -90.0,
      "gimbal_roll_deg": 0.0
    },
    "objects": [
      {
        "id": 1,
        "geolocation": {
          "latitude": 30.123450,
          "longitude": 104.123450,
          "altitude": 5.2,
          "distance_m": 115.3
        },
        "pixel_coords": {
          "u": 1024.5,
          "v": 768.2
        },
        "bbox": [1000, 750, 1050, 800],
        "confidence": 0.95
      },
      {
        "id": 2,
        "geolocation": {
          "latitude": 30.123445,
          "longitude": 104.123455,
          "altitude": 5.5,
          "distance_m": 118.7
        },
        "pixel_coords": {
          "u": 1200.3,
          "v": 850.1
        },
        "bbox": [1180, 830, 1220, 870],
        "confidence": 0.88
      }
    ]
  },
  "object_count": 2,
  "timestamp": "2026-01-08T10:30:45.123456"
}
```

### 模式 2：coord 模式

直接计算指定像素点的地理位置。

**请求示例 1（使用对象格式）：**
```json
{
  "image_path": "images/drone_photo.jpg",
  "coord": {
    "u": 1024,
    "v": 768
  },
  "depth_scale_factor": 1.0
}
```

**请求示例 2（使用数组格式）：**
```json
{
  "image_path": "images/drone_photo.jpg",
  "coord": [1024, 768],
  "depth_scale_factor": 1.0
}
```

**响应示例：**
```json
{
  "success": true,
  "mode": "coord",
  "image_path": "images/drone_photo.jpg",
  "result": {
    "geolocation": {
      "latitude": 30.123450,
      "longitude": 104.123450,
      "altitude": 5.2,
      "distance_m": 115.3
    },
    "pixel_coords": {
      "u": 1024,
      "v": 768
    },
    "depth_m": 115.3
  },
  "timestamp": "2026-01-08T10:30:45.123456"
}
```

## 错误处理

### 缺少必填参数
```json
{
  "success": false,
  "error": "缺少必需参数: image_path",
  "timestamp": "2026-01-08T10:30:45.123456"
}
```

### 参数冲突
```json
{
  "success": false,
  "error": "text_prompt 和 coord 只能提供其中一个",
  "timestamp": "2026-01-08T10:30:45.123456"
}
```

### 坐标超出范围
```json
{
  "success": false,
  "error": "坐标超出图像范围: (5000, 5000)，图像大小: 4000x3000",
  "timestamp": "2026-01-08T10:30:45.123456"
}
```

## 配置说明

在 `config.yaml` 中配置 Location 服务：

```yaml
ai:
  location_service:
    # Location API 服务配置
    api:
      host: "127.0.0.1"
      port: 8001
      timeout: 300

    # 是否保存本地文件和上传 OSS（默认关闭）
    output_dir: "./results_location"
    save_local: false
    upload_oss: false

    # 默认推理参数
    inference:
      threshold: 0.3
      mask_threshold: 0.3
      depth_scale_factor: 1.0
      default_text_prompt: "car"

    # OSS 配置（如果需要上传）
    oss:
      access_key_id: "your_key_id"
      access_key_secret: "your_key_secret"
      endpoint: "oss-cn-chengdu.aliyuncs.com"
      bucket_name: "your_bucket"
```

## 工作流程

### 架构设计

系统采用分层架构：
- **Handler 层**：负责 MQTT 消息的接收、参数验证、图片下载、API 调用、结果返回
- **API 层**：负责核心算法逻辑（EXIF 读取、深度估计、目标检测、地理位置计算）
- **Core 层**：提供基础算法函数（摄影测量、坐标转换等）

### 处理流程

#### text_prompt 模式
1. **Handler**：接收 MQTT 消息（包含 image_path 和 text_prompt）
2. **Handler**：下载图片（如果是 URL）
3. **Handler**：调用 Location API 的 `/locate` 端点
4. **API**：执行核心算法
   - 读取 EXIF 元数据
   - 运行 Depth Pro 深度估计
   - 运行 SAM3 目标检测
   - 批量计算每个目标的地理位置
5. **API**：返回 JSON 结果
6. **Handler**：通过 MQTT 发布结果

#### coord 模式
1. **Handler**：接收 MQTT 消息（包含 image_path 和 coord）
2. **Handler**：下载图片（如果是 URL）
3. **Handler**：调用 Location API 的 `/locate` 端点
4. **API**：执行核心算法
   - 读取 EXIF 元数据
   - 运行 Depth Pro 深度估计
   - 计算指定点的地理位置
5. **API**：返回 JSON 结果
6. **Handler**：通过 MQTT 发布结果

### 优势

1. **职责清晰**：Handler 只负责消息处理，API 负责算法逻辑
2. **易于测试**：可以直接测试 API 端点，无需 MQTT 环境
3. **可复用**：API 可以被其他服务调用
4. **维护性好**：核心算法集中在 API 层，便于优化和调试

## 注意事项

1. **参数互斥**：`text_prompt` 和 `coord` 只能提供其中一个
2. **坐标格式**：coord 支持两种格式：
   - 对象格式：`{"u": x, "v": y}` 或 `{"x": x, "y": y}`
   - 数组格式：`[x, y]`
3. **结果返回**：默认不保存本地文件，不上传 OSS，直接通过 MQTT 返回 JSON
4. **核心逻辑**：所有算法逻辑（EXIF、深度估计、目标检测、坐标计算）都在 Location API 中
5. **配置读取**：未指定的参数会从 config.yaml 中读取默认值
6. **模型复用**：Location API 会加载并缓存模型（Depth Pro + SAM3），避免重复加载

## 性能优化建议

1. **模型预加载**：Location API 启动时会自动加载 Depth Pro 和 SAM3 模型
2. **批量处理**：如果需要处理多个点，建议使用 text_prompt 模式一次性检测所有目标
3. **图片缓存**：重复处理同一图片时，考虑使用本地缓存
4. **并发控制**：系统会自动防止重复提交同一图片的处理请求

## 更新日志

### v2.0 (2026-01-08)
- ✨ 新增 coord 模式，支持单点地理位置计算
- ✨ 参数验证：text_prompt 和 coord 必须二选一
- ✨ 配置参数统一放在 config.yaml 中
- ✨ 默认不保存本地文件，直接返回 JSON
- 🔧 架构重构：核心逻辑移至 Location API
  - Handler 层：负责消息接收、参数验证、API 调用、结果返回
  - API 层：负责算法逻辑（EXIF、深度估计、目标检测、坐标计算）
  - Core 层：提供基础算法函数
- 🔧 移除 OSS 上传功能（可选配置开启）
- 📝 完善错误处理和响应格式
- 🚀 性能优化：模型在 API 层统一管理和复用
