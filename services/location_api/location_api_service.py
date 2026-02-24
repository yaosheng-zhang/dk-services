# services/location_api/location_api_service.py
"""
Location Service REST API
提供无人机图像目标定位功能（Depth Pro + SAM3 + Photogrammetry）
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import sys
import base64
import uuid
import yaml
import tempfile
import shutil
from typing import List, Optional, Dict, Any
from datetime import datetime
import logging
import uvicorn

# 将项目根目录加入 sys.path (location_core 和 ai_engine 在上层)
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger('Location-API')


# ==================== 配置加载 ====================

def load_service_config():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_device(device_str):
    import torch
    if device_str == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_str


# ==================== 请求/响应模型 ====================

class LocationRequest(BaseModel):
    image_base64: str
    image_filename: str = "image.jpg"
    text_prompt: Optional[str] = None
    coord: Optional[Any] = None
    threshold: float = 0.3
    mask_threshold: float = 0.3
    depth_scale_factor: float = 1.0


class LocationResponse(BaseModel):
    success: bool
    task_id: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: str


# ==================== 全局模型 ====================

depth_model = None
depth_transform = None
depth_device = None
ai_engine = None


def load_models():
    global depth_model, depth_transform, depth_device, ai_engine

    if depth_model is not None and ai_engine is not None:
        return

    import torch
    from ai_engine import SAM3InferenceEngine

    cfg = load_service_config()
    device = resolve_device(cfg['model'].get('device', 'auto'))

    # Depth Pro
    try:
        import depth_pro
        logger.info(f"加载 Depth Pro 模型 (设备: {device})...")
        depth_model, depth_transform = depth_pro.create_model_and_transforms()
        depth_model = depth_model.to(device)
        depth_model.eval()
        depth_device = device
        logger.info("Depth Pro 模型加载成功")
    except Exception as e:
        logger.error(f"Depth Pro 模型加载失败: {e}")
        raise

    # SAM3
    try:
        logger.info("初始化 SAM3 推理引擎...")
        inference_cfg = cfg.get('inference', {})
        ai_engine = SAM3InferenceEngine(
            model_path=cfg['model']['sam3_path'],
            device=device,
            image_path=cfg.get('image_base_path', ''),
            threshold=inference_cfg.get('threshold', 0.3),
            mask_threshold=inference_cfg.get('mask_threshold', 0.3),
            enable_pe=False
        )
        logger.info("SAM3 推理引擎初始化成功")
    except Exception as e:
        logger.error(f"SAM3 推理引擎初始化失败: {e}")
        raise


# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="Location Service API",
    description="无人机目标定位API服务 (Depth Pro + SAM3)",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    cfg = load_service_config()
    logger.info("=" * 70)
    logger.info("Location Service API 启动")
    logger.info(f"SAM3 模型路径: {cfg['model']['sam3_path']}")
    logger.info("正在加载AI模型...")

    try:
        load_models()
        logger.info("所有模型加载完成")
    except Exception as e:
        logger.error(f"模型加载失败: {e}")

    logger.info("=" * 70)


@app.get("/")
async def root():
    return {"service": "Location Service API", "status": "running", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    models_loaded = (depth_model is not None and ai_engine is not None)
    return {"status": "healthy" if models_loaded else "initializing", "models_loaded": models_loaded}


@app.post("/locate", response_model=LocationResponse)
async def locate_objects(request: LocationRequest):
    task_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().isoformat()

    if not request.text_prompt and not request.coord:
        return LocationResponse(success=False, task_id=task_id,
                                error="必须提供 text_prompt 或 coord 参数其中之一", timestamp=timestamp)

    if request.text_prompt and request.coord:
        return LocationResponse(success=False, task_id=task_id,
                                error="text_prompt 和 coord 只能提供其中一个", timestamp=timestamp)

    mode = "text_prompt" if request.text_prompt else "coord"
    logger.info(f"[Task {task_id}] 定位请求: {request.image_filename} | 模式: {mode}")

    temp_dir = None
    try:
        if depth_model is None or ai_engine is None:
            load_models()

        # 解码 base64 并保存为临时文件（EXIF/深度估计需要文件路径）
        temp_dir = tempfile.mkdtemp(prefix=f"location_{task_id}_")
        image_path = os.path.join(temp_dir, request.image_filename)
        img_bytes = base64.b64decode(request.image_base64)
        with open(image_path, 'wb') as f:
            f.write(img_bytes)

        from handlers.location_handler.location_core import get_exif_data, get_depth_map

        logger.info(f"[Task {task_id}] 读取EXIF元数据...")
        meta_data = get_exif_data(image_path)

        logger.info(f"[Task {task_id}] 运行深度估计...")
        depth_map = get_depth_map(
            image_path=image_path,
            model=depth_model, transform=depth_transform, device=depth_device
        )

        if mode == "text_prompt":
            from handlers.location_handler.location_core import (
                run_sam3_inference, process_objects_batch, generate_json_output
            )
            logger.info(f"[Task {task_id}] 运行SAM3目标检测...")
            sam3_results = run_sam3_inference(
                image_path=image_path, text_prompt=request.text_prompt,
                ai_engine=ai_engine, threshold=request.threshold,
                mask_threshold=request.mask_threshold
            )

            logger.info(f"[Task {task_id}] 计算地理坐标...")
            objects = process_objects_batch(
                sam3_results=sam3_results, depth_map=depth_map,
                meta_data=meta_data, scale_factor=request.depth_scale_factor
            )
            result = generate_json_output(
                image_path=image_path, prompt=request.text_prompt,
                meta_data=meta_data, objects=objects
            )
            logger.info(f"[Task {task_id}] 定位完成，检测到 {len(objects)} 个目标")
        else:
            from handlers.location_handler.location_core import process_single_coord
            logger.info(f"[Task {task_id}] 计算单点地理坐标...")
            result = process_single_coord(
                coord=request.coord, depth_map=depth_map,
                meta_data=meta_data, scale_factor=request.depth_scale_factor
            )
            logger.info(f"[Task {task_id}] 定位完成")

        return LocationResponse(success=True, task_id=task_id, result=result, timestamp=timestamp)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[Task {task_id}] 定位失败: {e}", exc_info=True)
        return LocationResponse(success=False, task_id=task_id,
                                error=f"定位失败: {str(e)}", timestamp=timestamp)
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Location Service API")
    parser.add_argument("--host", default=None, help="服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    args = parser.parse_args()

    cfg = load_service_config()
    host = args.host or cfg['server']['host']
    port = args.port or cfg['server']['port']

    logger.info(f"Location API 服务启动: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
