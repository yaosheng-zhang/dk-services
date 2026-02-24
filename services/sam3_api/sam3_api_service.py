# services/sam3_api/sam3_api_service.py
"""
SAM3 模型 API 服务

将 SAM3 模型封装为 FastAPI 服务，支持:
- 单张图片分析
- 批量图片分析
- 健康检查
"""

import os
import sys
import argparse
import logging
import yaml
from typing import List, Optional
from contextlib import asynccontextmanager

import torch
import numpy as np
import requests
import uvicorn
from io import BytesIO
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger('SAM3-API')


# ==================== 配置加载 ====================

def load_service_config():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_device(device_str):
    if device_str == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device_str


# ==================== 请求/响应模型 ====================

class AnalyzeRequest(BaseModel):
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    prompt: str
    threshold: float = 0.25
    mask_threshold: float = 0.3
    return_masks: bool = True


class AnalyzeResponse(BaseModel):
    success: bool
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    boxes: Optional[List[List[float]]] = None
    scores: Optional[List[float]] = None
    masks: Optional[List] = None
    error: Optional[str] = None


class BatchAnalyzeRequest(BaseModel):
    image_paths: List[str]
    prompt: str
    threshold: float = 0.25
    mask_threshold: float = 0.3
    return_masks: bool = False


class BatchAnalyzeResponse(BaseModel):
    success: bool
    results: List[dict]
    total: int
    processed: int
    failed: int


# ==================== SAM3 模型封装 ====================

class SAM3ModelService:

    def __init__(self, model_path: str, device: str, image_base_path: str = ""):
        self.model_path = model_path
        self.device = device
        self.image_base_path = image_base_path
        self.model = None
        self.processor = None
        self._ready = False

    def load(self):
        from transformers import Sam3Processor, Sam3Model

        logger.info(f"正在加载模型: {self.model_path}")
        logger.info(f"设备: {self.device}")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型路径不存在: {self.model_path}")

        self.model = Sam3Model.from_pretrained(self.model_path).to(self.device)
        self.processor = Sam3Processor.from_pretrained(self.model_path)
        self._ready = True
        logger.info("模型加载完成")

    def unload(self):
        if self.model is not None:
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            self._ready = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("模型已卸载")

    @property
    def ready(self) -> bool:
        return self._ready

    def _load_image(self, image_path: str = None, image_base64: str = None) -> Image.Image:
        if image_base64:
            import base64
            image_data = base64.b64decode(image_base64)
            return Image.open(BytesIO(image_data)).convert("RGB")

        if not image_path:
            raise ValueError("必须提供 image_path 或 image_base64")

        if not image_path.startswith(('http://', 'https://', '/')):
            image_path = os.path.join(self.image_base_path, image_path)

        if image_path.startswith(('http://', 'https://')):
            resp = requests.get(image_path, timeout=30)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert("RGB")
        else:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片不存在: {image_path}")
            return Image.open(image_path).convert("RGB")

    def analyze(self, image_path=None, image_base64=None, prompt="",
                threshold=0.25, mask_threshold=0.3, return_masks=True) -> dict:
        if not self._ready:
            return {"success": False, "error": "模型未就绪"}

        try:
            img = self._load_image(image_path, image_base64)
            w, h = img.size

            inputs = self.processor(images=img, text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_instance_segmentation(
                outputs, threshold=threshold, mask_threshold=mask_threshold,
                target_sizes=[(h, w)]
            )[0]

            boxes = results["boxes"].cpu().numpy().tolist()
            scores = results["scores"].cpu().numpy().tolist()

            masks = None
            if return_masks and "masks" in results:
                masks_np = (results["masks"].cpu().numpy() > 0.5).astype(bool)
                masks = masks_np.tolist()

            return {
                "success": True,
                "image_width": w, "image_height": h,
                "boxes": boxes, "scores": scores, "masks": masks
            }

        except Exception as e:
            logger.error(f"分析失败: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    def analyze_batch(self, image_paths, prompt, threshold=0.25,
                      mask_threshold=0.3, return_masks=False) -> List[dict]:
        results = []
        for path in image_paths:
            result = self.analyze(image_path=path, prompt=prompt,
                                  threshold=threshold, mask_threshold=mask_threshold,
                                  return_masks=return_masks)
            result["image_path"] = path
            results.append(result)
        return results


# ==================== FastAPI 应用 ====================

model_service: Optional[SAM3ModelService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service

    cfg = load_service_config()
    model_path = cfg['model']['path']
    device = resolve_device(cfg['model'].get('device', 'auto'))
    image_base_path = cfg.get('image_base_path', '')

    model_service = SAM3ModelService(model_path, device, image_base_path)
    model_service.load()

    yield

    if model_service:
        model_service.unload()


app = FastAPI(
    title="SAM3 Model API",
    description="SAM3 模型 API 服务 - 支持图片分析和分割",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health_check():
    if model_service and model_service.ready:
        return {"status": "healthy", "ready": True}
    return {"status": "unhealthy", "ready": False}


@app.get("/info")
async def get_model_info():
    return {
        "model_name": "SAM3",
        "device": model_service.device if model_service else "unknown",
        "model_path": model_service.model_path if model_service else "unknown",
        "ready": model_service.ready if model_service else False
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_image(request: AnalyzeRequest):
    if not model_service or not model_service.ready:
        raise HTTPException(status_code=503, detail="模型未就绪")

    result = model_service.analyze(
        image_path=request.image_path, image_base64=request.image_base64,
        prompt=request.prompt, threshold=request.threshold,
        mask_threshold=request.mask_threshold, return_masks=request.return_masks
    )
    return AnalyzeResponse(**result)


@app.post("/analyze_batch", response_model=BatchAnalyzeResponse)
async def analyze_batch(request: BatchAnalyzeRequest):
    if not model_service or not model_service.ready:
        raise HTTPException(status_code=503, detail="模型未就绪")

    results = model_service.analyze_batch(
        image_paths=request.image_paths, prompt=request.prompt,
        threshold=request.threshold, mask_threshold=request.mask_threshold,
        return_masks=request.return_masks
    )
    processed = sum(1 for r in results if r.get('success'))
    failed = len(results) - processed

    return BatchAnalyzeResponse(
        success=failed == 0, results=results,
        total=len(results), processed=processed, failed=failed
    )


# ==================== 启动入口 ====================

def main():
    parser = argparse.ArgumentParser(description="SAM3 Model API Service")
    parser.add_argument("--host", default=None, help="服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    args = parser.parse_args()

    cfg = load_service_config()
    host = args.host or cfg['server']['host']
    port = args.port or cfg['server']['port']

    logger.info(f"SAM3 API 服务启动: http://{host}:{port}")

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
