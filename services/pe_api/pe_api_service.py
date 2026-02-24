# services/pe_api/pe_api_service.py
"""
PE (Perceptual Encoder) 模型 API 服务

将 PE 模型封装为 FastAPI 服务，支持:
- 特征提取
- 语义相似度计算
- 变化检测 mask 比较
"""

import os
import sys
import argparse
import logging
import yaml
from typing import List, Optional, Tuple
from contextlib import asynccontextmanager

import torch
import numpy as np
import cv2
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# 将项目根目录加入 sys.path (PE 模型代码在 perception_models/ 下)
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger('PE-API')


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

class ExtractRequest(BaseModel):
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    masks: Optional[List] = None


class ExtractResponse(BaseModel):
    success: bool
    features: Optional[List[List[float]]] = None
    global_feature: Optional[List[float]] = None
    error: Optional[str] = None


class SimilarityRequest(BaseModel):
    features1: List[List[float]]
    features2: List[List[float]]


class SimilarityResponse(BaseModel):
    success: bool
    similarity_matrix: Optional[List[List[float]]] = None
    error: Optional[str] = None


class CompareMasksRequest(BaseModel):
    image1_path: str
    image2_path: str
    masks1: List
    masks2: List
    sem_dist_thresh: float = 0.2


class CompareMasksResponse(BaseModel):
    success: bool
    matches: Optional[List[Tuple[int, int, float]]] = None
    unmatched_1: Optional[List[int]] = None
    unmatched_2: Optional[List[int]] = None
    changed_count: Optional[int] = None
    error: Optional[str] = None


# ==================== PE 模型封装 ====================

class PEModelService:

    def __init__(self, model_path: str, device: str, image_base_path: str = ""):
        self.model_path = model_path
        self.device = device
        self.image_base_path = image_base_path
        self.model = None
        self.preprocess = None
        self._ready = False

    def load(self):
        try:
            import core.vision_encoder.pe as pe
            import core.vision_encoder.transforms as transforms
        except ImportError:
            logger.error("PE 模块未找到，请确保 perception_models/core 在 sys.path 中")
            raise ImportError("PE 模块不可用")

        logger.info(f"正在加载模型: {self.model_path}")
        logger.info(f"设备: {self.device}")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型路径不存在: {self.model_path}")

        self.model = pe.VisionTransformer.from_config(
            "PE-Core-L14-336", pretrained=False, checkpoint_path=self.model_path
        ).to(self.device).eval()

        self.preprocess = transforms.get_image_transform(224)
        self._ready = True
        logger.info("模型加载完成")

    def unload(self):
        if self.model is not None:
            del self.model
            del self.preprocess
            self.model = None
            self.preprocess = None
            self._ready = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("模型已卸载")

    @property
    def ready(self) -> bool:
        return self._ready

    def _load_image(self, image_path: str) -> np.ndarray:
        if not image_path.startswith(('http://', 'https://', '/')):
            image_path = os.path.join(self.image_base_path, image_path)

        if image_path.startswith(('http://', 'https://')):
            import requests
            from io import BytesIO
            resp = requests.get(image_path, timeout=30)
            resp.raise_for_status()
            img_array = np.frombuffer(resp.content, np.uint8)
            return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        else:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片不存在: {image_path}")
            return cv2.imread(image_path)

    def _load_image_base64(self, image_base64: str) -> np.ndarray:
        import base64
        img_data = base64.b64decode(image_base64)
        img_array = np.frombuffer(img_data, np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    def extract_features(self, image_path: str = None, image_base64: str = None,
                         masks: Optional[List] = None) -> dict:
        if not self._ready:
            return {"success": False, "error": "模型未就绪"}

        try:
            from PIL import Image

            if image_base64:
                img_cv = self._load_image_base64(image_base64)
            elif image_path:
                img_cv = self._load_image(image_path)
            else:
                return {"success": False, "error": "必须提供 image_path 或 image_base64"}

            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)

            features = []

            if masks:
                for mask in masks:
                    mask_np = np.array(mask, dtype=bool)
                    ys, xs = np.where(mask_np)
                    if len(ys) == 0:
                        features.append([0.0] * 768)
                        continue

                    y0, y1 = ys.min(), ys.max()
                    x0, x1 = xs.min(), xs.max()
                    crop = img_pil.crop((x0, y0, x1, y1))

                    crop_tensor = self.preprocess(crop).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        feat = self.model(crop_tensor)
                    features.append(feat.cpu().numpy().flatten().tolist())
            else:
                img_tensor = self.preprocess(img_pil).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    global_feat = self.model(img_tensor)
                features.append(global_feat.cpu().numpy().flatten().tolist())

            return {
                "success": True,
                "features": features,
                "global_feature": features[0] if len(features) == 1 else None
            }

        except Exception as e:
            logger.error(f"特征提取失败: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    def compute_similarity(self, features1, features2) -> dict:
        try:
            f1 = np.array(features1)
            f2 = np.array(features2)
            f1_norm = f1 / (np.linalg.norm(f1, axis=1, keepdims=True) + 1e-8)
            f2_norm = f2 / (np.linalg.norm(f2, axis=1, keepdims=True) + 1e-8)
            similarity = np.dot(f1_norm, f2_norm.T)
            return {"success": True, "similarity_matrix": similarity.tolist()}
        except Exception as e:
            logger.error(f"相似度计算失败: {e}")
            return {"success": False, "error": str(e)}

    def compare_masks(self, image1_path, image2_path, masks1, masks2, sem_dist_thresh=0.2) -> dict:
        if not self._ready:
            return {"success": False, "error": "模型未就绪"}

        try:
            result1 = self.extract_features(image_path=image1_path, masks=masks1)
            if not result1["success"]:
                return result1
            result2 = self.extract_features(image_path=image2_path, masks=masks2)
            if not result2["success"]:
                return result2

            sim_result = self.compute_similarity(result1["features"], result2["features"])
            if not sim_result["success"]:
                return sim_result

            similarity = np.array(sim_result["similarity_matrix"])

            from scipy.optimize import linear_sum_assignment
            cost = 1 - similarity
            row_ind, col_ind = linear_sum_assignment(cost)

            matches = []
            unmatched_1 = set(range(len(masks1)))
            unmatched_2 = set(range(len(masks2)))

            for i, j in zip(row_ind, col_ind):
                sim = similarity[i, j]
                dist = 1 - sim
                if dist < sem_dist_thresh:
                    matches.append((int(i), int(j), float(sim)))
                    unmatched_1.discard(i)
                    unmatched_2.discard(j)

            return {
                "success": True,
                "matches": matches,
                "unmatched_1": list(unmatched_1),
                "unmatched_2": list(unmatched_2),
                "changed_count": len(unmatched_1) + len(unmatched_2)
            }

        except Exception as e:
            logger.error(f"掩码比较失败: {e}", exc_info=True)
            return {"success": False, "error": str(e)}


# ==================== FastAPI 应用 ====================

model_service: Optional[PEModelService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service

    cfg = load_service_config()
    model_path = cfg['model']['path']
    device = resolve_device(cfg['model'].get('device', 'auto'))
    image_base_path = cfg.get('image_base_path', '')

    if model_path and os.path.exists(model_path):
        model_service = PEModelService(model_path, device, image_base_path)
        try:
            model_service.load()
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            model_service = None
    else:
        logger.warning(f"PE 模型路径不存在: {model_path}")

    yield

    if model_service:
        model_service.unload()


app = FastAPI(
    title="PE Model API",
    description="PE (Perceptual Encoder) 模型 API 服务",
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
        "model_name": "PE-Core-L14-336",
        "device": model_service.device if model_service else "unknown",
        "model_path": model_service.model_path if model_service else "unknown",
        "ready": model_service.ready if model_service else False
    }


@app.post("/extract", response_model=ExtractResponse)
async def extract_features(request: ExtractRequest):
    if not model_service or not model_service.ready:
        raise HTTPException(status_code=503, detail="模型未就绪")
    result = model_service.extract_features(
        image_path=request.image_path,
        image_base64=request.image_base64,
        masks=request.masks
    )
    return ExtractResponse(**result)


@app.post("/similarity", response_model=SimilarityResponse)
async def compute_similarity(request: SimilarityRequest):
    if not model_service:
        raise HTTPException(status_code=503, detail="服务未就绪")
    result = model_service.compute_similarity(request.features1, request.features2)
    return SimilarityResponse(**result)


@app.post("/compare_masks", response_model=CompareMasksResponse)
async def compare_masks(request: CompareMasksRequest):
    if not model_service or not model_service.ready:
        raise HTTPException(status_code=503, detail="模型未就绪")
    result = model_service.compare_masks(
        image1_path=request.image1_path, image2_path=request.image2_path,
        masks1=request.masks1, masks2=request.masks2,
        sem_dist_thresh=request.sem_dist_thresh
    )
    return CompareMasksResponse(**result)


# ==================== 启动入口 ====================

def main():
    parser = argparse.ArgumentParser(description="PE Model API Service")
    parser.add_argument("--host", default=None, help="服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    args = parser.parse_args()

    cfg = load_service_config()
    host = args.host or cfg['server']['host']
    port = args.port or cfg['server']['port']

    logger.info(f"PE API 服务启动: http://{host}:{port}")

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
