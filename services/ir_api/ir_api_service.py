# services/ir_api/ir_api_service.py
"""
IR-RGB 红外可见光配准 API 服务
基于 RoMaV2 模型实现红外与可见光图像的配准融合
"""
import os
import sys
import yaml
import base64
import logging
import argparse
import tempfile

import cv2
import torch
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from typing import Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger('IR-API')

# 将项目根目录加入 sys.path (romav2 模块可能需要)
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(os.path.dirname(current_dir))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from romav2 import RoMaV2


# ==================== 配置加载 ====================

def load_service_config():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ==================== 模型封装 ====================

class IRRGBAligner:
    def __init__(self):
        logger.info("正在初始化 RoMaV2 模型...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RoMaV2()
        self.model.eval()
        logger.info(f"模型加载完成，运行设备: {self.device}")

    def process(self, rgb_base64: str, ir_base64: str,
                ir_alpha: float = 0.5, expand_ratio: float = 1.0,
                manual_offset: Tuple[int, int] = (0, 0)) -> str:
        """
        配准融合，接收 base64 图片，返回结果图 base64

        Args:
            rgb_base64: RGB 图片 base64
            ir_base64: IR 图片 base64
            ir_alpha: 融合透明度
            expand_ratio: 扩展比例
            manual_offset: 手动偏移

        Returns:
            结果图的 base64 字符串
        """
        # 解码 base64 为 numpy
        rgb_data = base64.b64decode(rgb_base64)
        ir_data = base64.b64decode(ir_base64)
        img_rgb = cv2.imdecode(np.frombuffer(rgb_data, np.uint8), cv2.IMREAD_COLOR)
        img_ir = cv2.imdecode(np.frombuffer(ir_data, np.uint8), cv2.IMREAD_COLOR)

        if img_rgb is None or img_ir is None:
            raise ValueError("无法解析图像数据")

        h_rgb, w_rgb = img_rgb.shape[:2]
        h_ir, w_ir = img_ir.shape[:2]

        # RoMaV2.match() 需要文件路径，保存到临时文件
        temp_dir = tempfile.mkdtemp(prefix="ir_api_")
        try:
            rgb_tmp = os.path.join(temp_dir, "rgb.jpg")
            ir_tmp = os.path.join(temp_dir, "ir.jpg")
            cv2.imwrite(rgb_tmp, img_rgb)
            cv2.imwrite(ir_tmp, img_ir)

            with torch.no_grad():
                preds = self.model.match(rgb_tmp, ir_tmp)
                matches, _, _, _ = self.model.sample(preds, 8000)
        finally:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)

        kpts_rgb, kpts_ir = self.model.to_pixel_coordinates(matches, h_rgb, w_rgb, h_ir, w_ir)
        kpts_rgb_np = kpts_rgb.cpu().numpy()
        kpts_ir_np = kpts_ir.cpu().numpy()

        M, inliers = cv2.estimateAffinePartial2D(kpts_ir_np, kpts_rgb_np,
                                                  method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0)
        if M is None:
            raise ValueError("配准失败：相似变换矩阵计算失败")

        M[0, 2] += manual_offset[0]
        M[1, 2] += manual_offset[1]

        if expand_ratio != 1.0:
            center_ir = np.array([w_ir / 2, h_ir / 2, 1])
            center_in_rgb = M @ center_ir
            S = cv2.getRotationMatrix2D((center_in_rgb[0], center_in_rgb[1]), 0, expand_ratio)
            M_ext = np.vstack([M, [0, 0, 1]])
            S_ext = np.vstack([S, [0, 0, 1]])
            M = (S_ext @ M_ext)[:2, :]

        ir_warped = cv2.warpAffine(img_ir, M, (w_rgb, h_rgb), flags=cv2.INTER_LINEAR)

        ir_mask = np.ones((h_ir, w_ir), dtype=np.uint8) * 255
        warped_mask = cv2.warpAffine(ir_mask, M, (w_rgb, h_rgb))

        kernel = np.ones((3, 3), np.uint8)
        warped_mask = cv2.dilate(warped_mask, kernel, iterations=1)

        mask_f = cv2.cvtColor(warped_mask, cv2.COLOR_GRAY2BGR).astype(float) / 255.0
        img_rgb_f = img_rgb.astype(float)
        ir_warped_f = ir_warped.astype(float)

        blend = img_rgb_f * (1 - ir_alpha * mask_f) + ir_warped_f * (ir_alpha * mask_f)
        result = np.clip(blend, 0, 255).astype(np.uint8)

        corners_ir = np.array([[0, 0, 1], [w_ir, 0, 1], [w_ir, h_ir, 1], [0, h_ir, 1]], dtype='float32').T
        corners_in_rgb = (M @ corners_ir).T
        cv2.polylines(result, [np.int32(corners_in_rgb)], True, (0, 255, 0), 2, cv2.LINE_AA)

        # 编码结果为 base64
        _, buffer = cv2.imencode('.jpg', result)
        result_base64 = base64.b64encode(buffer).decode('utf-8')

        logger.info(f"配准成功，内点数: {np.sum(inliers)}")
        return result_base64


# ==================== FastAPI ====================

aligner = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global aligner
    aligner = IRRGBAligner()
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="IR-RGB Align API", lifespan=lifespan)


class OverlayRequest(BaseModel):
    rgb_base64: str
    ir_base64: str
    alpha: float = 0.5
    expand_ratio: float = 1.0
    manual_offset: Tuple[int, int] = (0, 0)


@app.post("/overlay")
async def create_overlay(request: OverlayRequest):
    if aligner is None:
        raise HTTPException(status_code=503, detail="模型未就绪")
    try:
        result_base64 = aligner.process(
            rgb_base64=request.rgb_base64, ir_base64=request.ir_base64,
            ir_alpha=request.alpha,
            expand_ratio=request.expand_ratio, manual_offset=request.manual_offset
        )
        return {"status": "success", "result_base64": result_base64}
    except Exception as e:
        logger.error(f"配准失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    if aligner is not None:
        return {"status": "healthy", "ready": True}
    return {"status": "unhealthy", "ready": False}


# ==================== 启动入口 ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IR-RGB Align API Service")
    parser.add_argument("--host", default=None, help="服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    args = parser.parse_args()

    cfg = load_service_config()
    host = args.host or cfg['server']['host']
    port = args.port or cfg['server']['port']

    logger.info(f"IR-RGB API 服务启动: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False)
