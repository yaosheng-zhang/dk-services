# services/sharp_api/sharp_api_service.py
"""
Sharp ML 3D Gaussian Splatting REST API 服务
从本目录 config.yaml 读取配置，执行预测并返回结果路径
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import subprocess
import os
import base64
import glob as glob_mod
import shutil
import tempfile
import uuid
import yaml
from typing import List, Optional
from datetime import datetime
import logging
import uvicorn

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s - %(message)s')
logger = logging.getLogger('Sharp-API')


# ==================== 配置加载 ====================

def load_service_config():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


_service_config = None


def get_config():
    global _service_config
    if _service_config is None:
        _service_config = load_service_config()
    return _service_config


# ==================== 请求/响应模型 ====================

class ImageData(BaseModel):
    filename: str
    data_base64: str


class OutputFile(BaseModel):
    filename: str
    data_base64: str


class PredictRequest(BaseModel):
    input_images: List[ImageData]


class PredictResponse(BaseModel):
    success: bool
    task_id: str
    output_files: Optional[List[OutputFile]] = None
    error: Optional[str] = None
    timestamp: str


# ==================== 工具函数 ====================

def get_conda_info(config_path):
    env_path = os.path.normpath(config_path)

    if env_path.endswith("python"):
        bin_dir = os.path.dirname(env_path)
        env_root = os.path.dirname(bin_dir)
    else:
        env_root = env_path
        bin_dir = os.path.join(env_root, "bin")

    env_name = os.path.basename(env_root)
    envs_dir = os.path.dirname(env_root)
    conda_base = os.path.dirname(envs_dir)
    conda_sh = os.path.join(conda_base, "etc", "profile.d", "conda.sh")

    return conda_sh, env_name, bin_dir


# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="Sharp ML API",
    description="3D Gaussian Splatting API 服务",
    version="1.0.0"
)


@app.on_event("startup")
async def startup_event():
    cfg = get_config()
    logger.info("=" * 70)
    logger.info("Sharp ML API 服务启动")

    python_path = cfg['sharp']['python_path']
    try:
        conda_sh, env_name, _ = get_conda_info(python_path)
        logger.info(f"配置路径: {python_path}")
        logger.info(f"推导环境名: {env_name}")
        logger.info(f"Conda 脚本: {conda_sh}")

        if not os.path.exists(conda_sh):
            logger.warning(f"找不到 {conda_sh}，Shell 激活模式可能失败")
    except Exception as e:
        logger.warning(f"路径解析失败: {e}")

    logger.info(f"输出目录: {cfg['sharp']['output_dir']}")
    logger.info("=" * 70)


@app.get("/")
async def root():
    return {"service": "Sharp ML API", "status": "running", "version": "1.0.0"}


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictResponse)
async def predict_gaussian_splatting(request: PredictRequest):
    cfg = get_config()
    task_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().isoformat()
    python_path = cfg['sharp']['python_path']
    output_base_dir = cfg['sharp']['output_dir']
    predict_timeout = cfg['sharp'].get('predict_timeout', 600)

    logger.info(f"[Task {task_id}] 收到预测请求，图片数量: {len(request.input_images)}")

    temp_input_dir = None
    output_dir = None

    try:
        # 解码 base64 图片并保存到临时输入目录
        temp_input_dir = tempfile.mkdtemp(prefix=f"sharp_input_{task_id}_")
        for img_data in request.input_images:
            img_bytes = base64.b64decode(img_data.data_base64)
            img_path = os.path.join(temp_input_dir, img_data.filename)
            with open(img_path, 'wb') as f:
                f.write(img_bytes)

        # 输出目录
        output_dir = os.path.join(output_base_dir, f"task_{task_id}")
        os.makedirs(output_dir, exist_ok=True)

        # Shell 命令
        conda_sh, env_name, bin_dir = get_conda_info(python_path)
        if not os.path.exists(conda_sh):
            raise FileNotFoundError(f"无法找到 Conda 初始化脚本: {conda_sh}")

        real_cmd = f"sharp predict -i {temp_input_dir} -o {output_dir}"
        full_shell_cmd = f"source {conda_sh} && conda activate {env_name} && {real_cmd}"

        logger.info(f"[Task {task_id}] Shell 执行: {full_shell_cmd}")

        result = subprocess.run(
            full_shell_cmd, shell=True, executable="/bin/bash",
            capture_output=True, text=True, timeout=predict_timeout
        )

        if result.returncode != 0:
            logger.error(f"[Task {task_id}] Sharp 命令失败 (Code: {result.returncode})")
            logger.error(f"STDERR: {result.stderr}")
            shutil.rmtree(temp_input_dir, ignore_errors=True)
            return PredictResponse(success=False, task_id=task_id,
                                   error=f"Sharp 预测失败: {result.stderr}", timestamp=timestamp)

        logger.info(f"[Task {task_id}] Sharp 预测成功")
        shutil.rmtree(temp_input_dir, ignore_errors=True)

        # 读取输出文件并编码为 base64
        output_files = []
        for file_path in glob_mod.glob(os.path.join(output_dir, "*")):
            if os.path.isfile(file_path):
                with open(file_path, 'rb') as f:
                    file_base64 = base64.b64encode(f.read()).decode('utf-8')
                output_files.append(OutputFile(
                    filename=os.path.basename(file_path),
                    data_base64=file_base64
                ))

        logger.info(f"[Task {task_id}] 输出文件数: {len(output_files)}")

        return PredictResponse(success=True, task_id=task_id,
                               output_files=output_files, timestamp=timestamp)

    except subprocess.TimeoutExpired:
        logger.error(f"[Task {task_id}] Sharp 命令执行超时")
        if temp_input_dir and os.path.exists(temp_input_dir):
            shutil.rmtree(temp_input_dir, ignore_errors=True)
        return PredictResponse(success=False, task_id=task_id,
                               error=f"预测超时（超过 {predict_timeout} 秒）", timestamp=timestamp)

    except Exception as e:
        logger.error(f"[Task {task_id}] 预测失败: {e}", exc_info=True)
        if temp_input_dir and os.path.exists(temp_input_dir):
            shutil.rmtree(temp_input_dir, ignore_errors=True)
        return PredictResponse(success=False, task_id=task_id,
                               error=f"预测失败: {str(e)}", timestamp=timestamp)


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sharp ML API Service")
    parser.add_argument("--host", default=None, help="服务监听地址")
    parser.add_argument("--port", type=int, default=None, help="服务端口")
    args = parser.parse_args()

    cfg = get_config()
    host = args.host or cfg['server']['host']
    port = args.port or cfg['server']['port']

    logger.info(f"Sharp ML API 服务启动: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
