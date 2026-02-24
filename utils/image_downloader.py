"""
通用图片下载工具
用于从远程 URL 下载图片到本地，以及图片与 base64 之间的转换
"""
import os
import base64
import requests
import tempfile
import shutil
import cv2
import numpy as np
from typing import List, Tuple, Optional
from utils.logger import get_logger

logger = get_logger('ImageDownloader')


def download_image(url: str, save_path: str, timeout: int = 30) -> bool:
    try:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        if os.path.exists(save_path):
            logger.debug(f"下载成功: {os.path.basename(save_path)}")
            return True
        else:
            logger.warning("下载失败: 文件未保存")
            return False

    except requests.exceptions.Timeout:
        logger.warning(f"下载超时: {url}")
        return False
    except requests.exceptions.RequestException as e:
        logger.error(f"下载失败: {url} - {e}")
        return False
    except Exception as e:
        logger.error(f"下载异常: {e}", exc_info=True)
        return False


def download_images_batch(
    image_paths: List[str],
    base_url: str = "",
    output_dir: Optional[str] = None
) -> Tuple[List[str], Optional[str]]:
    temp_dir = None
    if output_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="image_downloads_")
        output_dir = temp_dir
    else:
        os.makedirs(output_dir, exist_ok=True)

    local_paths = []

    for img_path in image_paths:
        if img_path.startswith(('http://', 'https://')):
            full_url = img_path
        else:
            if base_url:
                if base_url.endswith('/'):
                    full_url = base_url + img_path
                else:
                    full_url = os.path.join(base_url, img_path).replace('\\', '/')
            else:
                full_url = img_path

        if full_url.startswith(('http://', 'https://')):
            filename = os.path.basename(img_path)
            local_path = os.path.join(output_dir, filename)

            success = download_image(full_url, local_path)
            if not success:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                raise RuntimeError(f"图片下载失败: {full_url}")

            local_paths.append(local_path)

        else:
            if not os.path.exists(full_url):
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                raise FileNotFoundError(f"本地图片不存在: {full_url}")

            local_paths.append(full_url)

    return local_paths, temp_dir


def cleanup_temp_dir(temp_dir: Optional[str]):
    if temp_dir and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
        logger.debug(f"临时目录已清理: {temp_dir}")


def image_to_base64(image_path: str, base_url: str = "") -> str:
    """
    将图片转为 base64 字符串（支持 URL、相对路径、绝对路径）

    Args:
        image_path: 图片路径或 URL
        base_url: 基础 URL（用于拼接相对路径）

    Returns:
        base64 编码的图片字符串
    """
    # 构造完整路径
    if image_path.startswith(('http://', 'https://')):
        full_url = image_path
    elif base_url and not os.path.isabs(image_path):
        if base_url.endswith('/'):
            full_url = base_url + image_path
        else:
            full_url = base_url + '/' + image_path
    else:
        full_url = image_path

    # 从 URL 下载
    if full_url.startswith(('http://', 'https://')):
        response = requests.get(full_url, timeout=30)
        response.raise_for_status()
        return base64.b64encode(response.content).decode('utf-8')

    # 从本地文件读取
    if not os.path.exists(full_url):
        raise FileNotFoundError(f"图片不存在: {full_url}")

    with open(full_url, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def cv_image_to_base64(image_cv: np.ndarray, fmt: str = '.jpg') -> str:
    """
    将 OpenCV BGR 图像编码为 base64 字符串

    Args:
        image_cv: OpenCV BGR 格式的图像 (numpy array)
        fmt: 编码格式，默认 '.jpg'

    Returns:
        base64 编码的图片字符串
    """
    success, buffer = cv2.imencode(fmt, image_cv)
    if not success:
        raise ValueError("图像编码失败")
    return base64.b64encode(buffer).decode('utf-8')
