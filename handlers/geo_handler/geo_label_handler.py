# handlers/geo_handler/geo_label_handler.py
"""地理标注服务处理器 - 通过 SAM3 API 检测目标并计算 GPS 坐标"""
import requests
import numpy as np
from ..base_handler import MessageHandler
from .geo_utils import GeoCalculator
from datetime import datetime
from utils import image_to_base64
from utils.logger import log_duration


class GeoLabelHandler(MessageHandler):
    """地理标注服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        api_host = self.get_service_config('api.host', '127.0.0.1')
        api_port = self.get_service_config('api.port', 8100)
        self.api_url = f"http://{api_host}:{api_port}"
        self.api_timeout = self.get_service_config('api.timeout', 30)

        self.logger.info(f"初始化完成 | SAM3 API: {self.api_url}")

    def check_api_ready(self):
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "SAM3 API 就绪"
            return False, f"SAM3 API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"SAM3 API 无法连接: {self.api_url}"
        except Exception as e:
            return False, f"SAM3 API 检查失败: {e}"

    def _call_sam3(self, image_base64, prompt, threshold=0.25, mask_threshold=0.3, return_masks=True):
        """调用 SAM3 API（通过 base64 传输图片）"""
        try:
            response = requests.post(
                f"{self.api_url}/analyze",
                json={
                    'image_base64': image_base64,
                    'prompt': prompt,
                    'threshold': threshold,
                    'mask_threshold': mask_threshold,
                    'return_masks': return_masks,
                },
                timeout=self.api_timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            self.logger.error(f"SAM3 API 调用失败: {e}")
            return {"success": False, "error": str(e)}

    def on_message(self, dev_id, data, publish):
        threshold = self.get_service_config('inference.threshold', 0.25)
        mask_threshold = self.get_service_config('inference.mask_threshold', 0.3)

        prompt = data.get("prompt", "")
        files = data.get("files", [])
        if not files:
            self._record_task_failure()
            return

        base_path = self.get_service_config('image_base_url', '') or ""
        success_count = 0

        for i, path in enumerate(files, 1):
            try:
                img_base64 = image_to_base64(path, base_path)
            except Exception as e:
                self.logger.warning(f"图片转 base64 失败: {path} - {e}")
                continue

            with log_duration(self.logger, f"SAM3 推理 [{i}/{len(files)}]"):
                result = self._call_sam3(
                    image_base64=img_base64,
                    prompt=prompt,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    return_masks=True
                )

            if not result.get("success", False):
                self.logger.warning(f"推理失败: {path}")
                continue

            success_count += 1
            geo = GeoCalculator(base_path, path)
            objects = []

            masks = result.get("masks")
            if masks is None:
                masks = [None] * len(result["boxes"])

            for idx, (box, score, mask) in enumerate(zip(result["boxes"], result["scores"], masks), 1):
                x0, y0, x1, y1 = box

                if mask is not None:
                    mask_arr = np.array(mask, dtype=bool)
                    if np.any(mask_arr):
                        ys, xs = np.where(mask_arr)
                        foot_x = np.mean(xs)
                        foot_y = np.mean(ys)
                    else:
                        foot_x = (x0 + x1) / 2
                        foot_y = (y0 + y1) / 2
                else:
                    foot_x = (x0 + x1) / 2
                    foot_y = (y0 + y1) / 2

                lat, lon = geo.pixel_to_gps(foot_x, foot_y)

                obj_data = {
                    "id": idx,
                    "confidence": round(float(score), 3),
                    "bbox": [round(float(x), 1) for x in box],
                    "pixel_center": [round(foot_x, 1), round(foot_y, 1)],
                    "geolocation": None
                }

                if lat is not None and lon is not None:
                    obj_data["geolocation"] = {
                        "latitude": round(lat, 8),
                        "longitude": round(lon, 8),
                        "altitude_m": round(geo.meta.get("alt", 0), 1),
                        "is_mask_precise": (mask is not None)
                    }

                objects.append(obj_data)

            publish(
                topic=self.get_response_topic(dev_id),
                data={
                    "image_path": path,
                    "prompt": prompt,
                    "objects": objects,
                    "total_objects": len(objects),
                    "is_geo_valid": geo.valid,
                    "timestamp": datetime.now().isoformat()
                }
            )

        if success_count > 0:
            self._record_task_success()
        else:
            self._record_task_failure()
