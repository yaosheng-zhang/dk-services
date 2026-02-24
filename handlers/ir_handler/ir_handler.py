import hashlib
import json
import os
import base64
import cv2
import numpy as np
import requests
import threading
from datetime import datetime
from ..base_handler import MessageHandler
from utils import image_to_base64
from utils.logger import log_duration


class IRHandler(MessageHandler):
    """红外(IR)与可见光(RGB)图像配准服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        api_host = self.get_service_config('api.host', '127.0.0.1')
        api_port = self.get_service_config('api.port', 8002)
        self.api_url = f"http://{api_host}:{api_port}"
        self.api_timeout = self.get_service_config('api.timeout', 120)

        self.output_dir = self.get_service_config('output_dir', './results_ir')
        os.makedirs(self.output_dir, exist_ok=True)

        self.cache_file = os.path.join(self.output_dir, "ir_cache_registry.json")
        self.cache = self._load_cache()

        self.locks_dict_lock = threading.Lock()
        self.task_locks = {}
        self.processing_tasks = set()

        self.oss_uploader = self.create_oss_uploader()

        self.logger.info(f"初始化完成 | RoMa API: {self.api_url} | 缓存: {len(self.cache)} 条")

    def check_api_ready(self):
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "RoMa API 就绪"
            return False, f"RoMa API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"RoMa API 无法连接: {self.api_url}"
        except Exception as e:
            return False, f"RoMa API 检查失败: {e}"

    def _load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"加载缓存文件失败: {e}")
        return {}

    def _save_cache(self, key, data):
        self.cache[key] = data
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.cache, f, indent=4, ensure_ascii=False)
        except Exception as e:
            self.logger.warning(f"更新缓存文件失败: {e}")

    def _generate_cache_key(self, rgb_path, ir_path, alpha):
        content = f"{rgb_path}_{ir_path}_{alpha}"
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def _get_task_lock(self, cache_key):
        if cache_key in self.task_locks:
            return self.task_locks[cache_key]
        with self.locks_dict_lock:
            if cache_key not in self.task_locks:
                self.task_locks[cache_key] = threading.Lock()
            return self.task_locks[cache_key]

    def _release_task_lock(self, cache_key):
        with self.locks_dict_lock:
            if cache_key in self.task_locks:
                del self.task_locks[cache_key]

    def should_enqueue(self, data):
        rgb_image = data.get("rgb_image")
        ir_image = data.get("ir_image")
        alpha = data.get("alpha", 1)

        if not rgb_image or not ir_image:
            return False, "缺少必需参数: rgb_image 或 ir_image", None

        cache_key = self._generate_cache_key(rgb_image, ir_image, alpha)

        if cache_key in self.cache:
            cached_data = self.cache[cache_key].copy()
            cached_data["cached"] = True
            return False, "cache_hit", cached_data

        with self.locks_dict_lock:
            if cache_key in self.processing_tasks:
                return False, "该配准任务正在处理中", None

        return True, None, None

    def on_message(self, dev_id, data, publish):
        try:
            rgb_image = data.get("rgb_image")
            ir_image = data.get("ir_image")
            alpha = data.get("alpha", 1)

            if not rgb_image or not ir_image:
                self._publish_error(dev_id, "参数缺失", publish)
                return

            cache_key = self._generate_cache_key(rgb_image, ir_image, alpha)
            if cache_key in self.cache:
                self.logger.info(f"命中缓存: {cache_key}")
                cached_data = self.cache[cache_key].copy()
                cached_data["cached"] = True
                publish(topic=self.get_response_topic(dev_id), data=cached_data)
                return

            task_lock = self._get_task_lock(cache_key)
            if not task_lock.acquire(blocking=False):
                self._publish_error(dev_id, "任务处理中，请勿重复提交", publish)
                return

            with self.locks_dict_lock:
                self.processing_tasks.add(cache_key)

            try:
                if cache_key in self.cache:
                    publish(topic=self.get_response_topic(dev_id), data=self.cache[cache_key])
                    return

                self._record_task_start()
                self._process_ir_task(dev_id, rgb_image, ir_image, alpha, cache_key, publish)
            finally:
                task_lock.release()
                with self.locks_dict_lock:
                    self.processing_tasks.discard(cache_key)
                self._release_task_lock(cache_key)

        except Exception as e:
            self.logger.error(f"处理异常: {e}", exc_info=True)
            self._publish_error(dev_id, f"IR 处理异常: {str(e)}", publish)
            self._record_task_failure()

    def _process_ir_task(self, dev_id, rgb_image, ir_image, alpha, cache_key, publish):
        try:
            # 图片转 base64
            base_url = self.get_service_config('image_base_url', '') or ""
            with log_duration(self.logger, "图片转 base64"):
                rgb_base64 = image_to_base64(rgb_image, base_url)
                ir_base64 = image_to_base64(ir_image, base_url)

            # 调用 RoMa API（base64 传输）
            payload = {
                "rgb_base64": rgb_base64,
                "ir_base64": ir_base64,
                "alpha": alpha
            }

            with log_duration(self.logger, "RoMa API 调用"):
                response = requests.post(f"{self.api_url}/overlay", json=payload, timeout=self.api_timeout)
                response.raise_for_status()
                api_res = response.json()

            if api_res.get("status") != "success":
                raise Exception(api_res.get("detail", "API 推理失败"))

            # 解码结果图并保存到本地
            result_base64 = api_res.get("result_base64")
            output_filename = f"overlay_{cache_key}.jpg"
            output_local_path = os.path.join(self.output_dir, output_filename)

            result_data = base64.b64decode(result_base64)
            result_img = cv2.imdecode(np.frombuffer(result_data, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(output_local_path, result_img)

            # 上传到 OSS
            oss_url = None
            if self.oss_uploader.is_available():
                oss_relative_path = f"ir_results/{output_filename}"
                oss_url = self.oss_uploader.upload_file(output_local_path, oss_relative_path)

            response_data = {
                "success": True,
                "rgb_image": rgb_image,
                "ir_image": ir_image,
                "alpha": alpha,
                "oss_path": oss_url,
                "local_path": output_local_path,
                "timestamp": datetime.now().isoformat(),
                "cached": False
            }

            self._save_cache(cache_key, response_data)
            publish(topic=self.get_response_topic(dev_id), data=response_data)
            self._record_task_success()

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"IR 配准处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _publish_error(self, dev_id, error_msg, publish):
        publish(
            topic=self.get_response_topic(dev_id),
            data={"success": False, "error": error_msg, "timestamp": datetime.now().isoformat()}
        )
