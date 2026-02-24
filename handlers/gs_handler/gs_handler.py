import hashlib
import json
import os
import base64
import subprocess
import requests
import threading
from datetime import datetime
from ..base_handler import MessageHandler
from utils import image_to_base64
from utils.logger import log_duration


class GSHandler(MessageHandler):
    """Gaussian Splatting 服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        # Sharp API 配置
        api_host = self.get_service_config('api.host', '127.0.0.1')
        api_port = self.get_service_config('api.port', 8000)
        self.api_url = f"http://{api_host}:{api_port}"
        self.api_timeout = self.get_service_config('api.timeout', 600)

        # 输出目录
        self.output_dir = self.get_service_config('output_dir', './results_gs')
        os.makedirs(self.output_dir, exist_ok=True)

        # 缓存
        self.cache_file = os.path.join(self.output_dir, "gs_cache_registry.json")
        self.cache = self._load_cache()

        # 并发控制
        self.locks_dict_lock = threading.Lock()
        self.task_locks = {}
        self.processing_tasks = set()

        # OSS 上传器
        self.oss_uploader = self.create_oss_uploader()

        self.logger.info(f"初始化完成 | Sharp API: {self.api_url} | 缓存: {len(self.cache)} 条")

    def check_api_ready(self):
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "Sharp API 就绪"
            return False, f"Sharp API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"Sharp API 无法连接: {self.api_url}"
        except Exception as e:
            return False, f"Sharp API 检查失败: {e}"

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

    def _generate_cache_key(self, image_paths):
        normalized_paths = sorted([str(p) for p in image_paths])
        content = ",".join(normalized_paths)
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
        input_images = data.get("input_images", [])
        if not input_images or not isinstance(input_images, list):
            return False, "缺少必需参数: input_images", None

        cache_key = self._generate_cache_key(input_images)

        if cache_key in self.cache:
            cached_data = self.cache[cache_key].copy()
            cached_data["timestamp"] = datetime.now().isoformat()
            cached_data["cached"] = True
            return False, "cache_hit", cached_data

        with self.locks_dict_lock:
            if cache_key in self.processing_tasks:
                return False, "该请求正在处理中，请勿重复提交", None

        return True, None, None

    def on_message(self, dev_id, data, publish):
        try:
            input_images = data.get("input_images", [])
            if not input_images or not isinstance(input_images, list):
                self._publish_error(dev_id, "缺少必需参数: input_images", publish)
                return

            cache_key = self._generate_cache_key(input_images)

            if cache_key in self.cache:
                self.logger.info(f"命中缓存 (Key: {cache_key})")
                cached_data = self.cache[cache_key].copy()
                cached_data["timestamp"] = datetime.now().isoformat()
                cached_data["cached"] = True
                publish(topic=self.get_response_topic(dev_id), data=cached_data)
                return

            task_lock = self._get_task_lock(cache_key)

            if not task_lock.acquire(blocking=False):
                self.logger.info(f"重复请求，已忽略 (Key: {cache_key})")
                publish(
                    topic=self.get_response_topic(dev_id),
                    data={"success": False, "error": "该请求正在处理中", "timestamp": datetime.now().isoformat()}
                )
                return

            with self.locks_dict_lock:
                self.processing_tasks.add(cache_key)
                self.logger.info(f"开始处理 (Key: {cache_key}, 并行: {len(self.processing_tasks)})")

            try:
                if cache_key in self.cache:
                    cached_data = self.cache[cache_key].copy()
                    cached_data["timestamp"] = datetime.now().isoformat()
                    cached_data["cached"] = True
                    publish(topic=self.get_response_topic(dev_id), data=cached_data)
                    return

                self._record_task_start()
                self._process_gs_task(dev_id, input_images, cache_key, publish)
            finally:
                task_lock.release()
                with self.locks_dict_lock:
                    self.processing_tasks.discard(cache_key)
                self._release_task_lock(cache_key)

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"Gaussian Splatting 处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _process_gs_task(self, dev_id, input_images, cache_key, publish):
        try:
            self.logger.info(f"输入图片数量: {len(input_images)}")

            # 图片转 base64
            base_path = self.get_service_config('image_base_url', '') or ""

            try:
                from utils.logger import log_duration as _ld
                with _ld(self.logger, "图片转 base64"):
                    images_data = []
                    for img_path in input_images:
                        img_base64 = image_to_base64(img_path, base_path)
                        filename = os.path.basename(img_path)
                        images_data.append({"filename": filename, "data_base64": img_base64})
            except Exception as e:
                self._publish_error(dev_id, f"图片转换失败: {str(e)}", publish)
                self._record_task_failure()
                return

            # 调用 Sharp API（base64 传输）
            try:
                with log_duration(self.logger, "Sharp API 预测"):
                    response = requests.post(
                        f"{self.api_url}/predict",
                        json={"input_images": images_data},
                        timeout=self.api_timeout
                    )
                    response.raise_for_status()
                    api_result = response.json()
            except Exception as e:
                self._publish_error(dev_id, f"Sharp API 调用失败: {str(e)}", publish)
                self._record_task_failure()
                return

            if not api_result.get("success"):
                self._publish_error(dev_id, api_result.get("error", "Sharp API 预测失败"), publish)
                self._record_task_failure()
                return

            task_id = api_result.get("task_id")

            # 解码输出文件并保存到本地
            output_dir = os.path.join(self.output_dir, f"task_{task_id}")
            os.makedirs(output_dir, exist_ok=True)

            output_files_data = api_result.get("output_files", [])
            ply_files = []
            for file_info in output_files_data:
                filename = file_info["filename"]
                file_bytes = base64.b64decode(file_info["data_base64"])
                local_path = os.path.join(output_dir, filename)
                with open(local_path, 'wb') as f:
                    f.write(file_bytes)
                if filename.endswith('.ply'):
                    ply_files.append(local_path)

            # PLY -> SOG 转换
            sog_files = []
            try:
                for ply_path in ply_files:
                    sog_path = os.path.splitext(ply_path)[0] + ".sog"
                    cmd = ["splat-transform", ply_path, sog_path, "--filter-nan", "--filter-harmonics", "2", "-w"]
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    if result.returncode == 0 and os.path.exists(sog_path):
                        sog_files.append(sog_path)
            except Exception as e:
                self.logger.warning(f"SOG 转换异常: {e}")

            # 上传到 OSS
            all_files = sog_files
            oss_paths = []
            if self.oss_uploader.is_available():
                for file_path in all_files:
                    filename = os.path.basename(file_path)
                    oss_relative_path = f"appleaigs/{filename}"
                    try:
                        oss_path = self.oss_uploader.upload_file(file_path, oss_relative_path)
                        if oss_path:
                            oss_paths.append(oss_path)
                    except Exception as upload_err:
                        self.logger.warning(f"上传失败: {upload_err}")

            response_data = {
                "success": True,
                "task_id": task_id,
                "input_images": input_images,
                "output_path": output_dir,
                "oss_paths": oss_paths,
                "file_count": len(all_files),
                "sog_count": len(sog_files),
                "ply_count": len(ply_files),
                "timestamp": datetime.now().isoformat(),
                "cached": False
            }

            self._save_cache(cache_key, response_data)
            publish(topic=self.get_response_topic(dev_id), data=response_data)
            self.logger.info("处理完成并缓存")
            self._record_task_success()

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"Gaussian Splatting 处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _publish_error(self, dev_id, error_msg, publish):
        publish(
            topic=self.get_response_topic(dev_id),
            data={"success": False, "error": error_msg, "timestamp": datetime.now().isoformat()}
        )
