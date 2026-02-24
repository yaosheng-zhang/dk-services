"""
Location Handler - 目标定位服务处理器
通过 MQTT 接收定位请求，调用 Location API 进行处理
"""
import os
import requests
import threading
from datetime import datetime
from ..base_handler import MessageHandler
from utils import image_to_base64
from utils.logger import log_duration


class LocationHandler(MessageHandler):
    """目标定位服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        api_host = self.get_service_config('api.host', '127.0.0.1')
        api_port = self.get_service_config('api.port', 8001)
        self.api_url = f"http://{api_host}:{api_port}"
        self.api_timeout = self.get_service_config('api.timeout', 120)

        self.output_dir = self.get_service_config('output_dir', './results_location')
        os.makedirs(self.output_dir, exist_ok=True)

        self.processing_lock = threading.Lock()
        self.processing_tasks = set()

        self.oss_uploader = self.create_oss_uploader()

        self.logger.info(f"初始化完成 | Location API: {self.api_url}")

    def check_api_ready(self):
        try:
            resp = requests.get(f"{self.api_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, "Location API 就绪"
            return False, f"Location API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"Location API 无法连接: {self.api_url}"
        except Exception as e:
            return False, f"Location API 检查失败: {e}"

    def should_enqueue(self, data):
        image_path = data.get("image_path")
        if not image_path:
            return False, "缺少必需参数: image_path", None

        text_prompt = data.get("text_prompt")
        coord = data.get("coord")
        if not text_prompt and not coord:
            return False, "必须提供 text_prompt 或 coord 参数其中之一", None

        with self.processing_lock:
            if image_path in self.processing_tasks:
                return False, "该请求正在处理中，请勿重复提交", None

        return True, None, None

    def on_message(self, dev_id, data, publish):
        try:
            image_path = data.get("image_path")
            if not image_path:
                self._publish_error(dev_id, "缺少必需参数: image_path", publish)
                return

            text_prompt = data.get("text_prompt")
            coord = data.get("coord")

            if not text_prompt and not coord:
                self._publish_error(dev_id, "必须提供 text_prompt 或 coord 参数其中之一", publish)
                return

            if text_prompt and coord:
                self._publish_error(dev_id, "text_prompt 和 coord 只能提供其中一个", publish)
                return

            threshold = data.get("threshold", self.get_service_config('inference.threshold', 0.25))
            mask_threshold = data.get("mask_threshold", self.get_service_config('inference.mask_threshold', 0.3))
            depth_scale_factor = data.get("depth_scale_factor", self.get_service_config('inference.depth_scale_factor', 1.0))

            with self.processing_lock:
                if image_path in self.processing_tasks:
                    self.logger.info(f"重复请求，已忽略: {image_path}")
                    publish(
                        topic=self.get_response_topic(dev_id),
                        data={"success": False, "error": "该请求正在处理中", "timestamp": datetime.now().isoformat()}
                    )
                    return
                self.processing_tasks.add(image_path)
                self.logger.info(f"开始处理: {image_path}")

            try:
                self._record_task_start()
                self._process_location_task(
                    dev_id=dev_id,
                    image_path=image_path,
                    text_prompt=text_prompt,
                    coord=coord,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    depth_scale_factor=depth_scale_factor,
                    publish=publish
                )
            finally:
                with self.processing_lock:
                    self.processing_tasks.discard(image_path)

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"目标定位处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _process_location_task(self, dev_id, image_path, text_prompt, coord, threshold, mask_threshold, depth_scale_factor, publish):
        try:
            mode = "text_prompt" if text_prompt else "coord"
            self.logger.info(f"模式: {mode}, 图片: {image_path}")

            # 图片转 base64
            base_path = self.get_service_config('image_base_url', '') or ""
            try:
                with log_duration(self.logger, "图片转 base64"):
                    img_base64 = image_to_base64(image_path, base_path)
            except Exception as e:
                self._publish_error(dev_id, f"图片转换失败: {str(e)}", publish)
                self._record_task_failure()
                return

            # 调用 Location API（base64 传输）
            try:
                api_params = {
                    "image_base64": img_base64,
                    "image_filename": os.path.basename(image_path),
                    "threshold": threshold,
                    "mask_threshold": mask_threshold,
                    "depth_scale_factor": depth_scale_factor
                }
                if text_prompt:
                    api_params["text_prompt"] = text_prompt
                else:
                    api_params["coord"] = coord

                with log_duration(self.logger, "Location API 调用"):
                    response = requests.post(
                        f"{self.api_url}/locate",
                        json=api_params,
                        timeout=self.api_timeout
                    )
                    response.raise_for_status()
                    api_result = response.json()

            except Exception as e:
                self._publish_error(dev_id, f"Location API 调用失败: {str(e)}", publish)
                self._record_task_failure()
                return

            if not api_result.get("success"):
                self._publish_error(dev_id, api_result.get("error", "Location API 定位失败"), publish)
                self._record_task_failure()
                return

            result_data = api_result.get("result")
            response_data = {
                "success": True,
                "mode": mode,
                "image_path": image_path,
                "result": result_data,
                "timestamp": datetime.now().isoformat()
            }

            if mode == "text_prompt" and isinstance(result_data, dict):
                response_data["object_count"] = len(result_data.get("objects", []))

            publish(topic=self.get_response_topic(dev_id), data=response_data)

            if mode == "text_prompt":
                self.logger.info(f"完成，检测到 {response_data.get('object_count', 0)} 个目标")
            else:
                self.logger.info("处理完成")

            self._record_task_success()

        except Exception as e:
            self.logger.error(f"处理失败: {e}", exc_info=True)
            self._publish_error(dev_id, f"目标定位处理失败: {str(e)}", publish)
            self._record_task_failure()

    def _publish_error(self, dev_id, error_msg, publish):
        publish(
            topic=self.get_response_topic(dev_id),
            data={"success": False, "error": error_msg, "timestamp": datetime.now().isoformat()}
        )
