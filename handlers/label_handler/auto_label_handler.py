# handlers/label_handler/auto_label_handler.py
"""自动标注服务处理器 - 通过 SAM3 API 进行检测并转为 YOLO 格式"""
import requests
from ..base_handler import MessageHandler
from datetime import datetime
from utils import image_to_base64
from utils.logger import log_duration


class AutoLabelHandler(MessageHandler):
    """自动标注服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        # SAM3 API 配置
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

    def _call_sam3(self, image_base64, prompt, threshold=0.25, mask_threshold=0.3, return_masks=False):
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
        default_class_id = self.get_service_config('inference.default_class_id', 0)

        prompt = data.get("prompt", "")
        files = data.get("files", [])
        label_flag = data.get("label", default_class_id)
        try:
            label_id = int(label_flag)
        except ValueError:
            label_id = 0

        if not files:
            self.logger.warning("收到空文件列表")
            self._record_task_failure()
            return

        base_url = self.get_service_config('image_base_url', '') or ""
        total_files = len(files)
        self.logger.info(f"开始处理: {total_files} 张图片, 提示词: {prompt}")
        success_count = 0

        for index, path in enumerate(files, 1):
            yolo_labels = []

            try:
                img_base64 = image_to_base64(path, base_url)
            except Exception as e:
                self.logger.warning(f"图片转 base64 失败: {path} - {e}")
                publish(self.get_response_topic(dev_id), {
                    "prompt": prompt,
                    "res": [{"imgpath": path, "labels": []}],
                    "label": label_flag,
                    "progress": {"current": index, "total": total_files},
                    "sequence_id": index,
                    "timestamp": datetime.now().isoformat()
                })
                continue

            with log_duration(self.logger, f"SAM3 推理 [{index}/{total_files}]"):
                result = self._call_sam3(
                    image_base64=img_base64,
                    prompt=prompt,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    return_masks=False
                )

            if result.get("success", False):
                yolo_labels = self.to_yolo_format(
                    boxes=result["boxes"],
                    img_w=result["image_width"],
                    img_h=result["image_height"],
                    label_id=label_id
                )
                success_count += 1
            else:
                self.logger.warning(f"图片处理失败: {path} - {result.get('error')}")

            response_data = {
                "prompt": prompt,
                "res": [{"imgpath": path, "labels": yolo_labels}],
                "label": label_flag,
                "progress": {"current": index, "total": total_files},
                "sequence_id": index,
                "timestamp": datetime.now().isoformat()
            }
            publish(self.get_response_topic(dev_id), response_data)

        if success_count > 0:
            self._record_task_success()
        else:
            self._record_task_failure()

    @staticmethod
    def to_yolo_format(boxes, img_w, img_h, label_id):
        """将 [x0, y0, x1, y1] 转换为 YOLO 格式"""
        if not boxes:
            return []
        labels = []
        for box in boxes:
            x0, y0, x1, y1 = box
            box_w = x1 - x0
            box_h = y1 - y0
            center_x = x0 + box_w / 2
            center_y = y0 + box_h / 2
            norm_cx = max(0.0, min(1.0, center_x / img_w))
            norm_cy = max(0.0, min(1.0, center_y / img_h))
            norm_w = max(0.0, min(1.0, box_w / img_w))
            norm_h = max(0.0, min(1.0, box_h / img_h))
            labels.append(f"{label_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}")
        return labels
