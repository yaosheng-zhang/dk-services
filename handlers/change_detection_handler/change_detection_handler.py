# handlers/change_detection_handler/change_detection_handler.py
"""变化检测服务 Handler - 通过 SAM3 + PE API 实现"""
from ..base_handler import MessageHandler
from .change_detector import ChangeDetector
from .sam3_mask_generator import Sam3MaskGenerator
from datetime import datetime
import cv2
import os
import base64
import numpy as np
import requests
from utils.logger import log_duration


class ChangeDetectionHandler(MessageHandler):
    """变化检测服务处理器"""

    def __init__(self, config, meta: dict = None):
        super().__init__(config, meta)

        # SAM3 API 配置
        sam3_host = self.get_service_config('sam3_api.host', '127.0.0.1')
        sam3_port = self.get_service_config('sam3_api.port', 8100)
        sam3_url = f"http://{sam3_host}:{sam3_port}"
        sam3_timeout = self.get_service_config('sam3_api.timeout', 60)

        # PE API 配置
        pe_host = self.get_service_config('pe_api.host', '127.0.0.1')
        pe_port = self.get_service_config('pe_api.port', 8200)
        pe_url = f"http://{pe_host}:{pe_port}"
        pe_timeout = self.get_service_config('pe_api.timeout', 60)

        # 检测参数
        pred_iou_thresh = self.get_service_config('pred_iou_thresh', 0.30)
        concepts = self.get_service_config('concepts', ["building", "road"])

        # 初始化 SAM3 Mask 生成器
        self.sam3_generator = Sam3MaskGenerator(
            api_url=sam3_url,
            api_timeout=sam3_timeout,
            pred_iou_thresh=pred_iou_thresh,
            concepts=concepts
        )

        # 初始化变化检测器
        self.change_detector = ChangeDetector(
            pe_api_url=pe_url,
            pe_api_timeout=pe_timeout,
            sam3_generator=self.sam3_generator
        )

        # 输出目录
        self.output_dir = self.get_service_config('output_dir', './results_change_detection')
        os.makedirs(self.output_dir, exist_ok=True)

        # OSS 上传器
        self.oss_uploader = self.create_oss_uploader()

        self.logger.info(f"初始化完成 | SAM3: {sam3_url} | PE: {pe_url}")
        self.logger.info(f"检测概念: {concepts} | 输出目录: {self.output_dir}")

        # 保存 API URL 用于启动检查
        self._sam3_url = sam3_url
        self._pe_url = pe_url

    def check_api_ready(self):
        # 检查 SAM3 API
        try:
            resp = requests.get(f"{self._sam3_url}/health", timeout=5)
            if resp.status_code != 200:
                return False, f"SAM3 API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"SAM3 API 无法连接: {self._sam3_url}"
        except Exception as e:
            return False, f"SAM3 API 检查失败: {e}"

        # 检查 PE API
        try:
            resp = requests.get(f"{self._pe_url}/health", timeout=5)
            if resp.status_code != 200:
                return False, f"PE API 返回 {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return False, f"PE API 无法连接: {self._pe_url}"
        except Exception as e:
            return False, f"PE API 检查失败: {e}"

        return True, "SAM3 + PE API 就绪"

    def on_message(self, dev_id, data, publish):
        try:
            sem_dist_thresh = self.get_service_config('sem_dist_thresh', 0.20)
            return_base64 = self.get_service_config('return_base64', False)

            image_a_path = data.get("image_a")
            image_b_path = data.get("image_b")
            output_name = data.get("output_name")

            if not image_a_path or not image_b_path:
                error_msg = "缺少必需参数: image_a 和 image_b"
                self.logger.error(error_msg)
                self._publish_error(dev_id, error_msg, publish)
                self._record_task_failure()
                return

            self.logger.info(f"开始变化检测: A={image_a_path}, B={image_b_path}")

            # 加载图片
            base_path = self.get_service_config('image_base_url', '') or ""
            full_path_a = os.path.join(base_path, image_a_path) if not image_a_path.startswith(('http://', 'https://')) else image_a_path
            full_path_b = os.path.join(base_path, image_b_path) if not image_b_path.startswith(('http://', 'https://')) else image_b_path

            img1 = self._load_image(full_path_a)
            img2 = self._load_image(full_path_b)

            if img1 is None or img2 is None:
                error_msg = "图片加载失败"
                self.logger.error(error_msg)
                self._publish_error(dev_id, error_msg, publish)
                self._record_task_failure()
                return

            # 执行变化检测
            with log_duration(self.logger, "变化检测"):
                result = self.change_detector.detect_changes(
                    img1, img2,
                    sem_dist_thresh=sem_dist_thresh,
                )

            # 生成可视化结果
            if output_name is None:
                basename_a = os.path.splitext(os.path.basename(image_a_path))[0]
                output_name = f"{basename_a}_change_detection.jpg"

            output_path = os.path.join(self.output_dir, output_name)
            self.change_detector.visualize(img1, img2, result, output_path)

            self.logger.info(f"检测完成: 匹配={len(result['matches'])}, 消失={len(result['unmatched_1'])}, 新增={len(result['unmatched_2'])}, 总变化={result['changed_count']}")

            # 上传到 OSS
            current_date = datetime.now().strftime("%Y-%m-%d")
            oss_relative_path = f"change_detection/{current_date}/{output_name}"
            oss_path = self._upload_to_oss(output_path, oss_relative_path)
            if oss_path is None:
                self.logger.warning("OSS 上传失败，使用本地路径")
                oss_path = output_path

            # 构造响应
            response_data = {
                "success": True,
                "image_a": image_a_path,
                "image_b": image_b_path,
                "output_path": output_path,
                "oss_path": oss_path,
                "statistics": {
                    "matched": len(result['matches']),
                    "removed": len(result['unmatched_1']),
                    "new": len(result['unmatched_2']),
                    "changed": result['changed_count'],
                    "total_objects_a": result['total_objects_1'],
                    "total_objects_b": result['total_objects_2']
                },
                "timestamp": datetime.now().isoformat()
            }

            # 可选 base64 返回
            if return_base64:
                img_result = cv2.imread(output_path)
                h, w = img_result.shape[:2]
                if w > 1920:
                    scale = 1920 / w
                    new_w, new_h = 1920, int(h * scale)
                    img_result = cv2.resize(img_result, (new_w, new_h))
                _, buffer = cv2.imencode('.jpg', img_result, [cv2.IMWRITE_JPEG_QUALITY, 85])
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                size_mb = len(img_base64) / 1024 / 1024
                if size_mb <= 1.0:
                    response_data["result_image_base64"] = img_base64

            publish(topic=self.get_response_topic(dev_id), data=response_data)
            self._record_task_success()

        except Exception as e:
            error_msg = f"变化检测失败: {str(e)}"
            self.logger.error(error_msg, exc_info=True)
            self._publish_error(dev_id, error_msg, publish)
            self._record_task_failure()

    def _load_image(self, path):
        """加载图片 (支持本地和远程)"""
        try:
            if path.startswith(('http://', 'https://')):
                resp = requests.get(path, timeout=30)
                resp.raise_for_status()
                img_array = np.frombuffer(resp.content, np.uint8)
                return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            else:
                if not os.path.exists(path):
                    self.logger.error(f"文件不存在: {path}")
                    return None
                return cv2.imread(path)
        except Exception as e:
            self.logger.error(f"图片加载失败: {path} - {e}")
            return None

    def _upload_to_oss(self, local_file_path, oss_relative_path):
        """上传文件到 OSS"""
        return self.oss_uploader.upload_file(local_file_path, oss_relative_path)

    def _publish_error(self, dev_id, error_msg, publish):
        """发布错误消息"""
        publish(
            topic=self.get_response_topic(dev_id),
            data={
                "success": False,
                "error": error_msg,
                "timestamp": datetime.now().isoformat()
            }
        )
