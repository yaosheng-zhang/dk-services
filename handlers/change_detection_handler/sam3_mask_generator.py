# handlers/change_detection_handler/sam3_mask_generator.py
"""
SAM3 Mask 生成器 - 通过 HTTP API 调用 SAM3 服务
"""
import numpy as np
import requests
from utils import cv_image_to_base64
from utils.logger import get_logger

logger = get_logger('MaskGenerator')


class Sam3MaskGenerator:
    """SAM3 实例分割 Mask 生成器 (API 模式)"""

    def __init__(self, api_url, api_timeout=60, pred_iou_thresh=0.3, concepts=None):
        self.api_url = api_url
        self.api_timeout = api_timeout
        self.pred_iou_thresh = pred_iou_thresh
        self.concepts = concepts or ["building", "road"]

    def generate(self, image_cv: np.ndarray):
        """
        通过 SAM3 API 生成图像中的所有对象 Mask

        Args:
            image_cv: OpenCV BGR 格式图像

        Returns:
            np.ndarray: shape (N, H, W), bool 类型的 mask 数组
        """
        H, W = image_cv.shape[:2]
        img_area = H * W

        # 将 OpenCV 图像编码为 base64
        image_base64 = cv_image_to_base64(image_cv)

        all_masks = []
        all_scores = []

        for concept in self.concepts:
            try:
                response = requests.post(
                    f"{self.api_url}/analyze",
                    json={
                        'image_base64': image_base64,
                        'prompt': concept,
                        'threshold': self.pred_iou_thresh,
                        'mask_threshold': self.pred_iou_thresh,
                        'return_masks': True,
                    },
                    timeout=self.api_timeout
                )
                response.raise_for_status()
                result = response.json()

                if not result.get('success', False):
                    logger.warning(f"SAM3 API 检测 '{concept}' 失败: {result.get('error')}")
                    continue

                masks_list = result.get('masks', [])
                scores_list = result.get('scores', [])

                if not masks_list:
                    continue

                for k in range(len(masks_list)):
                    m = np.array(masks_list[k], dtype=bool)
                    y_idxs, x_idxs = np.where(m)
                    if len(y_idxs) == 0:
                        continue

                    mask_area = len(y_idxs)

                    # 面积过滤
                    if mask_area < 80 or (mask_area / img_area) > 0.75:
                        continue

                    # 边框过滤
                    h_box = y_idxs.max() - y_idxs.min()
                    w_box = x_idxs.max() - x_idxs.min()
                    if H > 0 and W > 0 and h_box > H * 0.98 and w_box > W * 0.98:
                        continue

                    if scores_list[k] > self.pred_iou_thresh:
                        all_masks.append(m)
                        all_scores.append(scores_list[k])

            except Exception as e:
                logger.error(f"检测 '{concept}' 时出错: {e}")
                continue

        if len(all_masks) == 0:
            return np.array([], dtype=bool).reshape(0, H, W) if H > 0 else np.array([], dtype=bool).reshape(0, 0, 0)

        masks_np = np.stack(all_masks)
        scores_np = np.array(all_scores)

        return self._nms(masks_np, scores_np)

    def _nms(self, masks, scores):
        """非极大值抑制 (NMS) - 去除重叠的 mask"""
        order = np.argsort(-scores)
        keep = []
        areas = np.sum(masks, axis=(1, 2))

        for i in order:
            curr_mask = masks[i]
            is_redundant = False

            for k in keep:
                kept_mask = masks[k]
                intersection = np.sum(curr_mask & kept_mask)
                if intersection == 0:
                    continue

                union = areas[i] + areas[k] - intersection
                iou = intersection / (union + 1e-6)
                ioa_curr = intersection / (areas[i] + 1e-6)
                ioa_kept = intersection / (areas[k] + 1e-6)

                if iou > 0.6 or ioa_curr > 0.85 or ioa_kept > 0.90:
                    is_redundant = True
                    break

            if not is_redundant:
                keep.append(i)

        return masks[keep].astype(bool)
