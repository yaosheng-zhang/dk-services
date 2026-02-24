# handlers/change_detection_handler/change_detector.py
"""
变化检测核心工具类
通过 PE API 和 SAM3 API 实现图像变化检测
"""
import cv2
import numpy as np
import requests
import base64
from PIL import Image
from io import BytesIO
from scipy.optimize import linear_sum_assignment
from utils.logger import get_logger

logger = get_logger('ChangeDetector')


class ChangeDetector:
    """变化检测器 - 负责双时相图像的变化分析 (API 模式)"""

    def __init__(self, pe_api_url, pe_api_timeout, sam3_generator):
        """
        Args:
            pe_api_url: PE API 服务地址
            pe_api_timeout: PE API 超时时间
            sam3_generator: Sam3MaskGenerator 实例
        """
        self.pe_api_url = pe_api_url
        self.pe_api_timeout = pe_api_timeout
        self.sam3_generator = sam3_generator

        logger.info(f"初始化完成 | PE API: {pe_api_url}")

    def detect_changes(self, img1_cv, img2_cv, sem_dist_thresh=0.20):
        """
        检测两张图片的变化

        Args:
            img1_cv: 第一张图片 (OpenCV BGR 格式)
            img2_cv: 第二张图片 (OpenCV BGR 格式)
            sem_dist_thresh: 语义距离阈值
        """
        logger.debug(f"sem_dist_thresh = {sem_dist_thresh}")

        # 1. 生成 Mask（通过 SAM3 API，使用 base64 传输）
        logger.info("开始生成 Mask...")
        masks1 = self.sam3_generator.generate(img1_cv)
        masks2 = self.sam3_generator.generate(img2_cv)
        logger.info(f"Mask 生成完成: img1={len(masks1)} masks, img2={len(masks2)} masks")

        # 2. 提取特征（通过 PE API）
        logger.info("开始提取特征...")
        vecs1 = self._batch_extract_features(img1_cv, masks1)
        vecs2 = self._batch_extract_features(img2_cv, masks2)
        logger.info(f"特征提取完成: vecs1={len(vecs1)}, vecs2={len(vecs2)}")

        # 3. 匹配
        logger.info("开始对象匹配...")
        matches, matched_1, matched_2 = self._match_objects(
            masks1, masks2, vecs1, vecs2, img1_cv.shape
        )
        logger.info(f"匹配完成: {len(matches)} 对匹配")

        # 4. 分析变化
        change_info = {}
        for (i, j) in matches:
            # 语义特征距离（使用余弦距离）
            sem_dist = 1.0 - np.dot(vecs1[i], vecs2[j])

            # 颜色特征变化 (HSV)
            is_color_changed, col_diff_val = self._check_color_change_hsv(
                img1_cv, masks1[i], img2_cv, masks2[j]
            )

            is_changed = (sem_dist > sem_dist_thresh) or is_color_changed

            change_info[(i, j)] = {
                'changed': is_changed,
                'sem': float(sem_dist),
                'col': float(col_diff_val)
            }

            if is_changed:
                reason = "语义变化" if sem_dist > sem_dist_thresh else "颜色变化"
                logger.debug(f"匹配对 ({i}->{j}) 变化: {reason}, sem={sem_dist:.3f}, col={col_diff_val:.1f}")

        # 5. 统计未匹配
        set_indices_1 = set(range(len(masks1)))
        set_indices_2 = set(range(len(masks2)))
        unmatched_1 = list(set_indices_1 - matched_1)
        unmatched_2 = list(set_indices_2 - matched_2)

        changed_count = sum(1 for v in change_info.values() if v['changed'])
        changed_count += len(unmatched_1) + len(unmatched_2)

        return {
            'matches': matches,
            'unmatched_1': unmatched_1,
            'unmatched_2': unmatched_2,
            'change_info': change_info,
            'masks_1': masks1,
            'masks_2': masks2,
            'changed_count': changed_count,
            'total_objects_1': len(masks1),
            'total_objects_2': len(masks2)
        }

    def _crop_object_to_base64(self, img_cv, mask):
        """裁剪对象区域并编码为 base64"""
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            return None

        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        h, w = y_max - y_min, x_max - x_min

        roi = img_cv[y_min:y_max+1, x_min:x_max+1].copy()
        roi_mask = mask[y_min:y_max+1, x_min:x_max+1]
        roi[~roi_mask] = 0

        # 缩放到 224x224
        target_size = 224
        canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        scale = min(target_size / (h+1e-6), target_size / (w+1e-6))
        new_h, new_w = int(h * scale), int(w * scale)

        if new_h <= 0 or new_w <= 0:
            return None

        roi_resized = cv2.resize(roi, (new_w, new_h))
        start_y = (target_size - new_h) // 2
        start_x = (target_size - new_w) // 2
        canvas[start_y:start_y+new_h, start_x:start_x+new_w] = roi_resized

        # 编码为 base64
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        buffer = BytesIO()
        pil_img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _extract_feature_via_api(self, image_base64):
        """通过 PE API 提取单个图像的特征向量"""
        try:
            response = requests.post(
                f"{self.pe_api_url}/extract",
                json={'image_base64': image_base64},
                timeout=self.pe_api_timeout
            )
            response.raise_for_status()
            result = response.json()
            if result.get('success', False):
                return np.array(result['features'], dtype=np.float32)
            else:
                logger.warning(f"PE API 特征提取失败: {result.get('error')}")
                return np.zeros(1024, dtype=np.float32)
        except Exception as e:
            logger.error(f"PE API 调用失败: {e}")
            return np.zeros(1024, dtype=np.float32)

    def _batch_extract_features(self, img, masks):
        """批量提取特征"""
        if len(masks) == 0:
            return np.empty((0, 1024), dtype=np.float32)

        feats = []
        for m in masks:
            img_b64 = self._crop_object_to_base64(img, m)
            if img_b64 is None:
                feats.append(np.zeros(1024, dtype=np.float32))
            else:
                feats.append(self._extract_feature_via_api(img_b64))

        result = np.stack(feats)
        # L2 归一化
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        return result / norms

    def _match_objects(self, masks1, masks2, vecs1, vecs2, img_shape):
        """匹配两张图中的对象"""
        matched_1 = set()
        matched_2 = set()
        matches = []

        if len(vecs1) == 0 or len(vecs2) == 0:
            return matches, matched_1, matched_2

        H, W = img_shape[:2]

        # 计算语义相似度矩阵
        sim = np.dot(vecs1, vecs2.T)

        n1, n2 = len(masks1), len(masks2)
        scores = np.zeros((n1, n2))

        def get_centroid(m):
            M = cv2.moments(m.astype(np.uint8))
            if M["m00"] == 0:
                return np.array([0.0, 0.0])
            return np.array([M["m10"]/M["m00"], M["m01"]/M["m00"]])

        c1 = [get_centroid(m) for m in masks1]
        c2 = [get_centroid(m) for m in masks2]
        diag = np.sqrt(H**2 + W**2)

        for i in range(n1):
            for j in range(n2):
                s_sem = sim[i, j]
                inter = np.sum(masks1[i] & masks2[j])
                iou = inter / (np.sum(masks1[i] | masks2[j]) + 1e-6)
                dist = np.linalg.norm(c1[i] - c2[j]) / diag

                if iou > 0:
                    score = 0.3 * s_sem + 0.7 * iou
                else:
                    if dist > 0.15:
                        score = -1
                    else:
                        score = s_sem * (1.0 - dist/0.15)

                scores[i, j] = score

        rows, cols = linear_sum_assignment(scores, maximize=True)

        for r, c in zip(rows, cols):
            if scores[r, c] > 0.40:
                matches.append((r, c))
                matched_1.add(r)
                matched_2.add(c)

        return matches, matched_1, matched_2

    def _check_color_change_hsv(self, img1, mask1, img2, mask2):
        """基于 HSV 空间的颜色变化检测"""
        def get_dominant_hsv(img, mask):
            hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            pixels = hsv_img[mask > 0]
            if len(pixels) == 0:
                return np.array([0, 0, 0])
            return np.median(pixels, axis=0)

        hsv1 = get_dominant_hsv(img1, mask1)
        hsv2 = get_dominant_hsv(img2, mask2)

        h1, s1, _ = hsv1
        h2, s2, _ = hsv2

        S_THRESH = 20
        H_DIFF_THRESH = 20

        is_gray1 = s1 < S_THRESH
        is_gray2 = s2 < S_THRESH

        if is_gray1 != is_gray2:
            col_diff_val = abs(s1 - s2)
            if col_diff_val > 20:
                return True, col_diff_val
            return False, col_diff_val

        if is_gray1 and is_gray2:
            return False, 0.0

        diff = abs(h1 - h2)
        hue_diff = min(diff, 180 - diff)
        if hue_diff > H_DIFF_THRESH:
            return True, hue_diff
        return False, hue_diff

    def visualize(self, img1, img2, result, save_path):
        """可视化变化检测结果"""
        H, W = img2.shape[:2]
        base_img = img2.copy()

        overlay = np.ones((H, W, 3), dtype=np.uint8) * 230
        base_img_dimmed = cv2.addWeighted(base_img, 0.6, overlay, 0.4, 0)

        mask_layer = np.zeros((H, W, 3), dtype=np.uint8)

        COLOR_REMOVED = (100, 100, 255)
        COLOR_NEW = (100, 255, 100)
        COLOR_CHANGED = (100, 255, 255)

        masks1 = result['masks_1']
        masks2 = result['masks_2']
        matches = result['matches']
        unmatched_1 = result['unmatched_1']
        unmatched_2 = result['unmatched_2']
        change_info = result['change_info']

        for i in unmatched_1:
            mask_layer[masks1[i]] = COLOR_REMOVED
        for j in unmatched_2:
            mask_layer[masks2[j]] = COLOR_NEW
        for (i, j) in matches:
            info = change_info.get((i, j), {'changed': False})
            if info['changed']:
                mask_layer[masks2[j]] = COLOR_CHANGED

        visual_img = cv2.addWeighted(base_img_dimmed, 0.5, mask_layer, 0.5, 0)

        def draw_label(img, text, pos, bg_color):
            (w_txt, h_txt), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x, y = pos
            overlay_l = img.copy()
            cv2.rectangle(overlay_l, (x-w_txt//2-5, y-h_txt-5), (x+w_txt//2+5, y+5), bg_color, -1)
            cv2.addWeighted(overlay_l, 0.7, img, 0.3, 0, img)
            cv2.putText(img, text, (x-w_txt//2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        for i in unmatched_1:
            contours = cv2.findContours(masks1[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if contours:
                cv2.drawContours(visual_img, contours, -1, COLOR_REMOVED, 2)
                M = cv2.moments(masks1[i].astype(np.uint8))
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    draw_label(visual_img, "Removed", (cx, cy), (0, 0, 180))

        for j in unmatched_2:
            contours = cv2.findContours(masks2[j].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if contours:
                cv2.drawContours(visual_img, contours, -1, COLOR_NEW, 2)
                M = cv2.moments(masks2[j].astype(np.uint8))
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    draw_label(visual_img, "New", (cx, cy), (0, 180, 0))

        for (i, j) in matches:
            info = change_info.get((i, j), {'changed': False})
            if info['changed']:
                contours = cv2.findContours(masks2[j].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                if contours:
                    cv2.drawContours(visual_img, contours, -1, COLOR_CHANGED, 2)
                    M = cv2.moments(masks2[j].astype(np.uint8))
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        draw_label(visual_img, "Changed", (cx, cy), (0, 180, 180))

        cv2.imwrite(save_path, visual_img)
        return visual_img
