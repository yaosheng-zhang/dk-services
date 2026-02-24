"""
Location 核心算法模块
包含深度估计、目标检测和摄影测量计算
"""
import numpy as np
import math
import exiftool
import os
import torch
from datetime import datetime


# ==========================================
# 1. 深度估计
# ==========================================
def get_depth_map(image_path, model, transform, device):
    """
    执行深度推理，返回单位为米的 Numpy 深度图

    Args:
        image_path: 图片路径
        model: Depth Pro 模型
        transform: 预处理函数
        device: 设备 (cuda/cpu)

    Returns:
        depth_map: numpy.ndarray, 深度图（米）
    """
    import depth_pro

    # 1. 加载并预处理图片
    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image).to(device)

    # 2. 推理
    with torch.no_grad():
        prediction = model.infer(image, f_px=f_px)

    # 3. 提取深度 (Tensor -> Numpy)
    depth_tensor = prediction["depth"].squeeze()
    depth_map = depth_tensor.cpu().numpy()

    return depth_map


# ==========================================
# 2. SAM3 目标检测（复用 ai_engine）
# ==========================================
def run_sam3_inference(image_path, text_prompt, ai_engine, threshold=0.3, mask_threshold=0.3):
    """
    使用 SAM3 进行目标分割，返回所有检测到的目标
    复用 ai_engine 中的 SAM3 模型，避免重复加载

    Args:
        image_path: 图片路径
        text_prompt: 文本提示词（自然语言）
        ai_engine: SAM3InferenceEngine 实例
        threshold: 检测阈值
        mask_threshold: 掩码阈值

    Returns:
        {
            "boxes": [[x0, y0, x1, y1], ...],
            "scores": [0.95, 0.88, ...],
            "masks": [mask1, mask2, ...],
            "image_width": w,
            "image_height": h
        }
    """
    # 使用 ai_engine 的 analyze_image 方法
    # 注意：ai_engine.analyze_image 内部会处理图片路径
    result = ai_engine.analyze_image(
        relative_path=image_path,
        prompt=text_prompt,
        threshold=threshold,
        mask_threshold=mask_threshold,
        return_masks=True
    )

    if not result.get("success"):
        raise Exception(f"SAM3 推理失败: {result.get('error', 'unknown error')}")

    return {
        "boxes": result["boxes"],
        "scores": result["scores"],
        "masks": result.get("masks"),
        "image_width": result["image_width"],
        "image_height": result["image_height"]
    }


# ==========================================
# 3. 摄影测量核心算法
# ==========================================
class PhotogrammetryCalculator:
    """
    摄影测量计算器
    将像素坐标转换为GPS坐标
    """

    def __init__(self, meta_data):
        self.meta = meta_data
        self.W = meta_data['ImageWidth']
        self.H = meta_data['ImageHeight']

        # 计算内参
        self.fx = (self.W / 36.0) * meta_data['FocalLength35efl']
        self.fy = self.fx
        self.cx = self.W / 2.0
        self.cy = self.H / 2.0

        # GPS
        self.lat_ref = meta_data['GPSLatitude']
        self.lon_ref = meta_data['GPSLongitude']
        self.alt_ref = meta_data['AbsoluteAltitude']

        # 姿态
        self.yaw = math.radians(meta_data['GimbalYawDegree'])
        self.pitch = math.radians(meta_data['GimbalPitchDegree'])
        self.roll = math.radians(meta_data['GimbalRollDegree'])

        # 旋转矩阵
        self.R_cam2ned = self._compute_rotation_matrix()

    def _compute_rotation_matrix(self):
        """计算相机到NED坐标系的旋转矩阵"""
        R_z = np.array([
            [np.cos(self.yaw), -np.sin(self.yaw), 0],
            [np.sin(self.yaw), np.cos(self.yaw), 0],
            [0, 0, 1]
        ])
        R_y = np.array([
            [np.cos(self.pitch), 0, np.sin(self.pitch)],
            [0, 1, 0],
            [-np.sin(self.pitch), 0, np.cos(self.pitch)]
        ])
        R_x = np.array([
            [1, 0, 0],
            [0, np.cos(self.roll), -np.sin(self.roll)],
            [0, np.sin(self.roll), np.cos(self.roll)]
        ])
        R_body = R_z @ R_y @ R_x
        R_c2b = np.array([
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]
        ])
        return R_body @ R_c2b

    def pixel_to_gps(self, u, v, depth):
        """
        将像素坐标转换为GPS坐标

        Args:
            u: 像素 x 坐标
            v: 像素 y 坐标
            depth: 深度值（米）

        Returns:
            (lat, lon, alt, dist_h): 纬度、经度、高度、水平距离
        """
        # 像素 -> 相机坐标
        x_c = (u - self.cx) / self.fx
        y_c = (v - self.cy) / self.fy
        cam_vec = np.array([x_c, y_c, 1.0]) * depth

        # 相机坐标 -> NED
        p_ned = self.R_cam2ned @ cam_vec

        # NED -> GPS
        Re = 6378137.0  # 地球半径（米）
        d_north, d_east, d_down = p_ned[0], p_ned[1], p_ned[2]

        lat_new = self.lat_ref + np.degrees(d_north / Re)
        lon_new = self.lon_ref + np.degrees(d_east / (Re * np.cos(np.radians(self.lat_ref))))
        alt_new = self.alt_ref - d_down
        dist_h = math.sqrt(d_north**2 + d_east**2)

        return lat_new, lon_new, alt_new, dist_h


# ==========================================
# 4. EXIF 元数据读取
# ==========================================
def get_exif_data(image_path):
    """
    读取图片EXIF元数据

    Args:
        image_path: 图片路径

    Returns:
        dict: 包含相机参数、GPS、姿态等信息的字典
    """
    with exiftool.ExifToolHelper() as et:
        metadata = et.get_metadata(image_path)[0]

    width = metadata.get('File:ImageWidth') or metadata.get('EXIF:ExifImageWidth')
    height = metadata.get('File:ImageHeight') or metadata.get('EXIF:ExifImageHeight')
    focal = metadata.get('Composite:FocalLength35efl') or metadata.get('EXIF:FocalLengthIn35mmFormat')
    lat = metadata.get('Composite:GPSLatitude')
    lon = metadata.get('Composite:GPSLongitude')
    alt = metadata.get('XMP:AbsoluteAltitude')
    if alt is None:
        alt = metadata.get('Composite:GPSAltitude')

    yaw = metadata.get('XMP:GimbalYawDegree', 0)
    pitch = metadata.get('XMP:GimbalPitchDegree', 0)
    roll = metadata.get('XMP:GimbalRollDegree', 0)

    return {
        'ImageWidth': int(width),
        'ImageHeight': int(height),
        'FocalLength35efl': float(focal),
        'GPSLatitude': float(lat),
        'GPSLongitude': float(lon),
        'AbsoluteAltitude': float(alt),
        'GimbalYawDegree': float(yaw),
        'GimbalPitchDegree': float(pitch),
        'GimbalRollDegree': float(roll)
    }


# ==========================================
# 5. 单点坐标转换（coord模式）
# ==========================================
def process_single_coord(coord, depth_map, meta_data, scale_factor=1.0):
    """
    处理单个坐标点，计算该点的地理位置

    Args:
        coord: 坐标点 [u, v] 或 {"u": x, "v": y}
        depth_map: 深度图
        meta_data: EXIF 元数据
        scale_factor: 深度缩放系数

    Returns:
        包含地理位置信息的字典
    """
    calc = PhotogrammetryCalculator(meta_data)

    # 解析坐标
    if isinstance(coord, (list, tuple)):
        u, v = coord[0], coord[1]
    elif isinstance(coord, dict):
        u = coord.get("u") or coord.get("x")
        v = coord.get("v") or coord.get("y")
    else:
        raise ValueError("coord 参数格式错误，应为 [u, v] 或 {\"u\": x, \"v\": y}")

    if u is None or v is None:
        raise ValueError("coord 参数缺少必要的坐标值")

    # 确保坐标在范围内
    H, W = depth_map.shape
    if not (0 <= u < W and 0 <= v < H):
        raise ValueError(f"坐标超出图像范围: ({u}, {v})，图像大小: {W}x{H}")

    # 获取深度值
    depth_val = depth_map[int(v), int(u)] * scale_factor

    # 解算 GPS 坐标
    lat, lon, alt, dist = calc.pixel_to_gps(u, v, depth_val)

    # 构建结果对象
    result = {
        "geolocation": {
            "latitude": lat,
            "longitude": lon,
            "altitude": alt,
            "distance_m": dist
        },
        "pixel_coords": {
            "u": u,
            "v": v
        },
        "depth_m": depth_val
    }

    return result


# ==========================================
# 6. 批量处理目标
# ==========================================
def process_objects_batch(sam3_results, depth_map, meta_data, scale_factor=1.0):
    """
    批量处理所有检测到的目标，计算每个目标的地理位置

    Args:
        sam3_results: SAM3 推理结果 (包含 boxes, scores)
        depth_map: 深度图
        meta_data: EXIF 元数据
        scale_factor: 深度缩放系数

    Returns:
        包含所有目标信息的列表
    """
    calc = PhotogrammetryCalculator(meta_data)
    objects = []

    boxes = sam3_results["boxes"]
    scores = sam3_results["scores"]

    for idx, (box, score) in enumerate(zip(boxes, scores)):
        x0, y0, x1, y1 = box

        # 计算边界框中心点
        center_u = (x0 + x1) / 2
        center_v = (y0 + y1) / 2

        # 确保坐标在范围内
        H, W = depth_map.shape
        if 0 <= center_u < W and 0 <= center_v < H:
            # 获取中心点深度值
            depth_val = depth_map[int(center_v), int(center_u)] * scale_factor

            # 解算 GPS 坐标
            lat, lon, alt, dist = calc.pixel_to_gps(center_u, center_v, depth_val)

            # 构建目标对象
            obj = {
                "id": idx + 1,
                "geolocation": {
                    "latitude": lat,
                    "longitude": lon,
                    "altitude": alt,
                    "distance_m": dist
                },
                "pixel_coords": {
                    "u": center_u,
                    "v": center_v
                },
                "bbox": [x0, y0, x1, y1],
                "confidence": score
            }
            objects.append(obj)

    return objects


# ==========================================
# 7. 生成 JSON 输出
# ==========================================
def generate_json_output(image_path, prompt, meta_data, objects):
    """
    生成最终的 JSON 格式输出

    Args:
        image_path: 图片路径
        prompt: 提示词
        meta_data: 元数据
        objects: 目标列表

    Returns:
        dict: JSON格式的结果
    """
    filename = os.path.basename(image_path)
    process_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    output = {
        "file_info": {
            "filename": filename,
            "process_time": process_time,
            "prompt": prompt
        },
        "drone_metadata": {
            "latitude": meta_data['GPSLatitude'],
            "longitude": meta_data['GPSLongitude'],
            "relative_altitude_m": meta_data['AbsoluteAltitude'],
            "gimbal_yaw_deg": meta_data['GimbalYawDegree'],
            "gimbal_pitch_deg": meta_data['GimbalPitchDegree'],
            "gimbal_roll_deg": meta_data['GimbalRollDegree']
        },
        "objects": objects
    }

    return output
