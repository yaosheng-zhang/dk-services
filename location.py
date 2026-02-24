import streamlit as st
import numpy as np
from PIL import Image
import math
import exiftool
import os
import torch
import json
from datetime import datetime
from transformers import Sam3Processor, Sam3Model
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================
# 1. 引入 Depth Pro (根据你提供的代码)
# ==========================================
try:
    import depth_pro
except ImportError:
    st.error("未找到 depth_pro 库，请确保已安装: pip install depth-pro")
    st.stop()

# ==========================================
# 2. 模型加载与缓存 (关键优化)
# ==========================================
@st.cache_resource
def load_depth_pro_model():
    """
    加载模型并缓存，避免每次刷新页面都重载
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在加载 Depth Pro 模型 (使用设备: {device})...")

    # 加载模型和预处理 transform
    model, transform = depth_pro.create_model_and_transforms()
    model = model.to(device)
    model.eval()
    return model, transform, device

@st.cache_resource
def load_sam3_model(model_path):
    """
    加载 SAM3 模型并缓存
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"正在加载 SAM3 模型 (使用设备: {device})...")

    try:
        model = Sam3Model.from_pretrained(model_path).to(device)
        processor = Sam3Processor.from_pretrained(model_path)
        model.eval()
        return model, processor, device
    except Exception as e:
        st.error(f"SAM3 模型加载失败: {e}")
        st.stop()

def get_depth_map(image_path, model, transform, device):
    """
    执行推理，返回单位为米的 Numpy 深度图
    """
    # 1. 加载并预处理图片 (利用 depth_pro 自带函数)
    image, _, f_px = depth_pro.load_rgb(image_path)
    image = transform(image).to(device)

    # 2. 推理
    with torch.no_grad():
        prediction = model.infer(image, f_px=f_px)

    # 3. 提取深度 (Tensor -> Numpy)
    # prediction["depth"] 通常是 [1, H, W] 或 [H, W]
    depth_tensor = prediction["depth"].squeeze()
    depth_map = depth_tensor.cpu().numpy() # 转回 CPU

    return depth_map

def run_sam3_inference(image_path, text_prompt, sam3_model, sam3_processor, device, threshold=0.3, mask_threshold=0.3):
    """
    使用 SAM3 进行目标分割，返回所有检测到的目标

    返回格式:
    {
        "boxes": [[x0, y0, x1, y1], ...],  # 边界框列表
        "scores": [0.95, 0.88, ...],        # 置信度列表
        "masks": [mask1, mask2, ...]        # 掩码列表(可选)
    }
    """
    # 1. 加载图片
    image = Image.open(image_path).convert("RGB")
    w, h = image.size

    # 2. 预处理
    inputs = sam3_processor(images=image, text=text_prompt, return_tensors="pt").to(device)

    # 3. 推理
    with torch.no_grad():
        outputs = sam3_model(**inputs)

    # 4. 后处理
    results = sam3_processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=[(h, w)]
    )[0]

    boxes = results["boxes"].cpu().numpy()      # (N, 4)
    scores = results["scores"].cpu().numpy()    # (N,)
    masks = results["masks"].cpu().numpy() if "masks" in results else None

    return {
        "boxes": boxes.tolist(),
        "scores": scores.tolist(),
        "masks": masks,
        "image_width": w,
        "image_height": h
    }

# ==========================================
# 3. 摄影测量核心算法 (保持不变)
# ==========================================
class PhotogrammetryCalculator:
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
        self.R_cam2ned = self._compute_rotation_matrix()

    def _compute_rotation_matrix(self):
        R_z = np.array([[np.cos(self.yaw), -np.sin(self.yaw), 0], [np.sin(self.yaw), np.cos(self.yaw), 0], [0, 0, 1]])
        R_y = np.array([[np.cos(self.pitch), 0, np.sin(self.pitch)], [0, 1, 0], [-np.sin(self.pitch), 0, np.cos(self.pitch)]])
        R_x = np.array([[1, 0, 0], [0, np.cos(self.roll), -np.sin(self.roll)], [0, np.sin(self.roll), np.cos(self.roll)]])
        R_body = R_z @ R_y @ R_x
        R_c2b = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        return R_body @ R_c2b

    def pixel_to_gps(self, u, v, depth):
        # 像素 -> 相机坐标
        x_c = (u - self.cx) / self.fx
        y_c = (v - self.cy) / self.fy
        cam_vec = np.array([x_c, y_c, 1.0]) * depth 
        # 相机坐标 -> NED
        p_ned = self.R_cam2ned @ cam_vec 
        # NED -> GPS
        Re = 6378137.0 
        d_north, d_east, d_down = p_ned[0], p_ned[1], p_ned[2]
        
        lat_new = self.lat_ref + np.degrees(d_north / Re)
        lon_new = self.lon_ref + np.degrees(d_east / (Re * np.cos(np.radians(self.lat_ref))))
        alt_new = self.alt_ref - d_down 
        dist_h = math.sqrt(d_north**2 + d_east**2)
        
        return lat_new, lon_new, alt_new, dist_h

def get_exif_data(image_path):
    with exiftool.ExifToolHelper() as et:
        metadata = et.get_metadata(image_path)[0]
    
    width = metadata.get('File:ImageWidth') or metadata.get('EXIF:ExifImageWidth')
    height = metadata.get('File:ImageHeight') or metadata.get('EXIF:ExifImageHeight')
    focal = metadata.get('Composite:FocalLength35efl') or metadata.get('EXIF:FocalLengthIn35mmFormat')
    lat = metadata.get('Composite:GPSLatitude')
    lon = metadata.get('Composite:GPSLongitude')
    alt = metadata.get('XMP:AbsoluteAltitude')
    if alt is None: alt = metadata.get('Composite:GPSAltitude')
    
    yaw = metadata.get('XMP:GimbalYawDegree', 0)
    pitch = metadata.get('XMP:GimbalPitchDegree', 0)
    roll = metadata.get('XMP:GimbalRollDegree', 0)

    return {
        'ImageWidth': int(width), 'ImageHeight': int(height),
        'FocalLength35efl': float(focal),
        'GPSLatitude': float(lat), 'GPSLongitude': float(lon),
        'AbsoluteAltitude': float(alt),
        'GimbalYawDegree': float(yaw), 'GimbalPitchDegree': float(pitch), 'GimbalRollDegree': float(roll)
    }

# ==========================================
# 新增：批量处理目标并生成 JSON 输出
# ==========================================
def process_objects_batch(sam3_results, depth_map, meta_data, scale_factor=1.0):
    """
    批量处理所有检测到的目标，计算每个目标的地理位置

    参数:
        sam3_results: SAM3 推理结果 (包含 boxes, scores)
        depth_map: 深度图
        meta_data: EXIF 元数据
        scale_factor: 深度缩放系数

    返回:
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

def generate_json_output(image_path, prompt, meta_data, objects):
    """
    生成最终的 JSON 格式输出

    返回格式参照用户提供的示例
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
            "gimbal_yaw_deg": meta_data['GimbalYawDegree']
        },
        "objects": objects
    }

    return output

# ==========================================
# 4. Streamlit 界面逻辑
# ==========================================

st.set_page_config(layout="wide", page_title="SAM3 + AI 定位系统")

st.title("🛰️ 无人机 SAM3 目标识别与定位系统 (Depth Pro + SAM3)")

# 初始化全局状态
if 'depth_map' not in st.session_state: st.session_state['depth_map'] = None
if 'meta_data' not in st.session_state: st.session_state['meta_data'] = None
if 'image_pil' not in st.session_state: st.session_state['image_pil'] = None
if 'sam3_results' not in st.session_state: st.session_state['sam3_results'] = None
if 'json_output' not in st.session_state: st.session_state['json_output'] = None

# 加载模型 (只会执行一次)
with st.spinner("正在初始化 AI 模型 (CUDA/CPU)..."):
    depth_model, depth_transform, depth_device = load_depth_pro_model()

    # SAM3 模型路径
    sam3_model_path = "../model/sam3"  # 根据你的实际路径调整
    sam3_model, sam3_processor, sam3_device = load_sam3_model(sam3_model_path)

    st.sidebar.success(f"✅ Depth Pro 已加载 (Device: {depth_device})")
    st.sidebar.success(f"✅ SAM3 已加载 (Device: {sam3_device})")

# 侧边栏
with st.sidebar:
    st.header("🎛️ 控制面板")

    # 图片路径输入
    default_path = "./DJI_20251125164840_0008_V.jpeg"
    img_path_input = st.text_input("📁 图片路径", default_path)

    # 自然语言提示词输入（新增）
    st.markdown("---")
    st.markdown("**🎯 目标识别**")
    text_prompt = st.text_input("目标描述 (自然语言)", "car", help="例如: car, person, tree, building")

    # SAM3 参数
    col1, col2 = st.columns(2)
    with col1:
        sam3_threshold = st.number_input("检测阈值", value=0.3, min_value=0.0, max_value=1.0, step=0.05)
    with col2:
        sam3_mask_threshold = st.number_input("掩码阈值", value=0.3, min_value=0.0, max_value=1.0, step=0.05)

    # 深度校准
    st.markdown("---")
    st.markdown("**📏 深度校准**")
    scale_factor = st.number_input("深度缩放系数", value=1.0, step=0.1, help="如果 DepthPro 的结果偏大或偏小，可在此调整")

    st.markdown("---")
    run_btn = st.button("🚀 开始分析", type="primary", use_container_width=True)

# 执行分析逻辑
if run_btn:
    if os.path.exists(img_path_input):
        try:
            status_bar = st.progress(0)
            status_text = st.empty()

            # 1. 读取 EXIF
            status_text.text("📋 正在读取 EXIF 元数据...")
            meta = get_exif_data(img_path_input)
            st.session_state['meta_data'] = meta
            status_bar.progress(20)

            # 2. 读取图片用于显示
            st.session_state['image_pil'] = Image.open(img_path_input)

            # 3. 运行 SAM3 目标检测
            status_text.text(f"🎯 正在运行 SAM3 目标识别 ('{text_prompt}')...")
            sam3_results = run_sam3_inference(
                img_path_input,
                text_prompt,
                sam3_model,
                sam3_processor,
                sam3_device,
                threshold=sam3_threshold,
                mask_threshold=sam3_mask_threshold
            )
            st.session_state['sam3_results'] = sam3_results
            status_bar.progress(50)

            # 4. 运行 Depth Pro 推理
            status_text.text("📏 正在进行 AI 深度估计...")
            raw_depth_map = get_depth_map(img_path_input, depth_model, depth_transform, depth_device)
            st.session_state['depth_map'] = raw_depth_map
            status_bar.progress(80)

            # 5. 批量处理所有目标并生成 JSON
            status_text.text("🌍 正在计算地理坐标...")
            objects = process_objects_batch(sam3_results, raw_depth_map, meta, scale_factor)
            json_output = generate_json_output(img_path_input, text_prompt, meta, objects)
            st.session_state['json_output'] = json_output

            status_bar.progress(100)
            status_text.text(f"✅ 处理完成！检测到 {len(objects)} 个目标")

        except Exception as e:
            st.error(f"❌ 处理出错: {e}")
            import traceback
            st.code(traceback.format_exc())
    else:
        st.error(f"❌ 找不到文件: {img_path_input}")

# 主显示区
if st.session_state['image_pil'] is not None and st.session_state['json_output'] is not None:
    json_data = st.session_state['json_output']

    # 顶部统计信息
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric("📸 文件名", json_data['file_info']['filename'])
    with col_stat2:
        st.metric("🎯 检测提示词", json_data['file_info']['prompt'])
    with col_stat3:
        st.metric("✅ 检测目标数", len(json_data['objects']))
    with col_stat4:
        st.metric("🕐 处理时间", json_data['file_info']['process_time'])

    st.divider()

    # 主内容区域
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📷 检测结果可视化")

        # 在图像上绘制边界框
        img_with_boxes = st.session_state['image_pil'].copy()

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(img_with_boxes)
        ax.axis('off')

        # 绘制每个目标的边界框
        for obj in json_data['objects']:
            bbox = obj['bbox']
            x0, y0, x1, y1 = bbox

            # 随机颜色
            color = np.random.random(3)

            # 绘制矩形
            rect = patches.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

            # 标签文本
            label = f"ID:{obj['id']} ({obj['confidence']:.2f})"
            ax.text(x0, y0 - 5, label, fontsize=10, color='white',
                   bbox=dict(facecolor=color, alpha=0.8, edgecolor='none', pad=2))

        st.pyplot(fig)
        plt.close()

        # 深度图可视化
        with st.expander("🗺️ 查看深度热力图"):
            depth_map = st.session_state['depth_map']
            st.image(depth_map * scale_factor, caption="Depth Pro Output (scaled)", clamp=True, channels='GRAY')

    with col2:
        st.subheader("📊 检测详情")

        # 无人机元数据
        with st.expander("✈️ 无人机元数据", expanded=True):
            drone_meta = json_data['drone_metadata']
            st.write(f"**纬度:** {drone_meta['latitude']:.6f}")
            st.write(f"**经度:** {drone_meta['longitude']:.6f}")
            st.write(f"**相对高度:** {drone_meta['relative_altitude_m']:.2f} m")
            st.write(f"**云台偏航角:** {drone_meta['gimbal_yaw_deg']:.2f}°")

        # 目标列表
        st.markdown("### 🎯 检测目标列表")
        for obj in json_data['objects']:
            with st.expander(f"目标 #{obj['id']} (置信度: {obj['confidence']:.2f})", expanded=False):
                st.markdown(f"**🌍 地理位置:**")
                st.write(f"- 纬度: `{obj['geolocation']['latitude']:.9f}`")
                st.write(f"- 经度: `{obj['geolocation']['longitude']:.9f}`")
                st.write(f"- 距离: `{obj['geolocation']['distance_m']:.2f} m`")

                st.markdown(f"**📍 像素坐标:**")
                st.write(f"- U: `{obj['pixel_coords']['u']:.2f}`")
                st.write(f"- V: `{obj['pixel_coords']['v']:.2f}`")

                st.markdown(f"**📦 边界框:**")
                st.write(f"`{obj['bbox']}`")

                # 地图
                st.map({
                    'lat': [obj['geolocation']['latitude']],
                    'lon': [obj['geolocation']['longitude']]
                }, zoom=18)

    # JSON 输出区域
    st.divider()
    st.subheader("📄 JSON 输出")

    col_json1, col_json2 = st.columns([3, 1])
    with col_json1:
        st.json(json_data, expanded=True)

    with col_json2:
        # 下载按钮
        json_str = json.dumps(json_data, ensure_ascii=False, indent=2)
        st.download_button(
            label="📥 下载 JSON",
            data=json_str,
            file_name=f"{json_data['file_info']['filename']}_results.json",
            mime="application/json",
            use_container_width=True
        )

        # 保存到本地按钮
        if st.button("💾 保存到本地", use_container_width=True):
            try:
                # 创建 results 目录（如果不存在）
                results_dir = os.path.join(os.path.dirname(__file__), "results")
                os.makedirs(results_dir, exist_ok=True)

                # 生成带时间戳的文件名
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_filename = os.path.splitext(json_data['file_info']['filename'])[0]
                output_filename = f"{base_filename}_results_{timestamp}.json"
                output_path = os.path.join(results_dir, output_filename)

                # 保存 JSON 文件
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(json_str)

                st.success(f"✅ 已保存到: {output_path}")
            except Exception as e:
                st.error(f"❌ 保存失败: {e}")

        # 复制按钮提示
        st.info("💡 提示：点击上方 JSON 可以折叠/展开查看")

else:
    st.info("👈 请在左侧输入图片路径和目标描述，然后点击【开始分析】按钮")