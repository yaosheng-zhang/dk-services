import os
import json
import math
import subprocess
import shutil
import tempfile
import requests
from pathlib import Path
from utils.logger import get_logger

logger = get_logger('GeoCalculator')


class GeoCalculator:
    def __init__(self, base_dir, relative_path):
        self.valid = False
        self.meta = {}
        self.temp_file_path = None

        image_path = os.path.join(base_dir, relative_path)
        if str(base_dir).startswith(('http://', 'https://')):
            self.image_source = image_path
            self.is_url = True
            self.local_path = None
        else:
            self.image_source = image_path
            self.is_url = False
            self.local_path = Path(self.image_source)

        try:
            self._load_metadata()

            if self.valid:
                self._init_pinhole_params()
            else:
                logger.warning(f"图片无法进行地理计算: {self.image_source}")
        finally:
            self._cleanup()

    def _download_image(self, url):
        try:
            temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg')
            os.close(temp_fd)

            with requests.get(url, stream=True, timeout=10) as r:
                r.raise_for_status()
                with open(temp_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

            return Path(temp_path)
        except Exception as e:
            logger.error(f"图片下载失败: {e}")
            return None

    def _cleanup(self):
        if self.temp_file_path and os.path.exists(self.temp_file_path):
            try:
                os.remove(self.temp_file_path)
            except Exception as e:
                logger.warning(f"临时文件清理失败: {e}")

    def _load_metadata(self):
        target_path = None

        if self.is_url:
            logger.debug(f"正在下载云端图片: {self.image_source}")
            target_path = self._download_image(self.image_source)
            if not target_path:
                return
            self.temp_file_path = target_path
        else:
            if not self.local_path.exists():
                logger.error(f"本地文件不存在: {self.local_path}")
                return
            target_path = self.local_path

        if not shutil.which("exiftool"):
            logger.error("系统未安装 'exiftool'")
            return

        startupinfo = None
        if os.name == 'nt':
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        cmd = ['exiftool', '-json', '-n', str(target_path)]
        try:
            result = subprocess.check_output(cmd, stderr=subprocess.STDOUT, startupinfo=startupinfo)
            data_list = json.loads(result.decode('utf-8'))

            if not data_list:
                logger.error("ExifTool 返回数据为空")
                return

            data = data_list[0]

            lat = float(data.get('GPSLatitude', 0))
            lon = float(data.get('GPSLongitude', 0))

            if lat == 0 and lon == 0:
                logger.warning("未发现有效 GPS 信息")
                return

            self.meta = {
                'lat': lat,
                'lon': lon,
                'alt': float(data.get('RelativeAltitude', 75.0)),
                'yaw': float(data.get('GimbalYawDegree', data.get('FlightYawDegree', 0))),
                'w': int(data.get('ImageWidth', 0)),
                'h': int(data.get('ImageHeight', 0)),
                'f': float(data.get('FocalLength', 6.72))
            }
            self.valid = True

        except subprocess.CalledProcessError as e:
            logger.error(f"ExifTool 调用失败: {e.output.decode('utf-8', errors='ignore')}")
        except Exception as e:
            logger.error(f"元数据解析异常: {e}")

    def _init_pinhole_params(self):
        m = self.meta
        try:
            self.sensor_w = 36.0 * (m['f'] / 24.0)

            if m['f'] * m['w'] > 0:
                self.gsd = (m['alt'] * self.sensor_w) / (m['f'] * m['w'])
            else:
                self.gsd = 0
                self.valid = False

            self.cx = m['w'] / 2
            self.cy = m['h'] / 2
            self.R_EARTH = 6378137.0
        except Exception as e:
            logger.error(f"参数初始化失败: {e}")
            self.valid = False

    def pixel_to_gps(self, u, v):
        if not self.valid:
            return None, None

        m = self.meta

        dx_img = (u - self.cx) * self.gsd
        dy_img = (self.cy - v) * self.gsd

        theta = math.radians(m['yaw'])
        d_east = dx_img * math.cos(theta) + dy_img * math.sin(theta)
        d_north = -dx_img * math.sin(theta) + dy_img * math.cos(theta)

        rad_lat = math.radians(m['lat'])
        delta_lat = (d_north / self.R_EARTH) * (180.0 / math.pi)
        delta_lon = (d_east / (self.R_EARTH * math.cos(rad_lat))) * (180.0 / math.pi)

        return m['lat'] + delta_lat, m['lon'] + delta_lon
