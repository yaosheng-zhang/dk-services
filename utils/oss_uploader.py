"""
公共 OSS 工具类
用于统一管理阿里云 OSS 上传功能
"""
import oss2
import os
from utils.logger import get_logger

logger = get_logger('OSS')


class OSSUploader:
    """阿里云 OSS 上传工具类"""

    def __init__(self, access_key_id, access_key_secret, endpoint, bucket_name):
        self.access_key_id = access_key_id
        self.access_key_secret = access_key_secret
        self.endpoint = endpoint
        self.bucket_name = bucket_name
        self.bucket = None

        self._init_oss_client()

    def _init_oss_client(self):
        try:
            if not self.access_key_id or not self.access_key_secret:
                logger.warning("AccessKey 未配置，OSS 上传功能将不可用")
                return

            auth = oss2.Auth(self.access_key_id, self.access_key_secret)
            self.bucket = oss2.Bucket(auth, self.endpoint, self.bucket_name)

            logger.info(f"客户端初始化成功 | Bucket: {self.bucket_name} | Endpoint: {self.endpoint}")

        except Exception as e:
            logger.error(f"客户端初始化失败: {e}")
            self.bucket = None

    def upload_file(self, local_file_path, oss_relative_path):
        if self.bucket is None:
            logger.debug("客户端未初始化，跳过上传")
            return None

        if not os.path.exists(local_file_path):
            logger.warning(f"本地文件不存在: {local_file_path}")
            return None

        try:
            with open(local_file_path, 'rb') as f:
                result = self.bucket.put_object(oss_relative_path, f)

            if result.status == 200:
                logger.info(f"文件上传成功 | {local_file_path} -> {oss_relative_path}")
                return oss_relative_path
            else:
                logger.warning(f"文件上传失败，状态码: {result.status}")
                return None

        except Exception as e:
            logger.error(f"上传异常: {e}", exc_info=True)
            return None

    def upload_files(self, file_list, oss_base_path=""):
        oss_paths = []

        for local_path in file_list:
            if not os.path.isfile(local_path):
                continue

            filename = os.path.basename(local_path)
            oss_relative_path = os.path.join(oss_base_path, filename).replace("\\", "/")

            oss_path = self.upload_file(local_path, oss_relative_path)
            if oss_path:
                oss_paths.append(oss_path)

        return oss_paths

    def is_available(self):
        return self.bucket is not None

    def download_file(self, oss_url, local_file_path):
        if self.bucket is None:
            logger.debug("客户端未初始化，无法下载")
            return False

        try:
            if oss_url.startswith('http://') or oss_url.startswith('https://'):
                url_parts = oss_url.split('/', 3)
                if len(url_parts) >= 4:
                    oss_relative_path = url_parts[3]
                else:
                    logger.warning(f"URL 格式不正确: {oss_url}")
                    return False
            else:
                oss_relative_path = oss_url

            local_dir = os.path.dirname(local_file_path)
            if local_dir:
                os.makedirs(local_dir, exist_ok=True)

            self.bucket.get_object_to_file(oss_relative_path, local_file_path)

            if os.path.exists(local_file_path):
                logger.info(f"文件下载成功 | {oss_relative_path} -> {local_file_path}")
                return True
            else:
                logger.warning("文件下载失败: 本地文件不存在")
                return False

        except oss2.exceptions.NoSuchKey:
            logger.warning(f"文件不存在: {oss_url}")
            return False
        except Exception as e:
            logger.error(f"下载异常: {e}", exc_info=True)
            return False
