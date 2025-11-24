"""Baidu Facade API 服务（标注为 UNUSED）

本文件仅用于保留历史实现，当前默认不使用百度接口。
若未来需要启用，请将本文件恢复为可导入模块或在调度器中显式加载。
"""

import requests
import base64
import logging
import time

logger = logging.getLogger(__name__)

class BaiduFacadeService:
    """百度门面（Facade）识别 API 封装（保留版）"""
    def __init__(self, api_key, secret_key):
        self.api_key = api_key
        self.secret_key = secret_key
        self.auth_url = "https://aip.baidubce.com/oauth/2.0/token"
        self.recognize_url = "https://aip.baidubce.com/rest/2.0/ocr/v1/facade"
        self._access_token = None
        self._token_expiry_time = 0

    def get_access_token(self):
        # 缓存 token，有效期内直接复用
        if self._access_token and time.time() < self._token_expiry_time:
            return self._access_token

        if not self.api_key or not self.secret_key:
            logger.error("Baidu API Key 或 Secret Key 未提供")
            return None

        params = {"grant_type": "client_credentials", "client_id": self.api_key, "client_secret": self.secret_key}
        try:
            response = requests.post(self.auth_url, params=params, timeout=5)
            response.raise_for_status()
            result = response.json()
            self._access_token = result.get("access_token")
            expires_in = result.get("expires_in", 3600) - 60
            self._token_expiry_time = time.time() + expires_in
            logger.info("成功获取并缓存 Baidu access_token")
            return self._access_token
        except requests.exceptions.RequestException as e:
            logger.error(f"获取 Baidu access_token 失败: {e}")
            return None

    def recognize(self, image_bytes):
        access_token = self.get_access_token()
        if not access_token:
            return {'success': False, 'error': '无法获取 Baidu access_token，请检查密钥与网络'}

        try:
            img_base64 = base64.b64encode(image_bytes).decode('utf-8')
            headers = {'Content-Type': 'application/x-www-form-urlencoded'}
            url = f"{self.recognize_url}?access_token={access_token}"
            data = {'image': img_base64}

            response = requests.post(url, headers=headers, data=data, timeout=10)
            response.raise_for_status()
            result = response.json()

            if "error_msg" in result:
                logger.error(f"Baidu API 错误: {result['error_msg']}")
                return {'success': False, 'error': result['error_msg']}

            # 结构健壮性判断
            results = result.get('results') or {}
            facade_num = results.get('facade_num') or len(results.get('facade_result', []) or [])
            if results and facade_num > 0:
                first_match = (results.get('facade_result') or [])[0]
                landmark_name = (first_match or {}).get('name', 'Unknown Facade')
                if landmark_name == 'Not Found':
                    return {'success': False, 'error': 'Baidu API 未识别到门面'}
                return {'success': True, 'landmark': landmark_name, 'source': 'Baidu Facade API'}
            else:
                return {'success': False, 'error': 'Baidu API 未识别到门面'}
        except requests.exceptions.RequestException as e:
            logger.error(f"调用 Baidu API 网络异常: {e}")
            return {'success': False, 'error': f'Baidu API 网络异常: {e}'}
        except Exception as e:
            logger.error(f"处理 Baidu API 响应异常: {e}")
            return {'success': False, 'error': f'Baidu API 响应异常: {e}'}
