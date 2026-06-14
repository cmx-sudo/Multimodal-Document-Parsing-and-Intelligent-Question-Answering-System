"""
VLM 客户端
支持多个 VLM 提供商：阿里云百炼(Qwen-VL)、DeepSeek、OpenAI
"""

import base64
import httpx
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from abc import ABC, abstractmethod

from app.core import logger, settings


class BaseVLMClient(ABC):
    """VLM 客户端基类"""
    
    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """发送聊天请求"""
        pass
    
    def _encode_image(self, image_path: str) -> str:
        """将图像编码为 base64"""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        with open(path, "rb") as f:
            image_data = f.read()
        
        return base64.b64encode(image_data).decode("utf-8")
    
    def _get_image_media_type(self, image_path: str) -> str:
        """获取图像 MIME 类型"""
        suffix = Path(image_path).suffix.lower()
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        return media_types.get(suffix, "image/png")


class DashScopeClient(BaseVLMClient):
    """阿里云百炼客户端 (Qwen-VL)"""
    
    def __init__(
        self,
        api_key: str = None,
        model: str = "qwen-vl-max",
    ):
        self.api_key = api_key or settings.VLM_API_KEY
        self.model = model
        self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """发送聊天请求"""
        # 构建多模态消息
        formatted_messages = self._format_messages(messages, images)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7),
        }
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
        
        return {
            "content": result["choices"][0]["message"]["content"],
            "usage": result.get("usage", {}),
            "model": self.model,
        }
    
    def _format_messages(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """格式化消息为 Qwen-VL 格式"""
        formatted = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "user" and images:
                # 构建多模态内容
                content_parts = []
                
                # 添加图像
                for img_path in images:
                    try:
                        base64_img = self._encode_image(img_path)
                        media_type = self._get_image_media_type(img_path)
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_img}"
                            }
                        })
                    except Exception as e:
                        logger.warning(f"图像编码失败: {e}")
                
                # 添加文本
                content_parts.append({
                    "type": "text",
                    "text": content
                })
                
                formatted.append({
                    "role": role,
                    "content": content_parts
                })
            else:
                formatted.append({
                    "role": role,
                    "content": content
                })
        
        return formatted


class DeepSeekClient(BaseVLMClient):
    """DeepSeek VL 客户端"""
    
    def __init__(
        self,
        api_key: str = None,
        model: str = "deepseek-vl2",
        base_url: str = "https://api.siliconflow.cn/v1",
    ):
        self.api_key = api_key or settings.VLM_API_KEY
        self.model = model
        self.base_url = base_url or settings.VLM_BASE_URL
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """发送聊天请求"""
        formatted_messages = self._format_messages(messages, images)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7),
        }
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
        
        return {
            "content": result["choices"][0]["message"]["content"],
            "usage": result.get("usage", {}),
            "model": self.model,
        }
    
    def _format_messages(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """格式化消息"""
        formatted = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "user" and images:
                content_parts = []
                
                for img_path in images:
                    try:
                        base64_img = self._encode_image(img_path)
                        media_type = self._get_image_media_type(img_path)
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_img}"
                            }
                        })
                    except Exception as e:
                        logger.warning(f"图像编码失败: {e}")
                
                content_parts.append({
                    "type": "text",
                    "text": content
                })
                
                formatted.append({
                    "role": role,
                    "content": content_parts
                })
            else:
                formatted.append({
                    "role": role,
                    "content": content
                })
        
        return formatted


class OpenAIClient(BaseVLMClient):
    """OpenAI GPT-4o 客户端"""
    
    def __init__(
        self,
        api_key: str = None,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
    ):
        self.api_key = api_key or settings.VLM_API_KEY
        self.model = model
        self.base_url = base_url or settings.VLM_BASE_URL
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """发送聊天请求"""
        formatted_messages = self._format_messages(messages, images)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7),
        }
        
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            result = response.json()
        
        return {
            "content": result["choices"][0]["message"]["content"],
            "usage": result.get("usage", {}),
            "model": self.model,
        }
    
    def _format_messages(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """格式化消息为 OpenAI 格式"""
        formatted = []
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "user" and images:
                content_parts = []
                
                for img_path in images:
                    try:
                        base64_img = self._encode_image(img_path)
                        media_type = self._get_image_media_type(img_path)
                        content_parts.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{base64_img}",
                                "detail": "high"
                            }
                        })
                    except Exception as e:
                        logger.warning(f"图像编码失败: {e}")
                
                content_parts.append({
                    "type": "text",
                    "text": content
                })
                
                formatted.append({
                    "role": role,
                    "content": content_parts
                })
            else:
                formatted.append({
                    "role": role,
                    "content": content
                })
        
        return formatted


class VLMClient:
    """统一的 VLM 客户端"""
    
    def __init__(
        self,
        provider: str = None,
        model: str = None,
        api_key: str = None,
        base_url: str = None,
    ):
        """
        初始化 VLM 客户端
        
        Args:
            provider: 提供商 (dashscope, deepseek, openai)
            model: 模型名称
            api_key: API 密钥
            base_url: API 基础 URL
        """
        self.provider = provider or settings.VLM_PROVIDER
        self.model = model or settings.VLM_MODEL
        self.api_key = api_key or settings.VLM_API_KEY
        self.base_url = base_url or settings.VLM_BASE_URL
        
        self._client = self._create_client()
    
    def _create_client(self) -> BaseVLMClient:
        """创建对应的客户端"""
        if self.provider == "dashscope":
            return DashScopeClient(
                api_key=self.api_key,
                model=self.model,
            )
        elif self.provider == "deepseek":
            return DeepSeekClient(
                api_key=self.api_key,
                model=self.model,
                base_url=self.base_url,
            )
        elif self.provider == "openai":
            return OpenAIClient(
                api_key=self.api_key,
                model=self.model,
                base_url=self.base_url,
            )
        else:
            raise ValueError(f"不支持的 VLM 提供商: {self.provider}")
    
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        images: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """发送聊天请求"""
        return await self._client.chat(messages, images, **kwargs)
    
    async def generate(
        self,
        prompt: str,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """简化的生成接口"""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        result = await self.chat(messages, images, **kwargs)
        return result["content"]
