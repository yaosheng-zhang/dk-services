# handlers/__init__.py
"""
Handler 模块

支持插件化架构：
- 每个 Handler 在独立的子目录中
- 通过 handler.yaml 定义元数据
- 由 registry.py 自动发现和加载
"""

from .base_handler import MessageHandler
from .registry import HandlerRegistry

__all__ = ['MessageHandler', 'HandlerRegistry']
