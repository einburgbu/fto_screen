"""LLM Provider 协议定义"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    """所有 LLM 供应商适配器必须实现此协议"""

    def call(self, system_prompt: str, user_prompt: str, cfg: dict) -> dict:
        """
        调用 LLM，返回:
        {
            "raw_response": str,
            "model": str,
            "usage": {"input_tokens": int, "output_tokens": int},
        }
        """
        ...


def get_provider(provider_name: str) -> LLMProvider:
    """根据名称返回 provider 实例"""
    if provider_name == "anthropic":
        from fto_screen.providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    if provider_name == "openai":
        from fto_screen.providers.openai_provider import OpenAIProvider
        return OpenAIProvider()
    raise ValueError(f"未知 provider: {provider_name}，支持: anthropic, openai")
