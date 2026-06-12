"""Anthropic / Ark 代理 Provider"""
import logging
import os

from anthropic import Anthropic

logger = logging.getLogger(__name__)


class AnthropicProvider:
    """兼容直连 Anthropic 和火山引擎 Ark 代理"""

    def call(self, system_prompt: str, user_prompt: str, cfg: dict) -> dict:
        client = self._build_client(cfg)
        llm_cfg = cfg.get("llm", {})

        message = client.messages.create(
            model=llm_cfg.get("model", "claude-haiku-4-5-20251001"),
            max_tokens=llm_cfg.get("max_tokens", 8192),
            temperature=llm_cfg.get("temperature", 0),
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=llm_cfg.get("timeout", 120),
        )

        raw = self._extract_text(message)
        usage = {}
        if message.usage:
            usage = {
                "input_tokens": getattr(message.usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(message.usage, "output_tokens", 0) or 0,
            }

        return {
            "raw_response": raw,
            "model": getattr(message, "model", llm_cfg.get("model", "")),
            "usage": usage,
        }

    def _build_client(self, cfg: dict) -> Anthropic:
        llm_cfg = cfg.get("llm", {})
        api_key = (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or llm_cfg.get("api_key", "")
        )
        if not api_key:
            raise RuntimeError("未找到 API Key：请设置 ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN 或 config llm.api_key")

        base_url = os.environ.get("ANTHROPIC_BASE_URL") or llm_cfg.get("base_url", "")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return Anthropic(**kwargs)

    @staticmethod
    def _extract_text(message) -> str:
        for block in message.content:
            if hasattr(block, "type") and block.type == "text" and hasattr(block, "text") and block.text:
                return block.text
        for block in message.content:
            if hasattr(block, "type") and block.type == "thinking" and hasattr(block, "thinking") and block.thinking:
                return block.thinking
        for block in message.content:
            if hasattr(block, "text") and block.text:
                return block.text
        return ""
