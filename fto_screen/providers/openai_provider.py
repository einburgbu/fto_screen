"""OpenAI 兼容 Provider（含 DeepSeek、vLLM 等兼容接口）"""
import logging
import os

logger = logging.getLogger(__name__)


class OpenAIProvider:
    """兼容 OpenAI API 及所有 OpenAI 格式兼容服务"""

    def call(self, system_prompt: str, user_prompt: str, cfg: dict) -> dict:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

        client = self._build_client(cfg)
        llm_cfg = cfg.get("llm", {})

        response = client.chat.completions.create(
            model=llm_cfg.get("model", "gpt-4o-mini"),
            max_tokens=llm_cfg.get("max_tokens", 4096),
            temperature=llm_cfg.get("temperature", 0),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            timeout=llm_cfg.get("timeout", 120),
        )

        choice = response.choices[0]
        raw = choice.message.content or ""

        usage = {}
        if response.usage:
            usage = {
                "input_tokens": response.usage.prompt_tokens or 0,
                "output_tokens": response.usage.completion_tokens or 0,
            }

        return {
            "raw_response": raw,
            "model": response.model or llm_cfg.get("model", ""),
            "usage": usage,
        }

    def _build_client(self, cfg: dict):
        from openai import OpenAI

        llm_cfg = cfg.get("llm", {})
        api_key = (
            os.environ.get("OPENAI_API_KEY")
            or llm_cfg.get("api_key", "")
        )
        if not api_key:
            raise RuntimeError("未找到 API Key：请设置 OPENAI_API_KEY 或 config llm.api_key")

        base_url = os.environ.get("OPENAI_BASE_URL") or llm_cfg.get("base_url", "")
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)
