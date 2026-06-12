"""LLM 调用层 — Provider 调度 + 速率限制 + 重试"""
import logging
import random
import threading
import time

import yaml
from pathlib import Path

from fto_screen.providers.base import get_provider
from fto_screen.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


class RateLimiter:
    """滑动窗口速率限制器（线程安全）"""

    def __init__(self, max_rpm: int = 10):
        self.max_rpm = max_rpm
        self.interval = 60.0 / max_rpm  # 两次请求最小间隔
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self):
        """阻塞等待直到可以发送下一个请求"""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            wait_time = self.interval - elapsed
            if wait_time > 0:
                time.sleep(wait_time)
            self._last_call = time.monotonic()


# 全局速率限制器，在 configure_rate_limiter 中初始化
_rate_limiter: RateLimiter | None = None


def configure_rate_limiter(cfg: dict):
    """根据配置初始化全局速率限制器"""
    global _rate_limiter
    rpm = cfg.get("concurrency", {}).get("rpm", 0)
    if rpm > 0:
        _rate_limiter = RateLimiter(max_rpm=rpm)
        logger.info(f"速率限制: {rpm} 请求/分钟 (间隔 {60/rpm:.1f}s)")
    else:
        _rate_limiter = None


def get_rate_limiter() -> RateLimiter | None:
    return _rate_limiter


def load_models(path: str = None) -> dict:
    """加载 models.yaml"""
    if path is None:
        path = PROJECT_ROOT / "models.yaml"
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("models", {})


def get_model_info(model_name: str, models_data: dict = None) -> dict:
    """获取模型参数，未找到则返回保守默认值"""
    if models_data is None:
        models_data = load_models()
    if model_name in models_data:
        return models_data[model_name]
    for key in models_data:
        if model_name.startswith(key) or key.startswith(model_name):
            return models_data[key]
    logger.warning(f"模型 {model_name} 不在 models.yaml 中，使用保守默认值")
    return {"context_window": 32000, "pricing": [0, 0], "default_max_tokens": 4096}


def compute_batch_size(cfg: dict, models_data: dict = None) -> int:
    """
    根据模型上下文窗口自动计算最优 batch_size。

    保守估算：system≈8000, 单件≈4000, output_reserve=default_max_tokens
    上限 10 件/批
    """
    if models_data is None:
        models_data = load_models()

    llm_cfg = cfg.get("llm", {})
    model_name = llm_cfg.get("model", "")
    model_info = get_model_info(model_name, models_data)

    context_window = model_info.get("context_window", 32000)
    output_reserve = model_info.get("default_max_tokens", 4096)
    system_tokens = 8000
    per_patent_tokens = 4000

    available = context_window - system_tokens - output_reserve
    if available <= 0:
        return 1

    batch = max(1, min(available // per_patent_tokens, 10))

    manual = cfg.get("batch_size", 0)
    if manual and manual > 0:
        return min(manual, 10)

    return batch


def call_with_retry(system_prompt: str, user_prompt: str, cfg: dict) -> dict:
    """带速率限制和重试的 LLM 调用"""
    provider_name = cfg.get("llm", {}).get("provider", "anthropic")
    provider = get_provider(provider_name)

    llm_cfg = cfg.get("llm", {})
    max_retries = llm_cfg.get("max_retries", 5)
    base_delay = llm_cfg.get("retry_base_delay", 2)

    last_error = None
    for attempt in range(max_retries + 1):
        # 速率限制：在每次调用前等待
        limiter = get_rate_limiter()
        if limiter:
            limiter.wait()

        try:
            return provider.call(system_prompt, user_prompt, cfg)
        except Exception as e:
            last_error = e
            err_str = str(e)
            # 业务错误不重试
            if any(code in err_str for code in ["400", "401", "403"]):
                logger.error(f"业务错误不重试: {err_str}")
                raise
            # 超时/429/5xx：指数退避重试
            if attempt < max_retries:
                # 429 特别处理：加倍等待
                if "429" in err_str:
                    delay = base_delay * (2 ** (attempt + 1)) + random.uniform(1, 3)
                else:
                    delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                logger.warning(f"第 {attempt + 1} 次重试，等待 {delay:.1f}s: {err_str}")
                time.sleep(delay)
            else:
                logger.error(f"重试 {max_retries} 次后仍失败: {err_str}")
    raise last_error
