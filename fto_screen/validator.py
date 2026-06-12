"""结果解析与校验"""
import json
import logging
import re

logger = logging.getLogger(__name__)

VALID_VERDICTS = {"不相关", "保留", "不确定"}
VALID_CONFIDENCES = {"high", "medium", "low"}

# 合法 hit_codes 展开列表
VALID_HIT_CODES = set()
for group in ["A1", "A2", "A3", "B1", "B2", "B3", "B4", "B5",
              "C1", "D1", "D2", "D3", "D4", "D5",
              "E1", "E2", "E3", "E4"]:
    VALID_HIT_CODES.add(group)


def parse_response(raw: str, cfg: dict = None) -> dict:
    """
    解析 LLM 返回的 JSON，返回标准化结果。
    支持单件 JSON 对象和批量 JSON 数组。
    """
    text = raw.strip()

    # 剥离 markdown 代码围栏
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {
            "verdict": "解析失败",
            "reason": "",
            "hit_codes": [],
            "triggered_rules": [],
            "confidence": "low",
            "parse_error": "json_decode_failed",
        }

    # 批量模式：返回数组
    if isinstance(data, list):
        return {
            "batch": True,
            "items": [_normalize_item(item) for item in data],
        }

    # 单件模式
    return _normalize_item(data)


def _normalize_item(data: dict) -> dict:
    """将单个 JSON 对象标准化为统一格式"""
    return {
        "verdict": str(data.get("verdict", "")).strip(),
        "reason": str(data.get("reason", "")).strip(),
        "hit_codes": data.get("hit_codes", []) or [],
        "triggered_rules": data.get("triggered_rules", []) or [],
        "confidence": str(data.get("confidence", "low")).strip().lower(),
        "id": str(data.get("id", "")).strip() if data.get("id") else "",
        "parse_error": None,
    }


def validate_result(parsed: dict, flags: dict, cfg: dict) -> dict:
    """
    业务校验 + 执行门槛判定。

    flags: {"parse_flag": ..., "truncated": ..., "parse_error": ...}
    返回: {
        "verdict": str (可能降级),
        "validation_flags": [...],
        "executable": bool  # 是否进入可执行不相关清单
    }
    """
    validation_flags = []
    verdict = parsed["verdict"]

    # 业务校验
    if verdict not in VALID_VERDICTS:
        validation_flags.append("invalid_verdict")
        verdict = "不确定"

    if verdict == "不相关":
        if not parsed["reason"] or len(parsed["reason"]) < cfg.get("min_reason_length", 15):
            validation_flags.append("reason_too_short")
            verdict = "不确定"

        if parsed["hit_codes"]:
            validation_flags.append("irrelevant_with_hit_codes")
            verdict = "不确定"

    # hit_codes 合法性
    for code in parsed["hit_codes"]:
        if code not in VALID_HIT_CODES:
            validation_flags.append(f"invalid_hit_code:{code}")

    # 兜底：parse_flag=claims_parse_failed 时，不相关降级为不确定
    if flags.get("parse_flag") == "claims_parse_failed" and verdict == "不相关":
        validation_flags.append("claims_parse_failed_downgrade")
        verdict = "不确定"

    # 执行门槛 F5.4
    executable = False
    if verdict == "不相关":
        gate = cfg.get("execution_gate", {})
        if (parsed["confidence"] == "high"
                and not flags.get("truncated")
                and not flags.get("parse_failed")
                and not flags.get("parse_error")
                and not validation_flags):
            executable = True

    return {
        "verdict": verdict,
        "validation_flags": validation_flags,
        "executable": executable,
    }
