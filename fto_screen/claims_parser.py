"""独立权利要求提取"""
import logging
import re

logger = logging.getLogger(__name__)


def parse_claims(claims_text: str, cfg: dict) -> dict:
    """
    从权利要求全文切分出各权项，识别独权。

    返回:
        {
            "independent_claims": [(序号, 文本), ...],
            "parse_flag": None | "claims_parse_failed",
            "all_claims": [(序号, 文本), ...]  # 切分出的全部权项
        }
    """
    if not isinstance(claims_text, str) or not claims_text.strip():
        return {
            "independent_claims": [],
            "parse_flag": "claims_parse_failed",
            "all_claims": [],
        }

    # 清理：去除 CSV/Excel 导出常见的包裹引号
    text = claims_text.strip()
    if text.startswith('"') and text.endswith('"') and len(text) > 1:
        text = text[1:-1]

    # F2.1 切分：行首"数字+．/./、" 模式
    segments = _split_claims(text)

    if not segments:
        return {
            "independent_claims": [],
            "parse_flag": "claims_parse_failed",
            "all_claims": [],
        }

    # F2.2 判定独权
    ref_keywords = cfg.get("claim_reference_keywords", [
        "根据权利要求", "如权利要求", "按照权利要求",
        "according to claim", "as claimed in claim", "of claim",
    ])

    independent = []
    for seq, text in segments:
        if not _is_dependent(text, ref_keywords):
            independent.append((seq, text))

    # F2.3 兜底：一条独权都识别不出
    if not independent:
        logger.debug(f"未识别出独权（共 {len(segments)} 条权项），触发兜底逻辑")
        return {
            "independent_claims": [],
            "parse_flag": "claims_parse_failed",
            "all_claims": segments,
        }

    return {
        "independent_claims": independent,
        "parse_flag": None,
        "all_claims": segments,
    }


def _split_claims(text: str) -> list[tuple[int, str]]:
    """按权项编号切分，返回 [(序号, 文本), ...]"""
    # 匹配行首或文本开头的权项编号：1. / 1．/ 1、 等
    # 允许编号前有空白，兼容 "  1." 格式
    pattern = re.compile(r"(?:^|\n)\s*(\d+)\s*[.．、]\s*")
    matches = list(pattern.finditer(text))

    if not matches:
        return []

    claims = []
    for i, m in enumerate(matches):
        seq = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        claim_text = text[start:end].strip()
        if claim_text:
            claims.append((seq, claim_text))

    return claims


def _is_dependent(claim_text: str, ref_keywords: list[str]) -> bool:
    """判断是否为从属权利要求"""
    text_lower = claim_text.lower()
    for kw in ref_keywords:
        if kw.lower() in text_lower:
            return True
    return False
