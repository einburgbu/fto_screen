"""Prompt 构建"""
import hashlib
from pathlib import Path

from fto_screen.config import PROJECT_ROOT


SYSTEM_PROMPT_HEADER = """你是专利FTO粗筛分类器。依据下方《标引指南》对专利做三分类。

规则：
1. 输出合法JSON，不输出任何其他文字、不使用markdown围栏。
2. verdict 只能取：不相关、保留、不确定。
3. 判定"不相关"的唯一条件：该专利全部独立权利要求均与指南五大方案（A–E）的任何结构特征无交集。只要任何一条独立权利要求可能涉及，必须判"保留"。
4. 严禁只依据权利要求1判断，必须逐条检查我提供的每一条独立权利要求。
5. reason 必须引用权利要求中的具体技术特征原文词语，禁止使用"与排烟无关"这类无引用的结论性表述。
6. 任何犹豫、信息不足、文本不清，一律判"不确定"。
7. 数值范围与指南参数不一致不构成"不相关"的理由（指南规则R8）。

以下是《标引指南》全文：
"""


def load_guide(guide_path: str) -> tuple[str, str]:
    """加载标引指南，返回 (全文, hash前8位)"""
    p = Path(guide_path)
    if not p.is_absolute():
        # 相对路径：先试 cwd，再试项目根目录
        if not p.exists():
            p = PROJECT_ROOT / guide_path
    if not p.exists():
        raise FileNotFoundError(f"指南文件不存在: {guide_path}（已查找 cwd 和 {PROJECT_ROOT}）")
    content = p.read_text(encoding="utf-8")
    guide_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return content, guide_hash


def build_system_prompt(guide_text: str, batch_size: int = 1) -> str:
    """构建 system prompt，根据批量大小调整输出指令"""
    if batch_size > 1:
        output_instruction = (
            f"本次输入包含多件专利，请逐件独立分类。\n"
            f"输出一个JSON数组，每个元素对应一件专利，按输入顺序排列。\n"
            f'每个元素格式：{{"id": "专利编号", "verdict": "...", "reason": "...", '
            f'"hit_codes": [...], "triggered_rules": [...], "confidence": "high|medium|low"}}\n'
            f"各件专利之间必须独立判断，不得互相影响。"
        )
    else:
        output_instruction = (
            f'输出一个JSON对象：\n'
            f'{{"verdict": "...", "reason": "...", "hit_codes": [...], '
            f'"triggered_rules": [...], "confidence": "high|medium|low"}}'
        )
    return SYSTEM_PROMPT_HEADER + guide_text + "\n" + output_instruction


def build_single_user_prompt(patent: dict, claims_result: dict, cfg: dict) -> tuple[str, bool]:
    """构建单件专利的 user prompt 片段，返回 (文本, 是否截断)"""
    title = patent.get("title", "")
    applicant = patent.get("applicant", "")
    cpc = patent.get("cpc", "")
    abstract = patent.get("abstract", "")

    independent_claims = claims_result["independent_claims"]
    parse_flag = claims_result["parse_flag"]

    if parse_flag == "claims_parse_failed":
        claims_block = f"【权利要求全文（未能切分，请自行识别全部独立权利要求）】\n{patent.get('claims', '')}"
    else:
        lines = []
        n = len(independent_claims)
        for i, (seq, text) in enumerate(independent_claims, 1):
            lines.append(f"独权{i}（权利要求{seq}）：{text}")
        claims_block = f"【独立权利要求】（共{n}条，请逐条判断）\n" + "\n".join(lines)

    prompt = f"""【标题】{title}
【申请人】{applicant}
【CPC】{cpc}
【摘要】{abstract}
{claims_block}"""

    budget = cfg.get("token_budget", 9600)
    truncated = False
    if len(prompt) > budget:
        prompt, truncated = _truncate(prompt, abstract, independent_claims, parse_flag, patent, budget, cfg)

    return prompt, truncated


def build_batch_user_prompt(patents: list[dict], claims_results: list[dict],
                            cfg: dict) -> tuple[str, list[bool]]:
    """
    构建批量 user prompt，返回 (prompt文本, 各件截断标记列表)

    patents: [patent_row_dict, ...]
    claims_results: [parse_claims_result, ...]
    """
    per_patent_budget = cfg.get("token_budget", 9600)
    truncated_flags = []
    sections = []

    for i, (patent, claims_result) in enumerate(zip(patents, claims_results)):
        pid = str(patent.get("id", "")).strip()
        section, trunc = build_single_user_prompt(patent, claims_result, cfg)
        truncated_flags.append(trunc)
        sections.append(f"=== 专利 {i+1}/{len(patents)} 编号：{pid} ===\n{section}")

    header = f"请对以下 {len(patents)} 件专利逐件独立分类：\n"
    return header + "\n\n".join(sections), truncated_flags


def _truncate(prompt: str, abstract: str, independent_claims: list,
              parse_flag, patent: dict, budget: int, cfg: dict) -> tuple[str, bool]:
    """按截断策略处理超长 prompt"""
    truncated = True
    keep_ratio = cfg.get("truncation", {}).get("independent_claim_keep_ratio", 0.6)

    title = patent.get("title", "")
    applicant = patent.get("applicant", "")
    cpc = patent.get("cpc", "")
    claims_raw = patent.get("claims", "")

    header = f"【标题】{title}\n【申请人】{applicant}\n【CPC】{cpc}\n"
    header_len = len(header)

    if parse_flag == "claims_parse_failed":
        claims_block = f"【权利要求全文（未能切分，请自行识别全部独立权利要求）】\n{claims_raw[:budget - header_len - 200]}"
        truncated_abstract = abstract[:100]
    else:
        truncated_claims = []
        for seq, text in independent_claims:
            keep_len = int(len(text) * keep_ratio)
            truncated_claims.append((seq, text[:keep_len]))

        n = len(truncated_claims)
        lines = []
        for i, (seq, text) in enumerate(truncated_claims, 1):
            lines.append(f"独权{i}（权利要求{seq}）：{text}")
        claims_block = f"【独立权利要求】（共{n}条，请逐条判断）\n" + "\n".join(lines)

        abstract_budget = budget - header_len - len(claims_block) - 10
        if abstract_budget < 100:
            abstract_budget = 100
        truncated_abstract = abstract[:abstract_budget]

    prompt = f"{header}【摘要】{truncated_abstract}\n{claims_block}"
    return prompt, truncated


def compute_guide_hash(guide_path: str) -> str:
    p = Path(guide_path)
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / guide_path
    if not p.exists():
        return "N/A"
    content = p.read_text(encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
