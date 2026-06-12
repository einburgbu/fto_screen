"""金标准评测模式"""
import csv
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_gold(gold_path: str) -> pd.DataFrame:
    """加载金标准文件"""
    p = Path(gold_path)
    if not p.exists():
        raise FileNotFoundError(f"金标准文件不存在: {gold_path}")
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p, dtype=str)
    return pd.read_excel(p, dtype=str)


def run_eval(records: list[dict], gold_df: pd.DataFrame, cfg: dict, out_dir: str):
    """
    执行金标准评测。

    records: results.jsonl 中加载的全量结果
    gold_df: 金标准 DataFrame (id, human_label)
    """
    keep_labels = cfg.get("eval", {}).get("human_label_map", {}).get(
        "keep_labels", ["低相关", "高相关", "待澄清"]
    )

    # 构建结果索引
    result_map = {r["id"]: r for r in records}

    # 合并
    gold_df = gold_df.rename(columns={gold_df.columns[0]: "id", gold_df.columns[1]: "human_label"})
    gold_df["id"] = gold_df["id"].str.strip()
    gold_df["human_label"] = gold_df["human_label"].str.strip()

    # 人类标签 → 是否应保留
    gold_df["should_keep"] = gold_df["human_label"].isin(keep_labels)

    # AI 判定
    gold_df["ai_verdict"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("verdict", "未处理")
    )
    gold_df["ai_confidence"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("confidence", "")
    )
    gold_df["ai_reason"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("reason", "")
    )
    gold_df["ai_hit_codes"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("hit_codes", [])
    )
    gold_df["ai_triggered_rules"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("triggered_rules", [])
    )
    gold_df["executable"] = gold_df["id"].apply(
        lambda x: result_map.get(x, {}).get("executable", False)
    )

    # 漏检：应保留 + AI判不相关
    should_keep = gold_df[gold_df["should_keep"]]
    missed = should_keep[should_keep["ai_verdict"] == "不相关"]
    missed_executable = should_keep[(should_keep["ai_verdict"] == "不相关") & should_keep["executable"]]

    miss_rate = len(missed) / len(should_keep) if len(should_keep) > 0 else 0
    miss_rate_exec = len(missed_executable) / len(should_keep) if len(should_keep) > 0 else 0

    # 剔除率
    ai_irrelevant = gold_df[gold_df["ai_verdict"] == "不相关"]
    elimination_rate = len(ai_irrelevant) / len(gold_df) if len(gold_df) > 0 else 0
    elimination_exec = len(ai_irrelevant[ai_irrelevant["executable"]]) / len(gold_df) if len(gold_df) > 0 else 0

    # 混淆矩阵
    confusion = gold_df.groupby(["human_label", "ai_verdict"]).size().reset_index(name="count")

    # 输出报告
    _write_eval_report(out_dir, miss_rate, miss_rate_exec, elimination_rate,
                       elimination_exec, confusion, len(gold_df), len(should_keep), len(missed))

    # 输出漏检件清单
    _write_missed_cases(out_dir, missed, result_map)


def _write_eval_report(out_dir: str, miss_rate: float, miss_rate_exec: float,
                       elimination_rate: float, elimination_exec: float,
                       confusion: pd.DataFrame, total: int,
                       should_keep_count: int, missed_count: int):
    path = Path(out_dir) / "eval_report.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# FTO 粗筛金标准评测报告\n\n")
        f.write(f"## 核心指标\n\n")
        f.write(f"| 指标 | 值 |\n|---|---|\n")
        f.write(f"| 金标准总数 | {total} |\n")
        f.write(f"| 应保留总数 | {should_keep_count} |\n")
        f.write(f"| 漏检数 | {missed_count} |\n")
        f.write(f"| **漏检率（全口径）** | **{miss_rate:.2%}** |\n")
        f.write(f"| **漏检率（可执行清单口径）** | **{miss_rate_exec:.2%}** |\n")
        f.write(f"| 剔除率（全口径） | {elimination_rate:.2%} |\n")
        f.write(f"| 剔除率（可执行清单口径） | {elimination_exec:.2%} |\n\n")
        f.write(f"## 混淆矩阵\n\n")
        f.write(confusion.to_markdown(index=False) + "\n\n")
        f.write(f"## 说明\n\n")
        f.write('- 漏检率 = 人类判"应保留"且 AI 判"不相关"的件数 / 人类判"应保留"总数\n')
        f.write("- 可执行清单口径 = 仅经执行门槛（confidence=high + 无标记）过滤后的漏检率\n")
        f.write("- 漏检件详见 missed_cases.csv\n")

    logger.info(f"评测报告已写入: {path}")


def _write_missed_cases(out_dir: str, missed: pd.DataFrame, result_map: dict):
    path = Path(out_dir) / "missed_cases.csv"
    fields = ["id", "human_label", "ai_verdict", "ai_reason", "ai_triggered_rules"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for _, row in missed.iterrows():
            writer.writerow({
                "id": row["id"],
                "human_label": row["human_label"],
                "ai_verdict": row["ai_verdict"],
                "ai_reason": row["ai_reason"],
                "ai_triggered_rules": ",".join(str(x) for x in row["ai_triggered_rules"]) if isinstance(row["ai_triggered_rules"], list) else str(row["ai_triggered_rules"]),
            })
    logger.info(f"漏检件清单已写入: {path} ({len(missed)} 件)")
