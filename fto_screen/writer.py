"""结果输出与断点续跑"""
import csv
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def load_checkpoint(out_dir: str) -> set[str]:
    """读取已有 results.jsonl 中的成功 id 集合"""
    path = Path(out_dir) / "results.jsonl"
    if not path.exists():
        return set()
    done_ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rid = rec.get("id", "")
                verdict = rec.get("verdict", "")
                # 调用失败/解析失败的件默认重跑
                if verdict not in ("调用失败", "解析失败"):
                    done_ids.add(rid)
            except json.JSONDecodeError:
                continue
    if done_ids:
        logger.info(f"断点续跑：已有 {len(done_ids)} 件完成，将跳过")
    return done_ids


def append_result(out_dir: str, record: dict):
    """追加写入单条结果到 results.jsonl"""
    path = Path(out_dir) / "results.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_results_csv(out_dir: str, records: list[dict]):
    """输出 results.csv"""
    if not records:
        return
    path = Path(out_dir) / "results.csv"
    fields = [
        "id", "title", "application_no", "verdict", "confidence", "reason",
        "hit_codes", "triggered_rules", "parse_flag", "truncated",
        "guide_hash", "model", "timestamp",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = {}
            for k in fields:
                v = rec.get(k, "")
                if isinstance(v, list):
                    v = ",".join(str(x) for x in v)
                row[k] = v
            writer.writerow(row)
    logger.info(f"结果表已写入: {path} ({len(records)} 件)")


def write_search_formula(out_dir: str, records: list[dict], family_map: dict,
                         cfg: dict):
    """输出智慧芽检索式清单"""
    search_cfg = cfg.get("search_formula", {})
    field_name = search_cfg.get("field_name", "AN")
    batch_size = search_cfg.get("batch_size", 200)
    quote = search_cfg.get("quote_values", True)

    # 收集可执行不相关的专利号（优先申请号，缺省用公开号）
    pns = []
    for rec in records:
        if rec.get("executable"):
            app_no = str(rec.get("application_no", "")).strip()
            pub_no = str(rec.get("id", "")).strip()
            pns.append(app_no if app_no else pub_no)
            # 族展开
            family_id = str(rec.get("family_id", "")).strip()
            if family_id and family_id in family_map:
                for member in family_map[family_id]:
                    if member != (app_no or pub_no) and member not in pns:
                        pns.append(member)

    if not pns:
        logger.info("无可执行不相关件，不生成检索式清单")
        return

    path = Path(out_dir) / "irrelevant_for_patsnap.txt"
    with open(path, "w", encoding="utf-8") as f:
        for i in range(0, len(pns), batch_size):
            batch = pns[i:i + batch_size]
            if quote:
                values = " OR ".join(f'"{n}"' for n in batch)
            else:
                values = " OR ".join(batch)
            f.write(f'{field_name}=({values})\n\n')

    logger.info(f"检索式清单已写入: {path} ({len(pns)} 个号，{len(pns)//batch_size + 1} 批)")


def write_stats(out_dir: str, records: list[dict], invalid_count: int,
                total_input: int, elapsed: float):
    """终端打印运行统计"""
    verdicts = {}
    for rec in records:
        v = rec.get("verdict", "未知")
        verdicts[v] = verdicts.get(v, 0) + 1

    failed = sum(1 for r in records if r.get("verdict") in ("调用失败", "解析失败"))
    truncated = sum(1 for r in records if r.get("truncated"))
    executable = sum(1 for r in records if r.get("executable"))

    total_tokens_in = sum(r.get("usage", {}).get("input_tokens", 0) for r in records if isinstance(r.get("usage"), dict))
    total_tokens_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in records if isinstance(r.get("usage"), dict))

    print("\n" + "=" * 50)
    print("运行统计")
    print("=" * 50)
    print(f"输入总数:     {total_input}")
    print(f"失效跳过:     {invalid_count}")
    print(f"实际处理:     {len(records)}")
    print(f"判定分布:")
    for v, c in sorted(verdicts.items()):
        print(f"  {v}: {c}")
    print(f"可执行不相关: {executable}")
    print(f"失败件:       {failed}")
    print(f"截断件:       {truncated}")
    print(f"Token 用量:   输入 {total_tokens_in:,} / 输出 {total_tokens_out:,}")
    print(f"运行时长:     {elapsed:.1f}s")
    print("=" * 50)
