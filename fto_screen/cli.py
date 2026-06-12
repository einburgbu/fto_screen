"""FTO 专利粗筛 CLI"""
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Windows 终端 UTF-8 兼容
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import typer
from fto_screen.config import PROJECT_ROOT
from dotenv import dotenv_values

# 加载项目根目录 .env，覆盖 shell 环境变量
_dotenv_path = PROJECT_ROOT / ".env"
_dotenv_vals = dotenv_values(_dotenv_path)
for _k, _v in _dotenv_vals.items():
    if _v is not None:
        import os
        os.environ[_k] = _v

from fto_screen.config import load_config
from fto_screen.loader import (
    load_data, dedup_by_family, filter_invalid_legal_status, compute_input_hash,
)
from fto_screen.claims_parser import parse_claims
from fto_screen.prompt_builder import (
    load_guide, build_system_prompt, build_single_user_prompt, build_batch_user_prompt,
)
from fto_screen.llm_client import call_with_retry, compute_batch_size, configure_rate_limiter, get_model_info, load_models
from fto_screen.validator import parse_response, validate_result
from fto_screen.writer import (
    load_checkpoint, append_result, write_results_csv,
    write_search_formula, write_stats,
)
from fto_screen.eval import load_gold, run_eval

logger = logging.getLogger("fto_screen")

app = typer.Typer(
    name="fto",
    help="FTO 专利粗筛 LLM 批量预分类工具",
    no_args_is_help=True,
)


def setup_logging(out_dir: str):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(out_dir) / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


@app.command()
def run(
    input: str = typer.Option(..., "--input", "-i", help="专利数据文件或目录"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="配置文件路径"),
    guide: str = typer.Option("", "--guide", "-g", help="标引指南文件路径"),
    out: str = typer.Option("output", "--out", "-o", help="输出目录"),
    limit: int = typer.Option(0, "--limit", "-n", help="仅处理前 N 件，0=全部"),
):
    """执行批量分类"""
    cfg = load_config(config)
    setup_logging(out)
    start_time = time.time()

    data = load_data(input, cfg)
    total_input = len(data)

    data, family_map = dedup_by_family(data, cfg)
    data, invalid_df = filter_invalid_legal_status(data, cfg)
    invalid_count = len(invalid_df)

    guide_path = guide or cfg.get("guide", "")
    guide_text, guide_hash = load_guide(guide_path)

    done_ids = load_checkpoint(out)
    existing_records = _load_existing_records(out, done_ids)

    patents_to_process = []
    for _, row in data.iterrows():
        pid = str(row.get("id", "")).strip()
        if pid not in done_ids:
            patents_to_process.append(row)

    logger.info(f"待处理: {len(patents_to_process)} 件 (已跳过 {len(done_ids)} 件)")

    if limit > 0:
        patents_to_process = patents_to_process[:limit]
        logger.info(f"--limit {limit}，实际处理: {len(patents_to_process)} 件")

    if not patents_to_process:
        logger.info("无新件需要处理")
        return

    # 自动计算 batch_size
    batch_size = compute_batch_size(cfg)
    llm_cfg = cfg.get("llm", {})
    model_name = llm_cfg.get("model", "")
    model_info = get_model_info(model_name)
    max_workers = cfg.get("concurrency", {}).get("max_workers", 5)
    system_prompt = build_system_prompt(guide_text, batch_size=batch_size)

    # 初始化速率限制器
    configure_rate_limiter(cfg)
    rpm = cfg.get("concurrency", {}).get("rpm", 0)

    logger.info(
        f"模型: {model_name} | 上下文: {model_info.get('context_window', '?')} tokens | "
        f"批量: {batch_size} 件/批 | 并发: {max_workers} 线程 | 速率: {rpm or '不限'} RPM"
    )

    # Phase 1: 预处理
    prepared = _prepare_patents(patents_to_process, cfg)

    # Phase 2: 分批打包
    batches = _build_batches(prepared, batch_size, cfg)

    logger.info(f"批量模式: {len(prepared)} 件 / {batch_size} 件每批 = {len(batches)} 批")

    # Phase 3: 并发调用
    all_records = _execute_batches(batches, system_prompt, cfg, out, guide_hash, max_workers)

    # 失效跳过件
    for _, row in invalid_df.iterrows():
        all_records.append(_make_invalid_record(row, guide_hash))

    elapsed = time.time() - start_time
    all_records = existing_records + all_records

    write_results_csv(out, all_records)
    write_search_formula(out, all_records, family_map, cfg)
    write_stats(out, all_records, invalid_count, total_input, elapsed)


@app.command()
def eval(
    gold: str = typer.Option(..., "--gold", "-g", help="金标准文件路径"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="配置文件路径"),
    out: str = typer.Option("output", "--out", "-o", help="输出目录"),
):
    """金标准评测"""
    cfg = load_config(config)
    setup_logging(out)

    jsonl_path = Path(out) / "results.jsonl"
    if not jsonl_path.exists():
        logger.error("未找到 results.jsonl，请先运行 fto run")
        raise typer.Exit(1)

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    gold_df = load_gold(gold)
    run_eval(records, gold_df, cfg, out)


@app.command()
def dry_run(
    input: str = typer.Option(..., "--input", "-i", help="专利数据文件或目录"),
    config: str = typer.Option("config.yaml", "--config", "-c", help="配置文件路径"),
    guide: str = typer.Option("", "--guide", "-g", help="标引指南文件路径"),
    out: str = typer.Option("output", "--out", "-o", help="输出目录"),
    n: int = typer.Option(3, "-n", help="打印前 N 件"),
):
    """打印 prompt 不调 API，供人工检查"""
    cfg = load_config(config)
    setup_logging(out)

    data = load_data(input, cfg)
    data, _ = dedup_by_family(data, cfg)
    data, _ = filter_invalid_legal_status(data, cfg)

    batch_size = compute_batch_size(cfg)
    guide_path = guide or cfg.get("guide", "")
    guide_text, guide_hash = load_guide(guide_path)
    system_prompt = build_system_prompt(guide_text, batch_size=min(n, batch_size))

    model_name = cfg.get("llm", {}).get("model", "")
    model_info = get_model_info(model_name)
    auto_batch = compute_batch_size(cfg)
    print(f"模型: {model_name} | 上下文: {model_info.get('context_window', '?')} tokens | 自动 batch_size: {auto_batch}")

    for i, (_, row) in enumerate(data.iterrows()):
        if i >= n:
            break
        pid = str(row.get("id", ""))
        claims_result = parse_claims(str(row.get("claims", "")), cfg)
        section, truncated = build_single_user_prompt(row.to_dict(), claims_result, cfg)
        print(f"\n{'='*60}")
        print(f"专利 {pid}")
        print(f"{'='*60}")
        print(f"--- System Prompt (前500字) ---")
        print(system_prompt[:500] + "...")
        print(f"\n--- User Prompt (单件片段) ---")
        print(section)
        print(f"\n截断: {truncated}, parse_flag: {claims_result['parse_flag']}")


@app.command()
def models(
    config: str = typer.Option("config.yaml", "--config", "-c", help="配置文件路径"),
):
    """查看可用模型及当前配置"""
    models_data = load_models()
    cfg = load_config(config)
    current_model = cfg.get("llm", {}).get("model", "")
    current_provider = cfg.get("llm", {}).get("provider", "anthropic")
    auto_batch = compute_batch_size(cfg)

    print(f"当前配置: provider={current_provider}, model={current_model}, auto_batch_size={auto_batch}")
    print(f"\n可用模型 (models.yaml):")
    print(f"{'模型名':<35} {'上下文':>10} {'输入价格':>10} {'输出价格':>10}")
    print("-" * 70)
    for name, info in models_data.items():
        ctx = info.get("context_window", "?")
        pricing = info.get("pricing", [0, 0])
        marker = " ← 当前" if name == current_model else ""
        print(f"{name:<35} {ctx:>10,} {pricing[0]:>9.2f} {pricing[1]:>9.2f}{marker}")


# ======== 内部辅助函数 ========

def _load_existing_records(out_dir: str, done_ids: set) -> list:
    records = []
    jsonl_path = Path(out_dir) / "results.jsonl"
    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if rec.get("id", "") in done_ids:
                        records.append(rec)
    return records


def _prepare_patents(patents_to_process, cfg) -> list:
    prepared = []
    for idx, row in enumerate(patents_to_process):
        pid = str(row.get("id", "")).strip()
        app_no = str(row.get("application_no", "")).strip()
        title = str(row.get("title", "")).strip()
        family_id = str(row.get("family_id", "")).strip() if "family_id" in row.index else ""
        claims_text = str(row.get("claims", ""))
        claims_result = parse_claims(claims_text, cfg)

        prepared.append({
            "idx": idx, "row": row, "pid": pid, "app_no": app_no,
            "title": title, "family_id": family_id, "claims_result": claims_result,
        })
    return prepared


def _build_batches(prepared: list, batch_size: int, cfg: dict) -> list:
    batches = []
    for i in range(0, len(prepared), batch_size):
        batch_preps = prepared[i:i + batch_size]
        patents_in_batch = [p["row"].to_dict() for p in batch_preps]
        claims_in_batch = [p["claims_result"] for p in batch_preps]
        user_prompt, truncated_flags = build_batch_user_prompt(patents_in_batch, claims_in_batch, cfg)
        batches.append({
            "preps": batch_preps,
            "user_prompt": user_prompt,
            "truncated_flags": truncated_flags,
        })
    return batches


def _execute_batches(batches, system_prompt, cfg, out_dir, guide_hash, max_workers) -> list:
    all_records = []
    done_count = 0

    def _process_batch(batch_idx, batch):
        nonlocal done_count
        try:
            llm_result = call_with_retry(system_prompt, batch["user_prompt"], cfg)
            return batch_idx, {
                "raw": llm_result["raw_response"], "model": llm_result["model"],
                "usage": llm_result["usage"], "error": None,
                "truncated_flags": batch["truncated_flags"],
            }
        except Exception as e:
            return batch_idx, {
                "raw": "", "model": "", "usage": {}, "error": str(e),
                "truncated_flags": batch["truncated_flags"],
            }

    batch_results = [None] * len(batches)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_batch, i, b): i for i, b in enumerate(batches)}
        for future in as_completed(futures):
            batch_idx, result = future.result()
            batch_results[batch_idx] = result
            done_count += 1
            if done_count % max(1, max_workers) == 0 or done_count == len(batches):
                logger.info(f"批处理进度: {done_count}/{len(batches)} 批")

    # 解析
    for batch_idx, batch in enumerate(batches):
        preps = batch["preps"]
        br = batch_results[batch_idx]
        truncated_flags = br["truncated_flags"]

        if br["error"] is not None:
            for j, prep in enumerate(preps):
                record = _make_record(prep, guide_hash, verdict="调用失败", reason=br["error"],
                                      truncated=truncated_flags[j] if j < len(truncated_flags) else False)
                append_result(out_dir, record)
                all_records.append(record)
            continue

        raw, model, usage = br["raw"], br["model"], br["usage"]
        parsed = parse_response(raw, cfg)
        records = _parse_batch_result(parsed, preps, truncated_flags, guide_hash, model, usage, raw, batch_idx, cfg)
        for record in records:
            append_result(out_dir, record)
            all_records.append(record)

    return all_records


def _parse_batch_result(parsed, preps, truncated_flags, guide_hash, model, usage, raw, batch_idx, cfg=None) -> list:
    records = []

    if parsed.get("batch") and parsed.get("items"):
        items = parsed["items"]
        if len(items) != len(preps):
            logger.warning(f"批次 {batch_idx}: 模型返回 {len(items)} 件，预期 {len(preps)} 件")

        for j, prep in enumerate(preps):
            truncated = truncated_flags[j] if j < len(truncated_flags) else False
            claims_result = prep["claims_result"]

            if j < len(items):
                item = items[j]
                if item.get("id") and item["id"] != prep["pid"]:
                    logger.warning(f"批次 {batch_idx} 件 {j}: id 不匹配")

                flags = {"parse_flag": claims_result["parse_flag"], "truncated": truncated,
                         "parse_error": item.get("parse_error")}
                validation = validate_result(item, flags, cfg=cfg or {})

                record = _make_record(prep, guide_hash,
                    verdict=validation["verdict"], confidence=item["confidence"],
                    reason=item["reason"], hit_codes=item["hit_codes"],
                    triggered_rules=item["triggered_rules"],
                    parse_flag=claims_result["parse_flag"], truncated=truncated,
                    model=model, usage=usage, executable=validation["executable"],
                    validation_flags=validation["validation_flags"],
                    raw_response=raw if len(preps) == 1 else json.dumps(item, ensure_ascii=False))
            else:
                record = _make_record(prep, guide_hash, verdict="解析失败",
                    reason="模型未返回该件结果", truncated=truncated, model=model, usage=usage)
            records.append(record)
    else:
        if len(preps) == 1:
            prep = preps[0]
            truncated = truncated_flags[0] if truncated_flags else False
            claims_result = prep["claims_result"]
            flags = {"parse_flag": claims_result["parse_flag"], "truncated": truncated,
                     "parse_error": parsed.get("parse_error")}
            validation = validate_result(parsed, flags, cfg=load_config("config.yaml"))

            record = _make_record(prep, guide_hash,
                verdict=validation["verdict"], confidence=parsed["confidence"],
                reason=parsed["reason"], hit_codes=parsed["hit_codes"],
                triggered_rules=parsed["triggered_rules"],
                parse_flag=claims_result["parse_flag"], truncated=truncated,
                model=model, usage=usage, executable=validation["executable"],
                validation_flags=validation["validation_flags"], raw_response=raw)
            records.append(record)
        else:
            logger.warning(f"批次 {batch_idx}: 预期数组但模型返回单件，{len(preps)} 件标记解析失败")
            for j, prep in enumerate(preps):
                truncated = truncated_flags[j] if j < len(truncated_flags) else False
                record = _make_record(prep, guide_hash, verdict="解析失败",
                    reason="模型返回格式不符（预期数组）", truncated=truncated, model=model, usage=usage)
                records.append(record)

    return records


def _make_record(prep: dict, guide_hash: str, **overrides) -> dict:
    record = {
        "id": prep["pid"], "application_no": prep["app_no"], "title": prep["title"],
        "family_id": prep["family_id"], "verdict": "", "confidence": "", "reason": "",
        "hit_codes": [], "triggered_rules": [],
        "parse_flag": prep["claims_result"]["parse_flag"],
        "truncated": False, "guide_hash": guide_hash, "model": "",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "input_hash": compute_input_hash(prep["row"]),
        "executable": False, "usage": {}, "validation_flags": [],
    }
    record.update(overrides)
    return record


def _make_invalid_record(row, guide_hash: str) -> dict:
    return {
        "id": str(row.get("id", "")).strip(),
        "application_no": str(row.get("application_no", "")).strip(),
        "title": str(row.get("title", "")).strip(),
        "family_id": str(row.get("family_id", "")).strip() if "family_id" in row.index else "",
        "verdict": "失效跳过", "confidence": "", "reason": "法律状态失效",
        "hit_codes": [], "triggered_rules": [], "parse_flag": None, "truncated": False,
        "guide_hash": guide_hash, "model": "", "timestamp": "", "executable": False,
        "usage": {}, "validation_flags": [],
    }


if __name__ == "__main__":
    app()
