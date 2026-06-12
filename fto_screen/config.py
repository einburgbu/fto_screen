"""配置加载"""
import yaml
from pathlib import Path

# 项目根目录：fto_screen 包的上一级（包含 config.yaml / .env / models.yaml）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_config_path(config_path: str) -> Path:
    """解析配置文件路径，支持相对/绝对/缺省"""
    p = Path(config_path)
    if p.is_absolute() and p.exists():
        return p
    # 相对路径：先试 cwd，再试项目根目录
    if p.exists():
        return p.resolve()
    project_cfg = PROJECT_ROOT / config_path
    if project_cfg.exists():
        return project_cfg
    raise FileNotFoundError(
        f"配置文件不存在: {config_path}\n"
        f"已查找: {p.resolve()} 和 {project_cfg}"
    )


def load_config(config_path: str) -> dict:
    p = resolve_config_path(config_path)
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict):
    required_columns = ["id", "title", "abstract", "claims"]
    columns = cfg.get("columns", {})
    for col in required_columns:
        if col not in columns:
            raise ValueError(f"配置缺少必需列映射: columns.{col}")
