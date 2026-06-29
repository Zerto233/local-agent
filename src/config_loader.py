import yaml
import os
from typing import Dict


def load_config(config_path: str = None) -> Dict:
    """加载配置文件，返回字典格式"""
    # 默认基于当前文件位置，找上级目录的 config.yaml
    if config_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, "..", "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 补全绝对路径
    project_root = config["global"]["project_root"]
    config["rag"]["doc_folder"] = os.path.abspath(os.path.join(project_root, config["rag"]["doc_folder"]))
    config["rag"]["kb_save_path"] = os.path.abspath(os.path.join(project_root, config["rag"]["kb_save_path"]))
    config["rag"]["kb_meta_path"] = os.path.abspath(os.path.join(project_root, config["rag"]["kb_meta_path"]))
    config["code_runner"]["work_dir"] = os.path.abspath(os.path.join(project_root, config["code_runner"]["work_dir"]))

    return config


# 全局配置实例（程序启动时加载）
CONFIG = load_config()