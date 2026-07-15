"""
模型下载工具 — 通过 ModelScope 下载 Qwen3-0.6B
"""
import os
import sys
from pathlib import Path

# 作业推荐模型: Qwen3-0.6B (通义千问3-0.6B), 约1.2GB
MODELSCOPE_MODEL = "qwen/Qwen3-0.6B"
LOCAL_DIR = Path(__file__).parent.parent / "models" / "base_model"


def download_from_modelscope():
    """从 ModelScope 下载 (国内可用, 速度快)"""
    try:
        from modelscope import snapshot_download, AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("正在安装 modelscope...")
        os.system(f"{sys.executable} -m pip install modelscope -q")
        from modelscope import snapshot_download, AutoModelForCausalLM, AutoTokenizer

    print(f"从 ModelScope 下载 {MODELSCOPE_MODEL}...")
    print("  文件约 1.2GB, 请耐心等待...")

    # 下载模型文件
    model_dir = snapshot_download(
        MODELSCOPE_MODEL,
        cache_dir=str(LOCAL_DIR.parent / "modelscope_cache"),
    )
    print(f"  下载完成, 路径: {model_dir}")

    print("  加载模型和分词器...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    return model, tokenizer


def save_locally(model, tokenizer):
    """保存模型到本地目录, 方便后续加载"""
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"保存模型到 {LOCAL_DIR}...")
    model.save_pretrained(str(LOCAL_DIR))
    tokenizer.save_pretrained(str(LOCAL_DIR))
    print("保存完成!")


def main():
    if LOCAL_DIR.exists() and list(LOCAL_DIR.glob("*.safetensors")):
        print(f"模型已存在: {LOCAL_DIR}")
        print("如需重新下载, 请删除该目录后重试")
        return

    print("=" * 50)
    print(f"  下载模型: {MODELSCOPE_MODEL}")
    print("=" * 50)

    model, tokenizer = download_from_modelscope()
    save_locally(model, tokenizer)

    print("\n模型下载完成! 可以运行 bash run.sh 开始实验")


if __name__ == "__main__":
    main()
