#!/bin/bash
# ============================================================
# 机器遗忘实验 — 一键运行脚本
# ============================================================
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "=============================================="
echo "  机器遗忘实验 (Machine Unlearning)"
echo "  模型: Qwen3-0.6B | 数据集: TOFU"
echo "  算法: GA + NPO"
echo "=============================================="

# 激活虚拟环境
if [ -f "unlearn_env/bin/activate" ]; then
    source unlearn_env/bin/activate
else
    echo "错误: 未找到虚拟环境, 请先运行 setup 步骤"
    exit 1
fi

# 解析参数
SKIP_FT=""
SKIP_UNLEARN=""
FT_STEPS=500
UNLEARN_STEPS=200
EVAL_SAMPLES=100
DOWNLOAD_ONLY=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-ft) SKIP_FT="--skip_ft"; shift ;;
        --skip-unlearn) SKIP_UNLEARN="--skip_unlearn"; shift ;;
        --ft-steps) FT_STEPS="$2"; shift 2 ;;
        --unlearn-steps) UNLEARN_STEPS="$2"; shift 2 ;;
        --eval-samples) EVAL_SAMPLES="$2"; shift 2 ;;
        --download-only) DOWNLOAD_ONLY="1"; shift ;;
        --quick)  # 快速测试模式
            FT_STEPS=100
            UNLEARN_STEPS=50
            EVAL_SAMPLES=20
            shift ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

# Step 0: 下载模型（如需要）
MODEL_DIR="$PROJECT_DIR/models/base_model"
if [ ! -f "$MODEL_DIR/config.json" ]; then
    echo ""
    echo "[0] 下载基础模型..."
    python3 src/download_model.py --source auto
    if [ "$DOWNLOAD_ONLY" = "1" ]; then
        echo "模型下载完成, 退出。"
        exit 0
    fi
fi

# Step 1: 微调 + 遗忘 + 评测
echo ""
echo "[1] 开始实验..."
echo "  微调步数: $FT_STEPS"
echo "  遗忘步数: $UNLEARN_STEPS"
echo "  评测样本: $EVAL_SAMPLES"
echo ""

python3 src/main.py \
    $SKIP_FT \
    $SKIP_UNLEARN \
    --ft_steps $FT_STEPS \
    --unlearn_steps $UNLEARN_STEPS \
    --eval_samples $EVAL_SAMPLES

echo ""
echo "=============================================="
echo "  实验完成! 结果保存在 results/ 目录"
echo "=============================================="
