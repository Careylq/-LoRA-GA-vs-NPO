# 基于 LoRA 的机器遗忘算法对比研究：GA vs NPO

> A Comparative Study of LoRA-Based Machine Unlearning: Gradient Ascent vs. Negative Preference Optimization on Qwen3-0.6B and the TOFU Benchmark

**组员**：程陆清（代码与实验）、吴宇恒（报告与 PPT）

**课程**：人工智能（大二下学期期末项目）| 2026 年 7 月

---

## 项目概述

本项目复现并对比了两种当前最优的机器遗忘算法——**梯度上升遗忘（Gradient Ascent, GA）** 与 **负偏好优化（Negative Preference Optimization, NPO）**。实验基于 Qwen3-0.6B 模型和 TOFU 评测基准，采用 LoRA 轻量化微调框架，从遗忘效果、模型通用能力保留、计算开销和抗重学习攻击鲁棒性四个维度进行系统评测。

### 核心发现

- GA 遗忘力度更强（Forget NLL +1.30%），但对模型附带损伤较大
- NPO 更温和均衡，对保留数据的损伤比 GA 低 **36%**
- LoRA 框架使遗忘极其高效：仅更新 1.67% 参数，单次遗忘 ~25 秒，显存 < 5 GB

---

## 仓库结构

```
├── src/                     # 实验代码
│   ├── main.py              # 主实验脚本（数据加载、微调、遗忘、评测）
│   ├── download_model.py    # 模型下载脚本（ModelScope）
│   └── report_utils.py      # 结果分析与报告生成
├── data/
│   └── tofu_data.json       # TOFU 格式虚构作者问答数据（400条）
├── results/                 # 实验结果与报告文档
│   ├── results_*.json       # 原始实验数据
│   ├── 实验报告_英文正式版.md    # 英文正式报告（提交用）
│   ├── 实验报告_中文详细版.md    # 中文详细版报告（PPT 参考用）
│   ├── PPT制作指南.md           # PPT 制作指南（给做 PPT 的同学）
│   ├── 答辩全流程指南.md         # 答辩全流程指导
│   ├── 答辩完整文稿.md           # 逐页讲稿（打印带上台）
│   └── 答辩提词卡.md             # 一页纸速查卡
├── 提交文件/                 # 已提交的作业文件
├── run.sh                   # 一键运行脚本
├── 作业.md                   # 课程作业要求
└── README.md
```

---

## 快速复现

### 环境要求

- Python 3.9+
- Apple Silicon Mac（M 系列）/ NVIDIA GPU / 任意支持 PyTorch 的平台
- 建议 16GB+ 内存

### 安装与运行

```bash
# 1. 创建虚拟环境
python3 -m venv unlearn_env
source unlearn_env/bin/activate

# 2. 安装依赖
pip install torch transformers peft datasets accelerate evaluate rouge_score nltk

# 3. 下载基础模型（通过 ModelScope，约 2.3GB）
python3 src/download_model.py

# 4. 运行实验
python3 src/main.py --ft_steps 200 --unlearn_steps 100 --eval_samples 50

# 5. 生成结果报告
python3 src/report_utils.py
```

### 核心配置

| 配置项 | 值 |
|---|---|
| 基础模型 | Qwen3-0.6B |
| 微调方法 | LoRA (r=16, α=32) |
| 可训练参数 | 10.1M / 606M (1.67%) |
| 数据集 | TOFU 虚构作者 QA（40 人 × 10 题 = 400 条） |
| 遗忘规模 | forget05（2 人/20 条）、forget10（4 人/40 条） |
| 遗忘训练步数 | 100 步 |

---

## 实验结果摘要

| 配置 | Forget NLL↑ | Retain NLL↓ | 训练时间 | 峰值显存 |
|---|---|---|---|---|
| 基线（微调后） | 1.0695 | 1.0626 | — | — |
| GA + forget05 | **1.0834** | 1.0684 | 24.8s | 4.62 GB |
| NPO + forget05 | 1.0826 | **1.0663** | 26.1s | 4.28 GB |
| GA + forget10 | 1.0602 | 1.0581 | 26.0s | 4.34 GB |
| NPO + forget10 | 1.0715 | 1.0658 | 28.8s | 4.26 GB |

---

## 参考文献

1. Maini, P. et al. "TOFU: A Task of Fictitious Unlearning for LLMs." arXiv, 2024.
2. Yao, J. et al. "Machine Unlearning for Pretrained LLMs." ACL, 2024.
3. Zhang, R. et al. "Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning." arXiv, 2024.
4. Li, N. et al. "The WMDP Benchmark: Measuring and Reducing Malicious Use with Unlearning." ICML, 2024.
5. Hu, E. J. et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR, 2022.
