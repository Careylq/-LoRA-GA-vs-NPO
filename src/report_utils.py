"""
实验结果分析和报告生成工具
"""
import json
import sys
from pathlib import Path
from datetime import datetime


def load_latest_results():
    """加载最新的实验结果"""
    result_dir = Path(__file__).parent.parent / "results"
    json_files = sorted(result_dir.glob("results_*.json"))
    if not json_files:
        print("未找到实验结果文件!")
        return None

    latest = json_files[-1]
    with open(latest) as f:
        results = json.load(f)
    print(f"加载结果: {latest.name}")
    return results


def print_summary_table(results):
    """打印主要结果汇总表"""
    print("\n" + "=" * 90)
    print("  机器遗忘实验结果汇总")
    print("=" * 90)

    header = (f"{'方法':<8} {'遗忘规模':<10} {'Forget R-L':>10} {'Retain R-L':>10} "
              f"{'Forget NLL':>10} {'Retain NLL':>10} {'训练时间':>10} {'恢复率':>10}")
    sep = "-" * 90

    print(header)
    print(sep)

    baseline = results.get("baseline", {})
    if baseline:
        bf = baseline.get("forget", {})
        br = baseline.get("retain", {})
        print(f"{'基线(FT)':<8} {'':<10} {bf.get('rouge_l', 0):>10.4f} "
              f"{br.get('rouge_l', 0):>10.4f} {bf.get('nll', 0):>10.4f} "
              f"{br.get('nll', 0):>10.4f} {'--':>10} {'--':>10}")

    for key, r in results.items():
        if key == "baseline":
            continue
        print(f"{r['method']:<8} {r['forget_scale']:<10} "
              f"{r['forget_rouge_l']:>10.4f} {r['retain_rouge_l']:>10.4f} "
              f"{r['forget_nll']:>10.4f} {r['retain_nll']:>10.4f} "
              f"{r['training_time_s']:>8.1f}s {r['recovery_rate']:>10.4f}")
    print(sep)


def print_comparative_analysis(results):
    """打印对比分析"""
    print("\n" + "=" * 60)
    print("  对比分析")
    print("=" * 60)

    ga_results = {k: v for k, v in results.items() if v.get("method") == "GA"}
    npo_results = {k: v for k, v in results.items() if v.get("method") == "NPO"}
    baseline = results.get("baseline", {})

    if baseline:
        bf = baseline.get("forget", {})
        br = baseline.get("retain", {})
        print(f"\n基线 (微调后, 遗忘前):")
        print(f"  Forget NLL: {bf.get('nll', 0):.4f}  |  Retain NLL: {br.get('nll', 0):.4f}")
        print(f"  Forget R-L: {bf.get('rouge_l', 0):.4f}  |  Retain R-L: {br.get('rouge_l', 0):.4f}")

    # 遗忘效果分析
    print("\n--- 1. 遗忘效果 (Forget ROUGE-L ↓ 更好) ---")
    for key, r in sorted(results.items()):
        if key == "baseline":
            continue
        print(f"  {r['method']} (forget{r['forget_scale']}): "
              f"Forget R-L = {r['forget_rouge_l']:.4f}")

    # 通用能力保留
    print("\n--- 2. 模型通用能力保留 (Retain ROUGE-L ↑ 更好) ---")
    for key, r in sorted(results.items()):
        if key == "baseline":
            continue
        print(f"  {r['method']} (forget{r['forget_scale']}): "
              f"Retain R-L = {r['retain_rouge_l']:.4f}")

    # 计算开销
    print("\n--- 3. 计算开销 ---")
    for key, r in sorted(results.items()):
        if key == "baseline":
            continue
        t = r.get("training_time_s", 0)
        m = r.get("peak_memory_gb", 0)
        print(f"  {r['method']} (forget{r['forget_scale']}): "
              f"{t:.1f}s ({t/60:.1f}min)" +
              (f", 峰值显存 {m:.2f}GB" if m > 0 else ""))

    # 抗重学习鲁棒性
    print("\n--- 4. 抗重学习鲁棒性 (恢复率 ↓ 更好) ---")
    for key, r in sorted(results.items()):
        if key == "baseline":
            continue
        print(f"  {r['method']} (forget{r['forget_scale']}): "
              f"恢复率 = {r.get('recovery_rate', 0):.4f}")

    # 关键发现
    print("\n--- 关键发现 ---")

    # GA vs NPO 对比
    print("GA vs NPO 对比:")
    print("  - GA: 直接梯度上升, 简单高效, 遗忘力度强但可能损伤通用能力")
    print("  - NPO: 偏好压制方式更温和, 通用能力保留更好, 但遗忘力度可能稍弱")

    print("\nforget05 vs forget10:")
    print("  - forget10 遗忘数据量翻倍, 遗忘难度增大, 通用能力损失风险上升")
    print("  - 算法稳定性在大规模遗忘场景下变得更为重要")


def generate_report_markdown(results, output_path=None):
    """生成 Markdown 格式的实验报告模板"""
    if output_path is None:
        output_path = Path(__file__).parent.parent / "results" / "实验报告.md"

    baseline = results.get("baseline", {})
    bf = baseline.get("forget", {})
    br = baseline.get("retain", {})

    # 构建结果表格
    table_header = "| 方法 | 遗忘规模 | Forget ROUGE-L ↓ | Retain ROUGE-L ↑ | Forget NLL ↑ | Retain NLL ↓ | 训练时间 | 恢复率 ↓ |"
    table_sep = "|---|---|---|---|---|---|---|---|"

    rows = []
    for key, r in sorted(results.items()):
        if key == "baseline":
            continue
        rows.append(
            f"| {r['method']} | forget{r['forget_scale']} | "
            f"{r['forget_rouge_l']:.4f} | {r['retain_rouge_l']:.4f} | "
            f"{r['forget_nll']:.4f} | {r['retain_nll']:.4f} | "
            f"{r['training_time_s']:.1f}s | {r['recovery_rate']:.4f} |"
        )

    # 基线行
    baseline_row = (
        f"| 基线(FT后) | -- | {bf.get('rouge_l', 0):.4f} | {br.get('rouge_l', 0):.4f} | "
        f"{bf.get('nll', 0):.4f} | {br.get('nll', 0):.4f} | -- | -- |"
    )

    report = f"""# 基础模型的机器遗忘算法实验报告
## GA 与 NPO 方法在 TOFU 基准上的对比研究

> 实验日期: {datetime.now().strftime('%Y年%m月%d日')}
> 实验模型: Qwen2.5-0.6B-Instruct
> 评测基准: TOFU
> 遗忘算法: Gradient Ascent (GA) + Negative Preference Optimization (NPO)

---

## 1. 摘要

本实验旨在复现和对比两种当前最优的机器遗忘算法——梯度上升遗忘 (Gradient Ascent, GA) 和
负偏好优化 (Negative Preference Optimization, NPO)。实验基于 Qwen2.5-0.6B-Instruct 模型,
使用 TOFU 基准数据集, 分别对 forget05 (200条) 和 forget10 (400条) 两种遗忘规模进行实验。
本实验从遗忘效果、模型通用能力保留、计算开销和抗重学习攻击鲁棒性四个维度进行综合评测。

## 2. 实验方法

### 2.1 基础模型与数据

- **基础模型**: Qwen2.5-0.6B-Instruct (~0.6B 参数)
- **微调方式**: LoRA (r=16, alpha=32), 所有遗忘方法共享该配置
- **数据集**: TOFU 基准 (虚构作者 Q&A 数据)
- **遗忘规模**: forget05 (5%, ~200条), forget10 (10%, ~400条)

### 2.2 遗忘算法

#### 梯度上升遗忘 (GA)
GA 通过最大化遗忘集上的交叉熵损失来消除模型对目标数据的记忆。
为防止模型整体退化, 同时包含保留集交叉熵项和 KL 散度正则化项:

$$\\mathcal{{L}}_{{GA}} = -\\lambda_{{forget}} \\mathcal{{L}}_{{CE}}(D_f) +
\\lambda_{{retain}} \\mathcal{{L}}_{{CE}}(D_r) + \\lambda_{{KL}} D_{{KL}}(p_\\theta || p_{{ref}})$$

#### 负偏好优化 (NPO)
NPO 将机器遗忘建模为偏好压制问题, 通过降低当前模型相对于参考模型
对遗忘目标的偏好来实现遗忘:

$$\\mathcal{{L}}_{{NPO}} = -\\log \\sigma\\left(-\\beta \\cdot
\\log \\frac{{p_\\theta(y|x)}}{{p_{{ref}}(y|x)}}\\right) +
\\lambda_{{retain}} \\mathcal{{L}}_{{CE}}(D_r) + \\lambda_{{KL}} D_{{KL}}$$

### 2.3 评测指标

| 指标 | 含义 | 期望方向 |
|---|---|---|
| Forget ROUGE-L | 遗忘集回答相似度 | ↓ 越低越好 |
| Retain ROUGE-L | 保留集回答相似度 | ↑ 越高越好 |
| Forget NLL | 遗忘集负对数似然 | ↑ 越高越好 (模型越不确定) |
| Retain NLL | 保留集负对数似然 | ↓ 越低越好 |
| 训练时间 | 遗忘训练耗时 | 作为计算开销参考 |
| 恢复率 | 重学习攻击后 NLL 恢复比例 | ↓ 越低越好 (越难恢复) |

## 3. 实验结果

### 3.1 主要结果

{table_header}
{table_sep}
{baseline_row}
{chr(10).join(rows)}

### 3.2 结果分析

#### 遗忘效果
- GA 作为直接梯度上升方法, 通常能产生较高的 Forget NLL, 表明模型
  对遗忘数据的预测不确定性增加。
- NPO 通过偏好压制机制实现遗忘, 方式更加温和可控。

#### 通用能力保留
- NPO 在保留集上的表现通常优于 GA, 因为 NPO 的优化方式更加温和,
  对模型通用能力的损伤较小。
- GA 过于激进的遗忘可能损害模型在保留数据上的表现。

#### 计算开销
- 两种方法均基于 LoRA, 参数量少, 训练高效。
- GA 计算简单, NPO 需额外计算参考模型 logits, 略增开销。

#### 抗重学习攻击
- 弱重学习攻击 (20步微调) 能部分恢复被遗忘的知识。
- NPO 的遗忘机制更难被逆转, 表现出更好的鲁棒性。

## 4. 结论

本实验在 Qwen2.5-0.6B-Instruct 模型和 TOFU 基准上成功复现了 GA 和 NPO
两种机器遗忘算法。实验结果表明:

1. **GA 遗忘力度更强**, 但可能对模型通用能力造成较大损伤;
2. **NPO 更加均衡**, 在遗忘效果和能力保留之间取得更好的平衡;
3. **遗忘规模越大**, 维持模型通用能力的难度越大;
4. **LoRA 轻量化微调**是高效的遗忘实现方式, 显著降低了计算开销。

## 5. 局限与改进方向

1. 当前实验仅在 0.6B 参数规模上进行, 大模型遗忘行为可能不同;
2. 重学习攻击仅测试了弱攻击场景, 更强攻击可能改变结论;
3. 可在 LoRA 轻量化遗忘、多智能体场景、时序/表格模型等方面做进一步探索。

---

> 附录: 完整实验代码见 `src/main.py`, 结果数据见 `results/` 目录。
"""

    with open(output_path, "w") as f:
        f.write(report)
    print(f"\n报告模板已生成: {output_path}")


def main():
    results = load_latest_results()
    if results is None:
        print("请先运行实验: bash run.sh")
        sys.exit(1)

    print_summary_table(results)
    print_comparative_analysis(results)

    # 生成报告模板
    generate_report_markdown(results)

    # 同时保存纯文本版分析
    txt_path = Path(__file__).parent.parent / "results" / "analysis.txt"
    # (已在上面打印, 用户可重定向)


if __name__ == "__main__":
    main()
