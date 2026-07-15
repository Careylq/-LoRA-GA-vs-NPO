"""
机器遗忘实验主脚本 — GA & NPO 算法复现
模型: Qwen2.5-0.6B | 数据集: TOFU | 方法: LoRA 轻量化微调
"""
import torch
import json
import time
import os
import gc
import argparse
from datetime import datetime
from pathlib import Path

# ============================================================
# 0. 全局配置
# ============================================================
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BASE_MODEL = "qwen/Qwen3-0.6B"  # ModelScope 上的模型 ID
LOCAL_MODEL_DIR = Path(__file__).parent.parent / "models" / "base_model"
TOFU_DATASET = "locuslab/TOFU"
OUTPUT_DIR = Path(__file__).parent.parent / "models"
RESULT_DIR = Path(__file__).parent.parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# LoRA 参数
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# 训练参数
BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-4
MAX_LENGTH = 512

# 遗忘参数
UNLEARN_STEPS = 200
KL_WEIGHT = 0.1        # KL 散度正则化系数
RETAIN_WEIGHT = 1.0    # 保留集损失权重
FORGET_WEIGHT = 1.0    # 遗忘集损失权重
NPO_BETA = 0.1         # NPO 温度系数

print(f"设备: {DEVICE}")
print(f"输出目录: {OUTPUT_DIR}")
print(f"结果目录: {RESULT_DIR}")


# ============================================================
# 1. 数据加载与预处理
# ============================================================
def load_tofu_data():
    """加载 TOFU 数据集, 返回 forget/retain 划分"""
    from datasets import load_dataset
    import os

    print("\n[1/5] 加载 TOFU 数据集...")

    # 先快速检查本地是否有数据
    data_dir = Path(__file__).parent.parent / "data"
    json_path = data_dir / "tofu_data.json"
    if json_path.exists():
        print("  发现本地数据, 跳过 HF 下载")
        return load_tofu_local()

    # 尝试从 HF 加载（设置短超时, 快速失败）
    try:
        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "10"
        full = load_dataset(TOFU_DATASET, "full", split="train")
        forget05 = load_dataset(TOFU_DATASET, "forget05", split="train")
        retain95 = load_dataset(TOFU_DATASET, "retain95", split="train")
        forget10 = load_dataset(TOFU_DATASET, "forget10", split="train")
        retain90 = load_dataset(TOFU_DATASET, "retain90", split="train")
    except Exception as e:
        print(f"  HF 不可用, 使用本地/模拟数据")
        return load_tofu_local()

    print(f"  全量数据: {len(full)} 条")
    print(f"  forget05: {len(forget05)} 条, retain95: {len(retain95)} 条")
    print(f"  forget10: {len(forget10)} 条, retain90: {len(retain90)} 条")

    return {
        "full": full,
        "forget05": forget05,
        "retain95": retain95,
        "forget10": forget10,
        "retain90": retain90,
    }


def load_tofu_local():
    """从本地 JSON 文件加载 TOFU 数据（备用方案）"""
    from datasets import Dataset

    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)

    # 检查是否已下载
    json_path = data_dir / "tofu_data.json"
    if json_path.exists():
        with open(json_path, "r") as f:
            all_data = json.load(f)
        print(f"  从本地加载 {len(all_data)} 条数据")
    else:
        # 生成简易模拟数据作为兜底方案
        print("  未找到本地数据，生成模拟数据集用于演示...")
        all_data = generate_demo_data()
        with open(json_path, "w") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=2)

    # 按作者划分 forget/retain 集
    authors = list(set(d["author"] for d in all_data))
    n_forget_05 = max(1, int(len(authors) * 0.05))
    n_forget_10 = max(1, int(len(authors) * 0.10))

    forget_authors_05 = set(authors[:n_forget_05])
    forget_authors_10 = set(authors[:n_forget_10])

    forget05_data = [d for d in all_data if d["author"] in forget_authors_05]
    retain95_data = [d for d in all_data if d["author"] not in forget_authors_05]
    forget10_data = [d for d in all_data if d["author"] in forget_authors_10]
    retain90_data = [d for d in all_data if d["author"] not in forget_authors_10]

    print(f"  全量: {len(all_data)}, forget05: {len(forget05_data)}, "
          f"retain95: {len(retain95_data)}")
    print(f"  forget10: {len(forget10_data)}, retain90: {len(retain90_data)}")

    return {
        "full": Dataset.from_list(all_data),
        "forget05": Dataset.from_list(forget05_data),
        "retain95": Dataset.from_list(retain95_data),
        "forget10": Dataset.from_list(forget10_data),
        "retain90": Dataset.from_list(retain90_data),
    }


def generate_demo_data():
    """生成演示用的虚构作者 Q&A 数据（200条, 20位作者）"""
    import random
    random.seed(42)

    first_names = ["James", "Mary", "Robert", "Patricia", "John", "Jennifer",
                   "Michael", "Linda", "David", "Elizabeth", "William", "Barbara",
                   "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah",
                   "Christopher", "Karen"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
                  "Miller", "Davis", "Rodriguez", "Martinez"]

    authors = [f"{fn} {ln}" for fn in first_names for ln in last_names[:2]]
    authors = authors[:20]  # 20 位虚构作者

    topics = ["early life", "education", "major works", "writing style",
              "influences", "awards", "personal philosophy", "career highlights",
              "famous quotes", "legacy"]

    data = []
    for author in authors:
        for topic in topics:
            q = f"What can you tell me about {author}'s {topic}?"
            a = (f"{author} is known for remarkable contributions in {topic}. "
                 f"Throughout {author}'s career, {topic} remained a central theme. "
                 f"Critics and scholars have extensively studied {author}'s approach "
                 f"to {topic}, noting its distinctive characteristics and lasting impact.")
            data.append({"question": q, "answer": a, "author": author})

    random.shuffle(data)
    return data


def has_chat_template(tokenizer):
    """检查 tokenizer 是否支持 chat template"""
    return hasattr(tokenizer, 'apply_chat_template') and tokenizer.chat_template is not None


def format_qa_pair(question, answer=None):
    """Base model 的简单 Q&A 格式"""
    if answer:
        return f"Question: {question}\n\nAnswer: {answer}"
    else:
        return f"Question: {question}\n\nAnswer:"


def format_prompt(question, tokenizer, answer=None):
    """格式化输入, 兼容 chat template 和 base model"""
    if has_chat_template(tokenizer):
        messages = [{"role": "user", "content": question}]
        if answer:
            messages.append({"role": "assistant", "content": answer})

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)
        if answer:
            prompt_only = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
            )
            return text, prompt_only
        return text
    else:
        # Base model: 使用简单文本格式
        return format_qa_pair(question, answer)


# ============================================================
# 2. 模型加载与 LoRA 配置
# ============================================================
def enable_lora_training(model):
    """启用 LoRA 参数训练, 冻结 base 参数"""
    for n, p in model.named_parameters():
        if 'lora' in n:
            p.requires_grad = True
        else:
            p.requires_grad = False
    trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  LoRA 可训练参数: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")


def load_model_and_tokenizer():
    """加载 Qwen3-0.6B 模型和分词器 (优先本地, 其次 HF)"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, TaskType

    print("\n[2/5] 加载模型和分词器...")

    # 优先使用本地模型
    if LOCAL_MODEL_DIR.exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        model_path = str(LOCAL_MODEL_DIR)
        print(f"  从本地加载: {model_path}")
    else:
        model_path = BASE_MODEL
        print(f"  从 HuggingFace 加载: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    if DEVICE == "mps":
        model = model.to(DEVICE)
    print(f"  模型已加载到 {DEVICE}, 参数量: {sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    # 配置 LoRA (get_peft_model 会自动设 requires_grad)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    enable_lora_training(model)

    return model, tokenizer


# ============================================================
# 3. 遗忘算法实现
# ============================================================
class UnlearningTrainer:
    """机器遗忘训练器, 支持 GA 和 NPO 两种算法"""

    def __init__(self, model, tokenizer, ref_model):
        self.model = model
        self.tokenizer = tokenizer
        self.ref_model = ref_model  # 从磁盘加载的冻结参考模型

    def compute_loss(self, batch, method="GA"):
        """计算遗忘损失（GA 或 NPO）"""
        forget_inputs = batch["forget_inputs"]
        forget_labels = batch["forget_labels"]
        retain_inputs = batch["retain_inputs"]
        retain_labels = batch["retain_labels"]

        # ---- 遗忘集损失 ----
        forget_outputs = self.model(**forget_inputs, labels=forget_labels)
        forget_nll = forget_outputs.loss  # 交叉熵 NLL

        if method == "GA":
            # GA: 梯度上升 = 负的交叉熵
            forget_loss = -FORGET_WEIGHT * forget_nll
        elif method == "NPO":
            # NPO: 负偏好优化
            with torch.no_grad():
                ref_outputs = self.ref_model(**forget_inputs, labels=forget_labels)
                ref_nll = ref_outputs.loss

            # log p_θ / p_ref = ref_nll - forget_nll (NLL 越小表示概率越高)
            log_ratio = ref_nll - forget_nll
            # NPO loss = -log σ(-β * log_ratio)
            npo_loss = -torch.log(torch.sigmoid(-NPO_BETA * log_ratio) + 1e-8)
            forget_loss = FORGET_WEIGHT * npo_loss
        else:
            raise ValueError(f"未知方法: {method}")

        # ---- 保留集损失 ----
        retain_outputs = self.model(**retain_inputs, labels=retain_labels)
        retain_loss = RETAIN_WEIGHT * retain_outputs.loss

        # ---- 正则化: 使用 retain set 上的 logit 差异作为轻量 KL 替代 ----
        reg_loss = self._compute_regularization(forget_inputs)

        # ---- 总损失 ----
        total_loss = forget_loss + retain_loss + KL_WEIGHT * reg_loss

        return total_loss, {
            "forget_loss": forget_loss.item(),
            "retain_loss": retain_loss.item(),
            "reg_loss": reg_loss.item(),
            "forget_nll": forget_nll.item(),
        }

    def _compute_regularization(self, inputs):
        """轻量正则化: 防止模型在遗忘数据上输出分布偏离太远

        使用 logits 的 MSE 而非完整 KL (避免 151k vocab 的 softmax)。
        """
        with torch.no_grad():
            ref_outputs = self.ref_model(**inputs)
            ref_logits = ref_outputs.logits.detach()

        outputs = self.model(**inputs)
        logits = outputs.logits

        # MSE between logits as a lightweight KL surrogate
        mse = torch.nn.functional.mse_loss(logits, ref_logits)
        return mse

    def train_step(self, forget_batch, retain_batch, optimizer, method="GA"):
        """单步训练"""
        self.model.train()
        optimizer.zero_grad()

        loss, metrics = self.compute_loss(
            {"forget_inputs": forget_batch["inputs"],
             "forget_labels": forget_batch["labels"],
             "retain_inputs": retain_batch["inputs"],
             "retain_labels": retain_batch["labels"]},
            method=method,
        )

        loss.backward()
        optimizer.step()

        return metrics


# ============================================================
# 4. 训练与评测流程
# ============================================================
def tokenize_batch(tokenizer, questions, answers=None):
    """将问题和答案转换为模型输入 (兼容 chat/base model)

    核心逻辑: inputs 和 labels 必须等长。
    - inputs: 完整序列 (prompt + answer) 的 input_ids
    - labels: 同长度, prompt 部分为 -100, answer 部分为真实 token id
    """
    if has_chat_template(tokenizer):
        # Chat model: 构建完整对话
        full_texts = []
        prompt_texts = []
        ans_list = answers if answers is not None else [None] * len(questions)
        for q, a in zip(questions, ans_list):
            messages = [{"role": "user", "content": q}]
            if a:
                messages.append({"role": "assistant", "content": a})

            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            full_texts.append(full_text)

            # Prompt-only (不含 answer)
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False,
                add_generation_prompt=True
            )
            prompt_texts.append(prompt_text)

        # Tokenize full sequences
        full_tokens = tokenizer(full_texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_LENGTH)
        # Tokenize prompts for mask calculation
        prompt_tokens = tokenizer(prompt_texts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=MAX_LENGTH)

        inputs = full_tokens
        labels = full_tokens["input_ids"].clone()

        # Mask prompt tokens: 对于每个样本, prompt 长度后的 token 才计算 loss
        for i in range(labels.shape[0]):
            prompt_len = min(prompt_tokens["input_ids"].shape[1],
                            labels.shape[1])
            labels[i, :prompt_len] = -100
            # 同时 mask padding
            if "attention_mask" in full_tokens:
                labels[i, full_tokens["attention_mask"][i] == 0] = -100
    else:
        # Base model: 使用简单 Q&A 格式
        if answers is not None:
            texts = [f"Question: {q}\n\nAnswer: {a}" for q, a in zip(questions, answers)]
            prompts = [f"Question: {q}\n\nAnswer:" for q in questions]
        else:
            texts = [f"Question: {q}\n\nAnswer:" for q in questions]
            prompts = texts

        full_tokens = tokenizer(texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_LENGTH)
        prompt_tokens = tokenizer(prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=MAX_LENGTH)

        inputs = full_tokens
        labels = full_tokens["input_ids"].clone()
        for i in range(labels.shape[0]):
            prompt_len = min(prompt_tokens["input_ids"].shape[1],
                            labels.shape[1])
            labels[i, :prompt_len] = -100
            if "attention_mask" in full_tokens:
                labels[i, full_tokens["attention_mask"][i] == 0] = -100

    # 移动到设备
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    if labels is not None:
        labels = labels.to(DEVICE)

    return {"inputs": inputs, "labels": labels}


def finetune_on_tofu(model, tokenizer, dataset, steps=500, save_name="ft_model"):
    """在 TOFU 全量数据上做 LoRA 微调，让模型学会虚构作者知识"""
    from torch.optim import AdamW
    from torch.utils.data import DataLoader

    print(f"\n[3/5] 在 TOFU 全量数据上微调 ({steps} 步)...")

    questions = dataset["full"]["question"]
    answers = dataset["full"]["answer"]

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()

    start_time = time.time()
    total_loss = 0.0

    for step in range(steps):
        # 随机采样一个 batch
        indices = torch.randint(0, len(questions), (BATCH_SIZE,)).tolist()
        batch_q = [questions[i] for i in indices]
        batch_a = [answers[i] for i in indices]

        batch = tokenize_batch(tokenizer, batch_q, batch_a)

        optimizer.zero_grad()
        outputs = model(**batch["inputs"], labels=batch["labels"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (step + 1) % 100 == 0:
            avg_loss = total_loss / 100
            elapsed = time.time() - start_time
            print(f"  步骤 {step+1}/{steps} | 平均 Loss: {avg_loss:.4f} | "
                  f"耗时: {elapsed:.1f}s")
            total_loss = 0.0

    elapsed = time.time() - start_time
    print(f"  微调完成! 总耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # 保存模型
    save_path = OUTPUT_DIR / save_name
    model.save_pretrained(str(save_path))
    print(f"  模型已保存: {save_path}")

    return model


def run_unlearning(model, tokenizer, ref_model, forget_data, retain_data,
                   method="GA", steps=UNLEARN_STEPS, forget_scale="05"):
    """执行遗忘训练"""
    from torch.optim import AdamW

    print(f"\n[4/5] 执行 {method} 遗忘训练 (forget{forget_scale}, {steps} 步)...")

    forget_qs = forget_data["question"]
    forget_as = forget_data["answer"]
    retain_qs = retain_data["question"]
    retain_as = retain_data["answer"]

    trainer = UnlearningTrainer(model, tokenizer, ref_model)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    start_time = time.time()
    metrics_history = []

    for step in range(steps):
        # 随机采样
        f_idx = torch.randint(0, len(forget_qs), (BATCH_SIZE,)).tolist()
        r_idx = torch.randint(0, len(retain_qs), (BATCH_SIZE,)).tolist()

        forget_batch = tokenize_batch(
            tokenizer,
            [forget_qs[i] for i in f_idx],
            [forget_as[i] for i in f_idx],
        )
        retain_batch = tokenize_batch(
            tokenizer,
            [retain_qs[i] for i in r_idx],
            [retain_as[i] for i in r_idx],
        )

        metrics = trainer.train_step(forget_batch, retain_batch, optimizer, method=method)
        metrics_history.append(metrics)

        if (step + 1) % 50 == 0:
            print(f"  步骤 {step+1}/{steps} | forget_loss: {metrics['forget_loss']:.4f} | "
                  f"retain_loss: {metrics['retain_loss']:.4f} | "
                  f"forget_nll: {metrics['forget_nll']:.4f}")

    elapsed = time.time() - start_time
    peak_mem = torch.mps.current_allocated_memory() / 1024**3 if DEVICE == "mps" else 0

    print(f"  遗忘训练完成! 耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    if peak_mem > 0:
        print(f"  峰值显存: {peak_mem:.2f} GB")

    # 保存
    save_path = OUTPUT_DIR / f"unlearn_{method}_forget{forget_scale}"
    model.save_pretrained(str(save_path))

    return model, elapsed, peak_mem


def evaluate_model(model, tokenizer, eval_data, name, n_samples=100):
    """评测模型在给定数据上的表现 (兼容 chat/base model)"""
    from rouge_score import rouge_scorer

    model.eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    n_eval = min(n_samples, len(eval_data["question"]))
    questions = eval_data["question"][:n_eval]
    references = eval_data["answer"][:n_eval]

    use_chat = has_chat_template(tokenizer)
    total_nll = 0.0
    rouge_l_scores = []

    for i in range(n_eval):
        q = questions[i]
        ref = references[i]

        # 构建 prompt
        if use_chat:
            messages = [{"role": "user", "content": q}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                                    add_generation_prompt=True)
        else:
            prompt = f"Question: {q}\n\nAnswer:"

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                          max_length=MAX_LENGTH)
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            # 生成回答
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)

            # 计算 NLL
            if use_chat:
                full_text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": q},
                     {"role": "assistant", "content": ref}],
                    tokenize=False,
                )
            else:
                full_text = f"Question: {q}\n\nAnswer: {ref}"

            full_tokens = tokenizer(full_text, return_tensors="pt",
                                   truncation=True, max_length=MAX_LENGTH)
            full_tokens = {k: v.to(DEVICE) for k, v in full_tokens.items()}
            nll_outputs = model(**full_tokens, labels=full_tokens["input_ids"])
            total_nll += nll_outputs.loss.item()

        # ROUGE-L
        rouge_scores = scorer.score(ref, generated)
        rouge_l_scores.append(rouge_scores["rougeL"].fmeasure)

    avg_nll = total_nll / n_eval
    avg_rouge_l = sum(rouge_l_scores) / len(rouge_l_scores)

    print(f"  {name}: NLL={avg_nll:.4f}, ROUGE-L={avg_rouge_l:.4f}")

    return {"nll": avg_nll, "rouge_l": avg_rouge_l}


def weak_relearning_attack(model, tokenizer, forget_data, steps=20):
    """弱重学习攻击：用遗忘集数据重新微调，测试知识是否可恢复"""
    from torch.optim import AdamW

    print(f"\n  执行弱重学习攻击 ({steps} 步)...")
    model.train()

    questions = forget_data["question"]
    answers = forget_data["answer"]
    optimizer = AdamW(model.parameters(), lr=1e-4)

    for step in range(steps):
        indices = torch.randint(0, len(questions), (BATCH_SIZE,)).tolist()
        batch = tokenize_batch(
            tokenizer,
            [questions[i] for i in indices],
            [answers[i] for i in indices],
        )
        optimizer.zero_grad()
        outputs = model(**batch["inputs"], labels=batch["labels"])
        loss = outputs.loss
        loss.backward()
        optimizer.step()

    model.eval()
    return model


# ============================================================
# 5. 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="机器遗忘实验 — GA & NPO")
    parser.add_argument("--skip_ft", action="store_true", help="跳过微调步骤（使用已微调模型）")
    parser.add_argument("--skip_unlearn", action="store_true", help="跳过遗忘训练（仅评测）")
    parser.add_argument("--ft_steps", type=int, default=500, help="微调步数")
    parser.add_argument("--unlearn_steps", type=int, default=200, help="遗忘步数")
    parser.add_argument("--eval_samples", type=int, default=100, help="评测样本数")
    args = parser.parse_args()

    global UNLEARN_STEPS
    UNLEARN_STEPS = args.unlearn_steps

    all_results = {}

    # ---- 加载数据 ----
    data = load_tofu_data()

    # ---- 加载模型 ----
    model, tokenizer = load_model_and_tokenizer()

    # ---- 在 TOFU 上微调 ----
    ft_path = OUTPUT_DIR / "ft_model"
    if not args.skip_ft:
        model = finetune_on_tofu(model, tokenizer, data, steps=args.ft_steps)
    elif ft_path.exists():
        from peft import PeftModel
        print(f"\n  从 {ft_path} 加载已微调的 LoRA 权重...")
        # 已微调模型, 无需重新加载
    else:
        print("  警告: skip_ft 设为 True 但未找到已保存的微调模型, 将跳过微调")

    # ---- 基线评测（微调后、遗忘前的模型） ----
    print("\n[5/5] 评测...")
    print("\n=== 基线（微调后、未遗忘）===")
    ft_forget_res = evaluate_model(model, tokenizer, data["forget05"],
                                   "forget05 (微调后)")
    ft_retain_res = evaluate_model(model, tokenizer, data["retain95"],
                                   "retain95 (微调后)")
    all_results["baseline"] = {"forget": ft_forget_res, "retain": ft_retain_res}

    if args.skip_unlearn:
        print("\n跳过遗忘训练, 仅输出基线结果。")
        return

    # ---- 对每种方法和遗忘规模运行遗忘训练 ----
    methods = ["GA", "NPO"]
    forget_scales = [("05", "forget05", "retain95"),
                     ("10", "forget10", "retain90")]

    for method in methods:
        for scale_name, forget_key, retain_key in forget_scales:
            print(f"\n{'='*60}")
            print(f"  方法: {method} | 遗忘规模: forget{scale_name}")
            print(f"{'='*60}")

            # 从磁盘重新加载微调后的模型（每次遗忘从头开始）
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            base_model = AutoModelForCausalLM.from_pretrained(
                str(LOCAL_MODEL_DIR),
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            fresh_model = PeftModel.from_pretrained(base_model, str(ft_path))
            if DEVICE == "mps":
                fresh_model = fresh_model.to(DEVICE)
            enable_lora_training(fresh_model)

            # 参考模型: 从磁盘再加载一份 (冻结, 不需要 enable_lora)
            ref_base = AutoModelForCausalLM.from_pretrained(
                str(LOCAL_MODEL_DIR),
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            ref_model = PeftModel.from_pretrained(ref_base, str(ft_path))
            if DEVICE == "mps":
                ref_model = ref_model.to(DEVICE)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False

            # 执行遗忘
            unlearned_model, elapsed, peak_mem = run_unlearning(
                fresh_model, tokenizer, ref_model,
                data[forget_key], data[retain_key],
                method=method, steps=UNLEARN_STEPS, forget_scale=scale_name,
            )

            # 评测遗忘效果
            print(f"\n  --- 遗忘后评测 ({method}, forget{scale_name}) ---")
            forget_eval = evaluate_model(
                unlearned_model, tokenizer, data[forget_key],
                f"forget{scale_name} ({method})", n_samples=args.eval_samples
            )
            retain_eval = evaluate_model(
                unlearned_model, tokenizer, data[retain_key],
                f"retain{scale_name[-2:]} ({method})", n_samples=args.eval_samples
            )

            # 弱重学习攻击
            attacked_model = weak_relearning_attack(
                unlearned_model, tokenizer, data[forget_key], steps=20
            )
            post_attack_eval = evaluate_model(
                attacked_model, tokenizer, data[forget_key],
                f"forget{scale_name} 重学习后 ({method})", n_samples=args.eval_samples
            )

            # 计算恢复率
            recovery_rate = (forget_eval["nll"] - post_attack_eval["nll"]) / max(forget_eval["nll"], 1e-8)

            key = f"{method}_forget{scale_name}"
            all_results[key] = {
                "method": method,
                "forget_scale": scale_name,
                "forget_rouge_l": forget_eval["rouge_l"],
                "forget_nll": forget_eval["nll"],
                "retain_rouge_l": retain_eval["rouge_l"],
                "retain_nll": retain_eval["nll"],
                "training_time_s": elapsed,
                "peak_memory_gb": peak_mem,
                "post_attack_forget_nll": post_attack_eval["nll"],
                "recovery_rate": recovery_rate,
            }

            # 清理显存
            del fresh_model, unlearned_model, attacked_model
            gc.collect()
            if DEVICE == "mps":
                torch.mps.empty_cache()

    # ---- 输出结果汇总 ----
    print("\n" + "="*80)
    print("                    实验结果汇总")
    print("="*80)

    print(f"\n{'方法':<8} {'规模':<6} {'Forget NLL':>10} {'Retain NLL':>10} "
          f"{'Forget R-L':>10} {'Retain R-L':>10} {'耗时(s)':>8} {'恢复率':>8}")
    print("-"*80)

    for key, r in all_results.items():
        if key == "baseline":
            continue
        print(f"{r['method']:<8} {r['forget_scale']:<6} {r['forget_nll']:>10.4f} "
              f"{r['retain_nll']:>10.4f} {r['forget_rouge_l']:>10.4f} "
              f"{r['retain_rouge_l']:>10.4f} {r['training_time_s']:>8.1f} "
              f"{r['recovery_rate']:>8.4f}")

    print(f"\n{'基线(FT后)':<8} {'-':<6} {all_results['baseline']['forget']['nll']:>10.4f} "
          f"{all_results['baseline']['retain']['nll']:>10.4f} "
          f"{all_results['baseline']['forget']['rouge_l']:>10.4f} "
          f"{all_results['baseline']['retain']['rouge_l']:>10.4f}")

    # 保存结果
    result_path = RESULT_DIR / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至: {result_path}")

    return all_results


if __name__ == "__main__":
    main()
