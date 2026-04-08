"""
户子 LoRA 微调 — Modal 云训练脚本

用法：
    modal run modal_train.py                           # 默认 14B 模型
    modal run modal_train.py --model-size 32b          # 用 32B 模型
    modal run modal_train.py --epochs 2 --rank 32      # 自定义参数
    modal run modal_train.py --detach                   # 后台运行
"""

import modal
import os

app = modal.App("huzi-lora")

# 容器镜像：Unsloth + 依赖
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .run_commands(
        "pip install torch torchvision torchaudio",
    )
    .run_commands(
        "pip install nvidia-nvjitlink-cu12",
        "echo /usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib >> /etc/ld.so.conf.d/nvjitlink.conf",
        "ldconfig",
    )
    .run_commands(
        "pip install xformers trl peft accelerate bitsandbytes datasets huggingface_hub safetensors transformers Pillow sentencepiece protobuf triton",
    )
    .run_commands(
        "pip install --no-deps 'unsloth @ git+https://github.com/unslothai/unsloth.git'",
        "pip install --no-deps 'unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git'",
    )
    .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/nvidia/nvjitlink/lib:/usr/local/cuda/lib64"})
)

# 持久化存储
model_cache = modal.Volume.from_name("huzi-model-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("huzi-training-output", create_if_missing=True)
data_vol = modal.Volume.from_name("huzi-training-data", create_if_missing=True)

MODEL_MAP = {
    "7b": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
    "14b": "unsloth/Qwen2.5-14B-Instruct-bnb-4bit",
    "32b": "unsloth/Qwen2.5-32B-Instruct-bnb-4bit",
}

GPU_MAP = {
    "7b": "L40S",
    "14b": "L40S",
    "32b": "A100-80GB",
}


@app.function(
    image=image,
    gpu="A100-80GB",
    timeout=7200,
    volumes={
        "/models": model_cache,
        "/output": output_vol,
        "/data": data_vol,
    },
)
def train(
    model_size: str = "32b",
    epochs: int = 10,
    rank: int = 32,
    lr: float = 1e-4,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_seq_length: int = 2048,
):
    import json
    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    model_name = MODEL_MAP.get(model_size, MODEL_MAP["14b"])
    print(f"=== 户子 LoRA 训练 ===")
    print(f"模型: {model_name}")
    print(f"Epochs: {epochs}, Rank: {rank}, LR: {lr}")
    print(f"Batch: {batch_size}, Grad Accum: {grad_accum}, Effective Batch: {batch_size * grad_accum}")
    print(f"Max Seq Length: {max_seq_length}")

    # 加载模型
    print("\n[1/4] 加载模型...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
        cache_dir="/models",
    )

    # 添加 LoRA
    print("[2/4] 配置 LoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=rank,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 加载训练数据
    print("[3/4] 加载数据...")
    train_data = []
    with open("/data/train.jsonl", "r") as f:
        for line in f:
            train_data.append(json.loads(line))

    val_data = []
    with open("/data/valid.jsonl", "r") as f:
        for line in f:
            val_data.append(json.loads(line))

    # 转换为 Dataset
    def format_chat(example):
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_dataset = Dataset.from_list(train_data).map(format_chat)
    val_dataset = Dataset.from_list(val_data).map(format_chat)

    print(f"训练集: {len(train_dataset)} 条")
    print(f"验证集: {len(val_dataset)} 条")

    # 计算步数
    steps_per_epoch = len(train_dataset) // (batch_size * grad_accum)
    total_steps = steps_per_epoch * epochs
    eval_steps = max(steps_per_epoch // 4, 10)
    save_steps = eval_steps
    warmup_steps = min(total_steps // 10, 50)

    print(f"Steps/epoch: {steps_per_epoch}, Total: {total_steps}")
    print(f"Eval every: {eval_steps} steps, Warmup: {warmup_steps} steps")

    # 训练配置
    print("[4/4] 开始训练...")
    training_args = SFTConfig(
        output_dir="/output/checkpoints",
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=True,
        max_seq_length=max_seq_length,
        max_length=None,
        dataset_text_field="text",
        packing=True,
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
    )

    trainer.train()

    # 保存最佳模型
    print("\n=== 训练完成 ===")
    print("保存 LoRA adapter...")
    model.save_pretrained("/output/best_adapter")
    tokenizer.save_pretrained("/output/best_adapter")

    # 保存训练日志
    log_history = trainer.state.log_history
    with open("/output/training_log.json", "w") as f:
        json.dump(log_history, f, indent=2)

    # 打印最终结果
    eval_results = [l for l in log_history if "eval_loss" in l]
    if eval_results:
        best = min(eval_results, key=lambda x: x["eval_loss"])
        print(f"最佳 Val Loss: {best['eval_loss']:.4f} (step {best.get('step', '?')})")

    train_results = [l for l in log_history if "loss" in l and "eval_loss" not in l]
    if train_results:
        print(f"最终 Train Loss: {train_results[-1]['loss']:.4f}")

    # commit volumes
    output_vol.commit()
    print("\nAdapter 已保存到 Modal Volume 'huzi-training-output'")
    print("下载命令: modal volume get huzi-training-output best_adapter ./local_adapter/")


@app.function(image=image, volumes={"/data": data_vol})
def upload_data(train_path: str, valid_path: str, test_path: str):
    """上传训练数据到 Modal Volume"""
    import shutil
    shutil.copy2(train_path, "/data/train.jsonl")
    shutil.copy2(valid_path, "/data/valid.jsonl")
    shutil.copy2(test_path, "/data/test.jsonl")
    data_vol.commit()
    print("数据已上传到 Modal Volume 'huzi-training-data'")


@app.local_entrypoint()
def main(
    model_size: str = "32b",
    epochs: int = 10,
    rank: int = 32,
    lr: float = 1e-4,
    batch_size: int = 2,
    grad_accum: int = 4,
    max_seq_length: int = 2048,
    upload: bool = False,
):
    if upload:
        # 先上传数据
        print("上传训练数据...")
        upload_data.remote(
            "training_data/train.jsonl",
            "training_data/valid.jsonl",
            "training_data/test.jsonl",
        )
        print("数据上传完成")

    print(f"开始云训练: {model_size} 模型, {epochs} epochs, rank {rank}")
    train.remote(
        model_size=model_size,
        epochs=epochs,
        rank=rank,
        lr=lr,
        batch_size=batch_size,
        grad_accum=grad_accum,
        max_seq_length=max_seq_length,
    )
