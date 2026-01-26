import os
import argparse
import numpy as np
from datasets import load_dataset
from huggingface_hub import login
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from peft import get_peft_model, LoraConfig, TaskType


def parse_args():
    p = argparse.ArgumentParser()
    # Base and Data
    p.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data_file", type=str, default="./listwisetrain.jsonl")
    p.add_argument("--dataset_field", type=str, default="messages", help="Dialogue field name in jsonl")
    # Training output
    p.add_argument("--output_dir", type=str, default="./results")
    # Training hyperparameters
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_steps", type=int, default=6000, help=">0 overrides num_train_epochs; -1 means follow epochs")
    #p.add_argument("--max_steps", type=int, default=-1, help=">0 overrides num_train_epochs; -1 means follow epochs")
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--bf16", action="store_true", default=False)
    # LoRA
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,v_proj",
        help="Comma-separated LoRA target modules, e.g. q_proj,v_proj,k_proj,o_proj",
    )
    # Sequence length
    p.add_argument("--max_length", type=int, default=2048)
    # Save settings
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--save_total_limit", type=int, default=6)
    # Token / Endpoint
    p.add_argument("--hf_token", type=str, default=None, help="HF token or env var HF_TOKEN/HUGGINGFACE_HUB_TOKEN")
    p.add_argument("--hf_endpoint", type=str, default=None, help="Optional HF endpoint, e.g. https://hf-mirror.com")
    p.add_argument("--report_to", type=str, default="none")
    return p.parse_args()


def main():
    args = parse_args()

    # Optional mirror endpoint
    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    # Login (required for gated models)
    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if hf_token:
        login(token=hf_token, add_to_git_credential=True)
    else:
        print("[WARN] HF token not provided. You may get a 401 error if the model is gated.")

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype="auto",
        token=hf_token,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=hf_token)

    # Set pad token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    # Configure LoRA
    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)

    # Load dataset (expects "messages" or custom field in JSONL)
    dataset = load_dataset("json", data_files=args.data_file)
    train_dataset = dataset["train"]

    # Optional: calculate token length stats
    def calculate_token_lengths(batch):
        lengths = []
        for messages in batch[args.dataset_field]:
            # Concatenate all user messages into a single input
            inputs = [m["content"][0]["content"] for m in messages if m["role"] == "user"]
            if len(inputs) > 1:
                inputs = [" ".join(inputs)]
            toks = tokenizer(inputs, truncation=False, padding=False)
            lengths.extend([len(seq) for seq in toks["input_ids"]])
        return {"lengths": lengths}

    lengths_dataset = train_dataset.map(calculate_token_lengths, batched=True)
    all_lengths = lengths_dataset["lengths"]
    if len(all_lengths) > 0:
        mean_length = float(np.mean(all_lengths))
        median_length = float(np.median(all_lengths))
        max_length = int(np.max(all_lengths))
        p90, p95, p99 = np.percentile(all_lengths, [90, 95, 99])

    # Preprocess into inputs/labels
    def preprocess_function(examples):
        all_inputs, all_targets = [], []
        for messages in examples[args.dataset_field]:
            inputs = [m["content"][0]["content"] for m in messages if m["role"] == "user"]
            targets = [m["content"][0]["content"] for m in messages if m["role"] == "assistant"]
            all_inputs.extend(inputs)
            all_targets.extend(targets)

        model_inputs = tokenizer(
            all_inputs,
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
        )
        labels = tokenizer(
            text_target=all_targets,
            max_length=args.max_length,
            truncation=True,
            padding="max_length",
        )
        # Replace pad tokens in labels with -100
        model_inputs["labels"] = [
            [-100 if t == tokenizer.pad_token_id else t for t in seq]
            for seq in labels["input_ids"]
        ]
        return model_inputs

    tokenized_dataset = train_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=train_dataset.column_names
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=args.fp16,
        bf16=args.bf16,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model("trained_model")
    print("Saved LoRA adapter to ./trained_model")


if __name__ == "__main__":
    main()
