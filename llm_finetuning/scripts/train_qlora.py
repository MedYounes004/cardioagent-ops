#!/usr/bin/env python3
"""
QLoRA 4-bit fine-tuning for cardiac LLM with MLflow tracking.

Requirements (install on Colab/Kaggle GPU runtime):
  pip install unsloth[colab-new] trl peft accelerate bitsandbytes mlflow
  # Or for local: pip install -r requirements.txt

Usage:
  python train_qlora.py --config configs/training_config.yaml
"""

from __future__ import annotations

import argparse
import os
import yaml
import torch
from pathlib import Path
from typing import Any

import mlflow
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer


class MLflowCallback(TrainerCallback):
    """Log training metrics to MLflow."""

    def __init__(self, experiment_name: str, run_name: str, tracking_uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        self.run = mlflow.start_run(run_name=run_name)
        self.run_id = self.run.info.run_id
        print(f"MLflow run started: {self.run_id}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and self.run:
            mlflow.log_metrics({k: v for k, v in logs.items() if isinstance(v, (int, float))}, step=state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics and self.run:
            mlflow.log_metrics({f"eval_{k}": v for k, v in metrics.items() if isinstance(v, (int, float))}, step=state.global_step)

    def on_save(self, args, state, control, **kwargs):
        if self.run:
            mlflow.log_artifact(state.best_model_checkpoint or args.output_dir)

    def on_train_end(self, args, state, control, **kwargs):
        if self.run:
            mlflow.end_run()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def setup_model_and_tokenizer(config: dict[str, Any]):
    model_cfg = config["model"]
    quant_cfg = config["quantization"]
    qlora_cfg = config["qlora"]

    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
    )

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_id"],
        revision=model_cfg.get("model_revision", "main"),
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=getattr(torch, model_cfg.get("torch_dtype", "bfloat16")),
        trust_remote_code=True,
    )

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config["training"].get("gradient_checkpointing", True))

    # LoRA config
    lora_config = LoraConfig(
        r=qlora_cfg["r"],
        lora_alpha=qlora_cfg["lora_alpha"],
        lora_dropout=qlora_cfg["lora_dropout"],
        target_modules=qlora_cfg["target_modules"],
        bias=qlora_cfg["bias"],
        task_type=qlora_cfg["task_type"],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model_id"],
        trust_remote_code=True,
        padding_side="right",
    )
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def load_data(config: dict[str, Any], tokenizer):
    data_cfg = config["data"]
    train_path = data_cfg["train_file"]
    eval_path = data_cfg.get("eval_file")

    # Load dataset
    train_dataset = load_dataset("json", data_files=train_path, split="train")
    eval_dataset = load_dataset("json", data_files=eval_path, split="train") if eval_path else None

    def formatting_func(examples):
        return {"text": examples["text"]}

    train_dataset = train_dataset.map(formatting_func, batched=True, remove_columns=train_dataset.column_names)
    if eval_dataset:
        eval_dataset = eval_dataset.map(formatting_func, batched=True, remove_columns=eval_dataset.column_names)

    return train_dataset, eval_dataset


def train(config: dict[str, Any]):
    train_cfg = config["training"]
    mlflow_cfg = config["mlflow"]

    # Setup MLflow
    mlflow_callback = MLflowCallback(
        experiment_name=mlflow_cfg["experiment_name"],
        run_name=mlflow_cfg["run_name"],
        tracking_uri=mlflow_cfg["tracking_uri"],
    )

    # Model & tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)

    # Data
    train_dataset, eval_dataset = load_data(config, tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        max_grad_norm=train_cfg["max_grad_norm"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        save_strategy=train_cfg["save_strategy"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=train_cfg["greater_is_better"],
        report_to=train_cfg["report_to"],
        seed=train_cfg["seed"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        optim=train_cfg["optim"],
        max_seq_length=train_cfg["max_seq_length"],
        packing=train_cfg["packing"],
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=train_cfg["max_seq_length"],
        packing=train_cfg["packing"],
        callbacks=[mlflow_callback],
    )

    # Train
    trainer.train()

    # Save final model
    final_output = Path(train_cfg["output_dir"]) / "final"
    trainer.save_model(str(final_output))
    tokenizer.save_pretrained(str(final_output))

    # Log final model to MLflow
    mlflow.log_artifacts(str(final_output), artifact_path="model")

    return final_output


def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning with MLflow")
    parser.add_argument("--config", type=Path, default=Path("llm_finetuning/configs/training_config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()