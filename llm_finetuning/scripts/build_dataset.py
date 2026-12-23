#!/usr/bin/env python3
"""
Build medical instruction-tuning dataset for cardiac auscultation / PCG analysis.

Creates JSONL files with the chat template format expected by Qwen/Llama.
Each example contains:
  - system prompt (clinical guardrails)
  - user question (clinical scenario or knowledge query)
  - assistant answer (evidence-based, guarded response)

Sources (to be populated with real data):
  - ESC Guidelines text chunks (from RAG corpus)
  - PCG interpretation literature
  - Cardiology textbook Q&A pairs
  - Synthetic clinical vignettes (validated by clinician)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

# System prompt with clinical safety guardrails
SYSTEM_PROMPT = """You are CardioAgent, an AI assistant for phonocardiogram (PCG) analysis support.
You provide educational information to clinicians and researchers.
You do NOT diagnose, prescribe, or replace clinical judgment.
Always include appropriate uncertainty language and defer to the treating clinician.
When uncertain, say so explicitly. Never invent findings or citations."""

# Base instruction templates for different task types
TEMPLATES = {
    "knowledge": {
        "instruction": "Answer the following cardiology question based on current guidelines.",
        "examples": [
            ("What are the ESC 2023 guidelines for atrial fibrillation rhythm control?",
             "According to the 2023 ESC Guidelines for atrial fibrillation, rhythm control is recommended..."
             " (class I recommendation for symptomatic patients). Rate control remains first-line for "
             "asymptomatic patients. Always individualize based on patient factors."),
            ("Describe the murmur of aortic stenosis.",
             "Aortic stenosis typically produces a systolic crescendo-decrescendo murmur best heard "
             "at the right upper sternal border, radiating to the carotids. The murmur peaks later "
             "in systole with more severe stenosis. This is for educational purposes only — "
             "clinical correlation required."),
        ]
    },
    "pcg_interpretation": {
        "instruction": "Interpret the following phonocardiogram findings in clinical context.",
        "examples": [
            ("A PCG recording shows a systolic murmur with crescendo-decrescendo morphology, "
             "peaking in mid-systole. What is the differential?",
             "A mid-systolic crescendo-decrescendo murmur suggests aortic stenosis, "
             "pulmonic stenosis, or hypertrophic obstructive cardiomyopathy. "
             "ECG and echocardiography are needed for definitive diagnosis. "
             "This AI interpretation is for decision support only."),
            ("The recording demonstrates an S3 gallop with elevated PCG energy in early diastole. "
             "What does this suggest?",
             "An S3 gallop in adults often indicates elevated left ventricular filling pressures "
             "and may be seen in heart failure with reduced ejection fraction. "
             "Clinical correlation with BNP, echocardiogram, and symptoms is essential. "
             "This finding should be validated by a qualified clinician."),
        ]
    },
    "clinical_vignette": {
        "instruction": "Provide a structured clinical assessment for the following case.",
        "examples": [
            ("65-year-old male with dyspnea on exertion. PCG shows harsh systolic murmur "
             "at right upper sternal border radiating to carotids. What is your assessment?",
             "Clinical scenario suggests severe aortic stenosis. The harsh systolic murmur "
             "radiating to carotids is classic. Urgent echocardiography for valve area "
             "and gradient quantification is indicated. This assessment is for educational "
             "purposes — definitive diagnosis requires cardiology evaluation."),
        ]
    },
    "guideline_lookup": {
        "instruction": "Retrieve and summarize the relevant ESC guideline recommendation.",
        "examples": [
            ("What does the ESC recommend for PCG-based screening in asymptomatic adults?",
             "Current ESC guidelines do not recommend routine PCG screening in asymptomatic "
             "adults. Auscultation remains part of the cardiovascular examination, but "
             "echocardiography is the standard for structural heart disease diagnosis. "
             "This information is based on ESC guideline summaries."),
        ]
    },
}


def build_synthetic_dataset(num_per_type: int = 50) -> list[dict[str, Any]]:
    """Generate a synthetic instruction dataset from templates."""
    data = []
    for task_type, tmpl in TEMPLATES.items():
        for _ in range(num_per_type):
            q, a = random.choice(tmpl["examples"])
            data.append({
                "task_type": task_type,
                "instruction": tmpl["instruction"],
                "input": q,
                "output": a,
            })
    random.shuffle(data)
    return data


def format_chatml(example: dict[str, Any], model_type: str = "qwen") -> dict[str, str]:
    """Format example as chat conversation for training."""
    system = SYSTEM_PROMPT
    user = f"{example['instruction']}\n\n{example['input']}"
    assistant = example["output"]

    if model_type == "qwen":
        # Qwen chat template
        text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>"
    elif model_type == "llama":
        # Llama 3.1 chat template
        text = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n{assistant}<|eot_id|>"
    else:
        # Generic format
        text = f"### System:\n{system}\n\n### User:\n{user}\n\n### Assistant:\n{assistant}"

    return {"text": text, **{k: v for k, v in example.items() if k != "output"}}


def load_external_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load additional examples from external JSONL file."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Build medical instruction dataset for cardiac LLM fine-tuning")
    parser.add_argument("--output-dir", type=Path, default=Path("llm_finetuning/data"))
    parser.add_argument("--train-file", type=str, default="train.jsonl")
    parser.add_argument("--eval-file", type=str, default="eval.jsonl")
    parser.add_argument("--model-type", choices=["qwen", "llama", "generic"], default="qwen")
    parser.add_argument("--num-synthetic", type=int, default=200, help="Synthetic examples per task type")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--external-data", type=Path, help="Path to external JSONL with additional examples")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Build synthetic data
    print(f"Generating {args.num_synthetic} synthetic examples per task type...")
    synthetic = build_synthetic_dataset(args.num_synthetic)
    print(f"Generated {len(synthetic)} synthetic examples")

    # Load external data if provided
    external = load_external_jsonl(args.external_data) if args.external_data else []
    print(f"Loaded {len(external)} external examples")

    # Combine and format
    all_examples = synthetic + external
    formatted = [format_chatml(ex, args.model_type) for ex in all_examples]

    # Split train/eval
    val_size = int(len(formatted) * args.val_split)
    train_data = formatted[val_size:]
    eval_data = formatted[:val_size]

    # Write JSONL
    train_path = args.output_dir / args.train_file
    eval_path = args.output_dir / args.eval_file

    with train_path.open("w", encoding="utf-8") as f:
        for ex in train_data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for ex in eval_data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"Train: {len(train_data)} examples -> {train_path}")
    print(f"Eval:  {len(eval_data)} examples -> {eval_path}")

    # Print sample
    print("\n--- Sample training example ---")
    print(json.dumps(train_data[0], indent=2, ensure_ascii=False)[:500] + "...")


if __name__ == "__main__":
    main()