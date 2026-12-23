#!/usr/bin/env python3
"""
Export QLoRA fine-tuned model to GGUF format for Ollama.

Requirements:
  - llama.cpp compiled (or use prebuilt)
  - huggingface_hub for model download
  - transformers, peft

Usage:
  python export_gguf.py --model-dir outputs/qwen2.5-7b-cardio-qlora/final \
                       --output-dir outputs/gguf \
                       --quantization q4_k_m
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_llama_cpp(llama_cpp_path: str | None) -> Path:
    """Find or clone llama.cpp."""
    if llama_cpp_path and Path(llama_cpp_path).exists():
        return Path(llama_cpp_path)

    # Check common locations
    for path in [
        Path("./llama.cpp"),
        Path("../llama.cpp"),
        Path.home() / "llama.cpp",
        Path("/opt/llama.cpp"),
    ]:
        if (path / "convert-hf-to-gguf.py").exists() or (path / "llama-quantize").exists():
            return path

    # Clone if not found
    print("llama.cpp not found, cloning...")
    clone_path = Path("./llama.cpp")
    subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp.git", str(clone_path)], check=True)
    # Build
    subprocess.run(["make", "-j$(nproc)"], cwd=clone_path, check=True, shell=True)
    return clone_path


def convert_to_gguf(model_dir: Path, output_dir: Path, llama_cpp_dir: Path, quantization: str = "q4_k_m"):
    """Convert HF model to GGUF using llama.cpp."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find conversion script
    convert_script = llama_cpp_dir / "convert-hf-to-gguf.py"
    if not convert_script.exists():
        # Try newer location
        convert_script = llama_cpp_dir / "llama.cpp" / "convert-hf-to-gguf.py"
    if not convert_script.exists():
        # Try the new convert script location (llama.cpp moved it)
        for p in llama_cpp_dir.rglob("convert-hf-to-gguf.py"):
            convert_script = p
            break

    if not convert_script.exists():
        raise FileNotFoundError(f"convert-hf-to-gguf.py not found in {llama_cpp_dir}")

    # Output path
    gguf_path = output_dir / f"model-{quantization}.gguf"

    # Convert
    print(f"Converting {model_dir} to GGUF...")
    cmd = [
        sys.executable, str(convert_script),
        str(model_dir),
        "--outfile", str(gguf_path),
        "--outtype", quantization,
    ]
    subprocess.run(cmd, check=True)

    print(f"GGUF model saved to: {gguf_path}")
    return gguf_path


def create_ollama_modelfile(model_path: Path, output_dir: Path, base_model: str = "qwen2.5:7b") -> Path:
    """Create Ollama Modelfile for the GGUF model."""
    modelfile = output_dir / "Modelfile"
    # Get just the filename for the FROM directive
    model_filename = model_path.name

    content = f"""FROM ./{model_filename}

TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"

SYSTEM \"\"\"You are CardioAgent, an AI assistant for phonocardiogram (PCG) analysis support.
You provide educational information to clinicians and researchers.
You do NOT diagnose, prescribe, or replace clinical judgment.
Always include appropriate uncertainty language and defer to the treating clinician.
When uncertain, say so explicitly. Never invent findings or citations.\"\"\"
"""
    modelfile.write_text(content)
    print(f"Modelfile created: {modelfile}")
    return modelfile


def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned model to GGUF for Ollama")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to fine-tuned HF model (LoRA merged or full)")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/gguf"))
    parser.add_argument("--quantization", type=str, default="q4_k_m",
                        choices=["q4_k_m", "q5_k_m", "q8_0", "f16", "q2_k", "q3_k_m", "q6_k"])
    parser.add_argument("--llama-cpp", type=Path, help="Path to llama.cpp directory")
    parser.add_argument("--base-model", type=str, default="qwen2.5:7b", help="Base model name for Ollama Modelfile")
    parser.add_argument("--merge-lora", action="store_true", help="Merge LoRA adapters before export")
    args = parser.parse_args()

    # Find llama.cpp
    llama_cpp_dir = find_llama_cpp(str(args.llama_cpp) if args.llama_cpp else None)
    print(f"Using llama.cpp at: {llama_cpp_dir}")

    # If LoRA model, merge first
    model_dir = args.model_dir
    if args.merge_lora:
        print("Merging LoRA adapters...")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        # Detect base model from adapter config
        adapter_config = model_dir / "adapter_config.json"
        if adapter_config.exists():
            import json
            with adapter_config.open() as f:
                cfg = json.load(f)
            base_model_id = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-7B-Instruct")

            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base_model, str(model_dir))
            model = model.merge_and_unload()

            merged_dir = model_dir.parent / "merged"
            model.save_pretrained(str(merged_dir))
            tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
            tokenizer.save_pretrained(str(merged_dir))
            model_dir = merged_dir
            print(f"Merged model saved to: {model_dir}")

    # Convert to GGUF
    gguf_path = convert_to_gguf(model_dir, args.output_dir, llama_cpp_dir, args.quantization)

    # Create Modelfile
    create_ollama_modelfile(gguf_path, args.output_dir, args.base_model)

    # Copy GGUF to same dir as Modelfile for ollama create
    final_gguf = args.output_dir / gguf_path.name
    if gguf_path != final_gguf:
        shutil.copy2(gguf_path, final_gguf)

    print(f"\n=== Ollama Installation Instructions ===")
    print(f"cd {args.output_dir}")
    print(f"ollama create cardio-qwen -f Modelfile")
    print(f"\nThen in docker-compose.yml, the llm-server will serve this model.")


if __name__ == "__main__":
    main()