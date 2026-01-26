import argparse
import json
import jsonlines
from vllm import LLM, SamplingParams
import sys
import os
import torch.distributed as dist
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

# Optional: set mirror endpoint if needed
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

MAX_INT = sys.maxsize


# -------------------------- LoRA loading and merging --------------------------
def load_and_merge_model(model_name: str,
                         adapter_dir: str,
                         merged_model_dir: str = "./merged_model",
                         token: str = None) -> str:
    """
    Load base model from Hugging Face, load LoRA adapter, merge weights, and save to local directory.
    Returns the path to the merged model directory.
    """
    os.makedirs(merged_model_dir, exist_ok=True)

    # Load base model and tokenizer
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        token=token,
    )
    tok = AutoTokenizer.from_pretrained(model_name, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        base.config.pad_token_id = tok.pad_token_id

    # Load LoRA and merge
    _ = PeftConfig.from_pretrained(adapter_dir)
    lora_model = PeftModel.from_pretrained(base, adapter_dir)
    merged = lora_model.merge_and_unload()

    # Save merged model and tokenizer
    merged.save_pretrained(merged_model_dir)
    tok.save_pretrained(merged_model_dir)
    return merged_model_dir


# -------------------------- Batch helper --------------------------
def batch_data(data_list, batch_size=1):
    n = len(data_list) // batch_size + (1 if len(data_list) % batch_size > 0 else 0)
    return [data_list[i * batch_size: min((i + 1) * batch_size, len(data_list))] for i in range(n)]


# -------------------------- Inference --------------------------
def my_test(model_path: str,
            data_path: str,
            start: int = 0,
            end: int = MAX_INT,
            batch_size: int = 1,
            tensor_parallel_size: int = 1,
            max_tokens: int = 2048):
    """
    Run inference with vLLM from a local merged model directory.
    Expects data_path to be a JSONL file where each line has a field "inst" for the prompt.
    """
    sampling_params = SamplingParams(
        temperature=0.1,
        top_k=40,
        top_p=0.1,
        max_tokens=max_tokens,
        stop=[],
    )
    print("Sampling parameters:", sampling_params)

    # Load model with vLLM
    llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size)

    # Read JSONL prompts
    prompts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for item in jsonlines.Reader(f):
            prompts.append("{instruction}".format(instruction=item["inst"]))

    prompts = prompts[start:end]
    print("Number of prompts:", len(prompts))

    outputs_all = []
    idx = 0
    for batch in batch_data(prompts, batch_size=batch_size):
        if not isinstance(batch, list):
            batch = [batch]
        completions = llm.generate(batch, sampling_params)
        for out in completions:
            gen = out.outputs[0].text.replace("\n", "").replace("    ", "")
            outputs_all.append(f"INDEX {idx}:" + gen)
            idx += 1

    # Save results
    import pandas as pd
    pd.DataFrame(outputs_all).to_csv("./inference.txt", index=None, header=None)
    print("Results saved to ./inference.txt")


# -------------------------- Argparse --------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
                        help="Base model name or local path")
    parser.add_argument("--adapter_dir", type=str, default="./trained_model",
                        help="LoRA adapter directory")
    parser.add_argument("--merged_model_dir", type=str, default="./merged_model",
                        help="Output directory for merged model")
    parser.add_argument("--data_file", type=str, default="./test.jsonl",
                        help="Input JSONL file path (each line should have `inst` field)")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=MAX_INT)
    parser.add_argument("--batch_size", type=int, default=80)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--hf_token", type=str, default=None,
                        help="Hugging Face token; can also use env var HF_TOKEN/HUGGINGFACE_HUB_TOKEN")
    return parser.parse_args()


# -------------------------- Main --------------------------
if __name__ == "__main__":
    args = parse_args()

    # Login (only required for gated models or downloading from HF)
    from huggingface_hub import login
    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    if hf_token:
        login(token=hf_token, add_to_git_credential=True)
    else:
        print("[WARN] HF token not provided. You may get 401 if model is gated. If using a local model, ignore this.")

    # Merge LoRA and save to local dir
    merged_dir = load_and_merge_model(
        model_name=args.model,
        adapter_dir=args.adapter_dir,
        merged_model_dir=args.merged_model_dir,
        token=hf_token,
    )

    # Run inference using vLLM
    my_test(
        model_path=merged_dir,
        data_path=args.data_file,
        start=args.start,
        end=args.end,
        batch_size=args.batch_size,
        tensor_parallel_size=args.tensor_parallel_size,
        max_tokens=args.max_tokens,
    )

    if dist.is_initialized():
        dist.destroy_process_group()