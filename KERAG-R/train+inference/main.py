# main.py
import argparse
import os
import subprocess
import sys

def run(cmd: list[str]):
    print("\n[main] Running:", " ".join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

def add_common_token_args(p):
    p.add_argument("--hf_token", type=str, default=None, help="HF token (optional)")

def main():
    parser = argparse.ArgumentParser(description="Unified entry for training+inference pipeline or zero-shot.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # -------- pipeline: train -> inference --------
    p_pipe = subparsers.add_parser("pipeline", help="Run training then inference")
    # train args
    p_pipe.add_argument("--model_name", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p_pipe.add_argument("--train_data_file", type=str, default="./listwisetrain.jsonl")
    p_pipe.add_argument("--per_device_train_batch_size", type=int, default=2)
    p_pipe.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p_pipe.add_argument("--num_train_epochs", type=float, default=1.0)
    p_pipe.add_argument("--learning_rate", type=float, default=2e-5)
    p_pipe.add_argument("--max_steps", type=int, default=-1)
    p_pipe.add_argument("--output_dir", type=str, default="./results")
    p_pipe.add_argument("--hf_endpoint", type=str, default=None)  # optional mirror
    # inference args
    p_pipe.add_argument("--infer_model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p_pipe.add_argument("--adapter_dir", type=str, default="./trained_model")
    p_pipe.add_argument("--infer_data_file", type=str, default="./test.jsonl")
    p_pipe.add_argument("--batch_size", type=int, default=80)
    p_pipe.add_argument("--tensor_parallel_size", type=int, default=1)
    p_pipe.add_argument("--max_tokens", type=int, default=2048)
    add_common_token_args(p_pipe)

    # -------- zeroshot --------
    p_zero = subparsers.add_parser("zeroshot", help="Run zero-shot inference only")
    p_zero.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p_zero.add_argument("--data_file", type=str, default="./test.jsonl")
    p_zero.add_argument("--batch_size", type=int, default=8)
    p_zero.add_argument("--tensor_parallel_size", type=int, default=1)
    add_common_token_args(p_zero)

    args = parser.parse_args()

    # propagate HF token via CLI flag
    hf_token_flag = []
    if args.hf_token:
        hf_token_flag = ["--hf_token", args.hf_token]

    if args.mode == "pipeline":
        # 1) train.py
        train_cmd = [
            sys.executable, "train.py",
            "--model_name", args.model_name,
            "--data_file", args.train_data_file,
            "--per_device_train_batch_size", str(args.per_device_train_batch_size),
            "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
            "--num_train_epochs", str(args.num_train_epochs),
            "--learning_rate", str(args.learning_rate),
            "--max_steps", str(args.max_steps),
            "--output_dir", args.output_dir,
        ]
        if args.hf_endpoint:
            train_cmd += ["--hf_endpoint", args.hf_endpoint]
        train_cmd += hf_token_flag
        run(train_cmd)

        # 2) inference.py
        infer_cmd = [
            sys.executable, "inference.py",
            "--model", args.infer_model,
            "--adapter_dir", args.adapter_dir,
            "--data_file", args.infer_data_file,
            "--batch_size", str(args.batch_size),
            "--tensor_parallel_size", str(args.tensor_parallel_size),
            "--max_tokens", str(args.max_tokens),
        ] + hf_token_flag
        run(infer_cmd)

    elif args.mode == "zeroshot":
        zero_cmd = [
            sys.executable, "zeroshot.py",
            "--model", args.model,
            "--data_file", args.data_file,
            "--batch_size", str(args.batch_size),
            "--tensor_parallel_size", str(args.tensor_parallel_size),
        ] + hf_token_flag
        run(zero_cmd)

if __name__ == "__main__":
    main()
