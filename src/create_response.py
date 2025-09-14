import argparse
import sys
from pathlib import Path
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

def load_resume(path: str, max_chars: int | None = 8000) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Resume not found: {path}")
    text = p.read_text(encoding="utf-8", errors="ignore")
    # Collapse excessive whitespace to keep prompt compact
    text = " ".join(text.split())
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text

def build_prompt(resume_text: str, question: str) -> str:
    with open("prompt.txt", "r", encoding="utf-8") as file:
        template = file.read()
    return template.format(resume=resume_text, question=question)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate answers grounded in a resume")
    parser.add_argument(
        "-r",
        "--resume",
        help="Path to resume .txt file",
    )
    parser.add_argument(
        "-q",
        "--question",
        help="Question to ask (if omitted, prompts interactively)",
    )
    parser.add_argument(
        "--model",
        default="microsoft/Phi-3.5-mini-instruct",
        help="HF model id",
    )
    parser.add_argument("--max-chars", type=int, default=8000, help="Max resume chars to include")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="Generation length")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Speed-optimized decoding (shorter outputs, deterministic, safer settings)",
    )

    args = parser.parse_args(argv)

    question = args.question or input("Enter your question: ").strip()
    if not question:
        print("Error: question is empty", file=sys.stderr)
        return 2

    # Fast-path for summaries and short asks
    q_lower = question.lower()
    fast_mode = bool(args.fast)
    summary_like = any(k in q_lower for k in ["summary", "2-sentence", "two-sentence", "two sentence"]) 
    if summary_like:
        args.max_new_tokens = min(args.max_new_tokens, 80)
        args.temperature = 0.0
        fast_mode = True

    try:
        resume_text = load_resume(args.resume, max_chars=args.max_chars)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    use_mps = torch.backends.mps.is_available()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    if use_mps:
        # MPS is sensitive to fp16/bf16 under sampling; force float32 for stability
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float32,
            device_map=None,
        )
        # Prefer eager attention on MPS; SDPA can be slower/unstable here
        try:
            model.config.use_cache = True
            model.config._attn_implementation = "eager"
        except Exception:
            pass
        model.to("mps")
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tok,
            device="mps",
        )
    else:
        # CPU/GPU paths keep defaults; CUDA can stay in bf16/fp16 as appropriate
        model = AutoModelForCausalLM.from_pretrained(args.model)
        try:
            model.config.use_cache = True
            model.config._attn_implementation = "eager"
        except Exception:
            pass
        generator = pipeline(
            "text-generation",
            model=model,
            tokenizer=tok,
            device_map="auto",
        )

    prompt = build_prompt(resume_text, question)

    eos_id = generator.tokenizer.eos_token_id
    safe_temperature = 0.0 if fast_mode else max(1e-4, float(args.temperature))
    top_p = 1.0 if fast_mode else 0.9
    no_repeat = 6 if fast_mode else 4

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=safe_temperature > 0,
        temperature=safe_temperature,
        top_p=top_p,
        repetition_penalty=1.08 if fast_mode else 1.1,
        no_repeat_ngram_size=no_repeat,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        num_return_sequences=1,
        return_full_text=False,
        renormalize_logits=True,
        use_cache=True,
    )

    import time
    t0 = time.time()
    print(f"[info] model={args.model} | device={'mps' if use_mps else 'cpu/cuda'} | fast_mode={fast_mode} | max_new_tokens={args.max_new_tokens}")
    outputs = generator(
        prompt,
        **gen_kwargs,
    )
    t1 = time.time()
    print(f"[info] generation took {t1 - t0:.2f}s")

    text = outputs[0].get("generated_text", "").strip()
    print(text)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
