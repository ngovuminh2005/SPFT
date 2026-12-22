"""Medical multiple-choice evaluation (Beyond-Log-Likelihood, Table 2): 11,619 questions from 11 sources, answer = last
matched option letter. Reports accuracy in %, averaged over n samples. avg11: all sources; avg10: without HLE."""
import argparse
import json
import os
import sys

# The reference evaluation adds this to questions that already end with it (there written \\boxed{{}}). Kept: on a 1.5B model,
# asking once instead of twice moved the average by about one point.
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f"{HERE}/../src"]
from data import format_prompt  # noqa: E402
from medical_extract import extract_overall_answer  # noqa: E402
from vllm_dp import generate  # noqa: E402

SOURCES = {"MedMC": "MedMCQA_validation", "MedQA": "MedQA_USLME_test", "PubMed": "PubMedQA_test", "MMLU-P": "MMLU-Pro_Medical_test",
           "GPQA": "GPQA_Medical_test", "Lancet": "Lancet", "MB4": "MedBullets_op4", "MB5": "MedBullets_op5",
           "MedX": "MedXpertQA", "NEJM": "NEJM"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data", required=True, help="m1_eval_data_processed.json")
    ap.add_argument("--prompt_format", required=True, choices=("chat", "alpaca"), help="same as in training")
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="questions per source (smoke tests)")
    args = ap.parse_args()
    n = args.n if args.temperature > 0 else 1

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    by_source = {}
    for item in json.load(open(args.data)):
        by_source.setdefault(item["source"], []).append(item)
    items = [item for rows in by_source.values() for item in rows[: args.limit]]
    # token ids, so that vLLM adds no second BOS
    prompts = [{"prompt_token_ids": tokenizer(format_prompt(tokenizer, item["prompt"] + SUFFIX, args.prompt_format),
                                              add_special_tokens=False)["input_ids"]} for item in items]
    sampling = {"n": n, "temperature": args.temperature, "top_p": 1.0, "max_tokens": args.max_tokens}
    outputs = generate(args.model, [{"prompts": prompts, "sampling": sampling}], max_model_len=args.max_model_len)[0]

    os.makedirs(args.output_dir, exist_ok=True)
    accuracy = {}
    with open(f"{args.output_dir}/outputs.jsonl", "w", encoding="utf-8") as f:
        for item, texts in zip(items, outputs):
            preds = [extract_overall_answer(t, item["options"], item["answer_idx"])[0] for t in texts]
            score = sum(p.lower() == item["answer_idx"].lower() for p in preds) / n
            accuracy.setdefault(item["source"], []).append(score)
            f.write(json.dumps({"source": item["source"], "answer": item["answer_idx"], "predictions": preds, "outputs": texts},
                               ensure_ascii=False) + "\n")
    accuracy = {k: 100 * sum(v) / len(v) for k, v in accuracy.items()}
    summary = {"model": args.model, "temperature": args.temperature, "n": n}
    summary.update({short: accuracy.pop(source) for short, source in SOURCES.items()})
    summary["avg10"] = sum(summary[s] for s in SOURCES) / len(SOURCES)
    (hle,) = accuracy.values()  # the 11th source
    summary["HLE"] = hle
    summary["avg11"] = (10 * summary["avg10"] + hle) / 11
    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
