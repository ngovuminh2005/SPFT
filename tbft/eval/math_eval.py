"""Math evaluation of the DFT / PriFT papers: MATH-500, Minerva, OlympiadBench, AIME24, AMC23; n samples per problem.
Reports Avg@n (mean accuracy of one sample) and Pass@n (solved by at least one of the n samples), in %.
Prompts, answer extraction and grading follow the Qwen2.5-Math evaluator (math_lib/)."""
import argparse
import json
import os
import sys
from concurrent.futures import TimeoutError

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, f"{HERE}/math_lib", f"{HERE}/math_lib/latex2sympy"]
from grader import math_equal_process  # noqa: E402
from parser import choice_answer_clean, parse_ground_truth, parse_question, run_execute  # noqa: E402
from pebble import ProcessPool  # noqa: E402
from vllm_dp import generate  # noqa: E402

DATASETS = ("math_oai", "minerva_math", "olympiadbench", "aime24", "amc23")
PROMPTS = {
    "qwen-boxed": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}\nPlease reason step by step, "
                  "and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n",
    "deepseek-math": "User: {}\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\nAssistant:",
}
STOP = ["</s>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<｜end▁of▁sentence｜>"]


def load(name):
    with open(f"{HERE}/math_lib/data/{name}/test.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extract(text, truth, name):
    pred = run_execute(None, text, "cot", name)[0]
    if truth in tuple("ABCDE"):
        return pred if pred in tuple("ABCDE") else choice_answer_clean(text)
    if set(truth) <= set("ABCDE") and pred is not None:  # several options
        return "".join(c for c in pred if c in "ABCDE")
    return pred


def grade(texts, references, name):
    """texts[i]: the n answers to problem i; references[i]: (solution, answer). Returns the matrix of 0/1 scores."""
    preds = [[extract(t, answer, name) for t in row] for row, (_, answer) in zip(texts, references)]
    # The reference evaluator parses the ground truth a second time before scoring; kept, since it changes one MATH answer.
    truths = [parse_ground_truth({"gt_cot": solution, "gt": answer}, name)[1] for solution, answer in references]
    tasks = [(k, p, truth) for k, (row, truth) in enumerate(zip(preds, truths)) for p in row]
    scores = []
    with ProcessPool(max_workers=min(64, os.cpu_count())) as pool:
        results = pool.map(math_equal_process, tasks, timeout=3).result()
        while True:
            try:
                scores.append(bool(next(results)))
            except StopIteration:
                break
            except TimeoutError:
                scores.append(False)
    n = len(texts[0])
    return [scores[i : i + n] for i in range(0, len(scores), n)]


def clean(text):
    text = text.rstrip()
    for word in STOP:
        text = text.split(word)[0].strip() if word in text else text
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--prompt", default="qwen-boxed", choices=PROMPTS)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="problems per set (smoke tests)")
    args = ap.parse_args()
    n = args.n if args.temperature > 0 else 1

    data = {name: load(name)[: args.limit] for name in DATASETS}
    sampling = {"n": n, "temperature": args.temperature, "top_p": 1.0, "max_tokens": args.max_tokens, "stop": STOP}
    if args.prompt == "qwen-boxed":
        sampling["stop_token_ids"] = [151645, 151643]  # <|im_end|>, <|endoftext|>
    jobs = [{"prompts": [PROMPTS[args.prompt].format(parse_question(e, name)) for e in rows], "sampling": sampling}
            for name, rows in data.items()]
    outputs = generate(args.model, jobs)

    os.makedirs(args.output_dir, exist_ok=True)
    summary = {"model": args.model, "temperature": args.temperature, "n": n}
    for (name, rows), texts in zip(data.items(), outputs):
        texts = [[clean(t) for t in row] for row in texts]
        references = [parse_ground_truth(e, name) for e in rows]
        scores = grade(texts, references, name)
        with open(f"{args.output_dir}/{name}.jsonl", "w", encoding="utf-8") as f:
            for e, (_, truth), t, s in zip(rows, references, texts, scores):
                f.write(json.dumps({"question": parse_question(e, name), "answer": truth, "outputs": t, "scores": s},
                                   ensure_ascii=False) + "\n")
        summary[name] = {"avg": 100 * sum(map(sum, scores)) / (n * len(scores)), "pass": 100 * sum(map(any, scores)) / len(scores)}
    summary["mean"] = {k: sum(summary[d][k] for d in DATASETS) / len(DATASETS) for k in ("avg", "pass")}
    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
