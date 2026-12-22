"""Code evaluation of the PriFT paper: HumanEval+, MBPP+ (EvalPlus 0.3.1 instruct prompt) and the problems added by
LiveCodeBench release v5 / v6 (official Qwen instruct prompt and grader). Reports pass@1 in %, averaged over n samples.
WARNING: this runs model-written programs on this machine."""
import argparse
import base64
import json
import os
import pickle
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vllm_dp import generate  # noqa: E402

LCB_FILES = {"lcb_v5": "test5.jsonl", "lcb_v6": "test6.jsonl"}
LCB_MEMORY_GB = 2  # memory limit of each LiveCodeBench program


# ------------------------------------------------------------------------------------------------------ EvalPlus
def evalplus_job(dataset, model, limit, n, temperature):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.provider.utility import EOS, make_raw_chat_prompt
    from transformers import AutoTokenizer

    problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    instruction = "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
    response = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:"
    prompts = [make_raw_chat_prompt(p["prompt"].strip() + "\n", instruction, response, tokenizer)
               for p in list(problems.values())[:limit]]
    sampling = {"n": n, "temperature": temperature, "top_p": 0.95 if temperature > 0 else 1.0, "max_tokens": 768,
                "stop": [*EOS, "\n```\n"]}
    return problems, {"prompts": prompts, "sampling": sampling}


def score_evalplus(dataset, problems, texts, output_dir):
    from evalplus.evaluate import evaluate
    from evalplus.sanitize import sanitize

    path = f"{output_dir}/{dataset}.jsonl"
    result_path = path.replace(".jsonl", "_eval_results.json")
    if os.path.exists(result_path):
        os.remove(result_path)
    with open(path, "w") as f:
        for i, (task_id, problem) in enumerate(problems.items()):  # tasks beyond --limit get an empty solution
            for text in texts[i] if i < len(texts) else [""]:
                code = sanitize(text.replace("\t", "    "), entrypoint=problem["entry_point"]) if text else ""
                f.write(json.dumps({"task_id": task_id, "solution": code}) + "\n")
    evaluate(dataset=dataset, samples=path)
    results = json.load(open(result_path))["eval"]
    done = [results[t] for t in list(problems)[: len(texts)]]
    passed = [sum(r["base_status"] == r["plus_status"] == "pass" for r in rows) / len(rows) for rows in done]
    return 100 * sum(passed) / len(passed)


# ------------------------------------------------------------------------------------------------- LiveCodeBench
def load_lcb(data_dir, name, limit):
    with open(f"{data_dir}/{LCB_FILES[name]}") as f:
        return [json.loads(line) for line in f][:limit]


def lcb_prompt(p):
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n\n"
            "You will be given a question (problem specification) and will generate a correct Python program that matches the "
            "specification and passes all tests. You will NOT return anything except for the program.\n\n"
            f"Question: {p['question_content']}\n\n")
    if p["starter_code"]:
        text += ("You will use the following starter code to write the solution to the problem and enclose your code within "
                 f"delimiters.\n```python\n{p['starter_code']}\n```\n\n<|im_end|>\n")
    else:
        text += ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
                 "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
                 "inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n<|im_end|>\n")
    return text + "<|im_start|>assistant\n"


def lcb_tests(p):
    private = p["private_test_cases"]
    try:
        private = json.loads(private)
    except ValueError:
        private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(private))))
    tests = json.loads(p["public_test_cases"]) + private
    return {"input_output": json.dumps({"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                                        "fn_name": json.loads(p["metadata"]).get("func_name")})}


def last_code_block(text):
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1 : fences[-1]]) if len(fences) > 1 else ""


def score_lcb(problems, texts):
    from lcb import testing_util
    from lcb.compute_code_generation_metrics import codegen_metrics

    guard = testing_util.reliability_guard

    def limited_guard(maximum_memory_bytes=None):  # upstream sets no limit: one runaway program can exhaust the RAM
        used = next(int(x.split()[1]) * 1024 for x in open("/proc/self/status") if x.startswith("VmSize:"))
        guard(used + LCB_MEMORY_GB * 2**30)

    testing_util.reliability_guard = limited_guard
    try:
        codes = [[last_code_block(t) for t in row] for row in texts]
        metrics = codegen_metrics([lcb_tests(p) for p in problems], codes, k_list=[1], num_process_evaluate=16, timeout=6)[0]
    finally:
        testing_util.reliability_guard = guard
    return 100 * float(metrics["pass@1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--lcb_dir", required=True, help="folder with LiveCodeBench test5.jsonl and test6.jsonl")
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="problems per set (smoke tests)")
    args = ap.parse_args()
    n = args.n if args.temperature > 0 else 1

    evalplus = {d: evalplus_job(d, args.model, args.limit, n, args.temperature) for d in ("humaneval", "mbpp")}
    lcb = {d: load_lcb(args.lcb_dir, d, args.limit) for d in LCB_FILES}
    sampling = {"n": n, "temperature": args.temperature, "top_p": 0.95 if args.temperature > 0 else 1.0, "max_tokens": 2000}
    jobs = [job for _, job in evalplus.values()] + [{"prompts": [lcb_prompt(p) for p in ps], "sampling": sampling} for ps in lcb.values()]
    outputs = dict(zip([*evalplus, *lcb], generate(args.model, jobs, max_model_len=8192)))

    os.makedirs(args.output_dir, exist_ok=True)
    with open(f"{args.output_dir}/outputs.json", "w") as f:
        json.dump(outputs, f)
    summary = {"model": args.model, "temperature": args.temperature, "n": n}
    for d, (problems, _) in evalplus.items():
        summary[d] = score_evalplus(d, problems, outputs[d], args.output_dir)
    for d, problems in lcb.items():
        summary[d] = score_lcb(problems, outputs[d])
    summary["mean"] = sum(summary[d] for d in outputs) / len(outputs)
    with open(f"{args.output_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
