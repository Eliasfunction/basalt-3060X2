#!/usr/bin/env python3
"""Unified 7-Benchmark Evaluation Suite for Basalt / OpenAI-Compatible Servers.

Benchmarks included:
  1. humaneval  - openai/openai_humaneval (Python coding, pass@1 via isolated execution)
  2. gsm8k      - openai/gsm8k (Grade-school math reasoning, exact numerical match)
  3. mmlu_pro   - TIGER-Lab/MMLU-Pro (10-choice graduate/professional reasoning, 14 categories)
  4. kmmlu      - HAERAE-HUB/KMMLU (Korean multi-task knowledge, 45 subjects)
  5. ifeval     - google/IFEval (Instruction-following constraint verification via lm_eval)
  6. gpqa       - fingertap/GPQA-Diamond (Graduate-level science, 198 problems)
     math500    - HuggingFaceH4/MATH-500 (Competition math, 500 problems, LaTeX/SymPy match)
  7. niah       - Needle-in-a-Haystack long-context retrieval (32K-256K x depths)

Supports presets (--preset pilot|standard|full) and per-task problem counts
(--humaneval-n, --gsm8k-n, --mmlu-pro-n, --kmmlu-n, --ifeval-n, --gpqa-n, --math500-n,
--niah-lengths, --niah-depths). Use 0 for full dataset on any task.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datasets import load_dataset


KMMLU_SUBJECTS = [
    "Accounting", "Agricultural-Sciences", "Aviation-Engineering-and-Maintenance", "Biology",
    "Chemical-Engineering", "Chemistry", "Civil-Engineering", "Computer-Science", "Construction",
    "Criminal-Law", "Ecology", "Economics", "Education", "Electrical-Engineering",
    "Electronics-Engineering", "Energy-Management", "Environmental-Science", "Fashion",
    "Food-Processing", "Gas-Technology-and-Engineering", "Geomatics", "Health", "Industrial-Engineer",
    "Information-Technology", "Interior-Architecture-and-Design", "Korean-History", "Law",
    "Machine-Design-and-Manufacturing", "Management", "Maritime-Engineering", "Marketing",
    "Materials-Engineering", "Mechanical-Engineering", "Nondestructive-Testing", "Patent",
    "Political-Science-and-Sociology", "Psychology", "Public-Safety", "Railway-and-Automotive-Engineering",
    "Real-Estate", "Refrigerating-Machinery", "Social-Welfare", "Taxation",
    "Telecommunications-and-Wireless-Technology", "Korean-Language",
]

PRESETS = {
    "pilot": {
        "humaneval_n": 10, "gsm8k_n": 10, "mmlu_pro_n": 14, "kmmlu_n": 10,
        "ifeval_n": 10, "gpqa_n": 10, "math500_n": 10,
        "niah_lengths": "32000,64000", "niah_depths": "0.1,0.5,0.9",
    },
    "standard": {
        "humaneval_n": 0, "gsm8k_n": 500, "mmlu_pro_n": 504, "kmmlu_n": 495,
        "ifeval_n": 0, "gpqa_n": 0, "math500_n": 0,
        "niah_lengths": "32000,64000,128000,200000", "niah_depths": "0.1,0.5,0.9",
    },
    "full": {
        "humaneval_n": 0, "gsm8k_n": 0, "mmlu_pro_n": 0, "kmmlu_n": 0,
        "ifeval_n": 0, "gpqa_n": 0, "math500_n": 0,
        "niah_lengths": "32000,64000,128000,200000,250000", "niah_depths": "0.1,0.5,0.9",
    },
}

ALL_TASKS = ["humaneval", "gsm8k", "mmlu_pro", "kmmlu", "ifeval", "gpqa", "math500", "niah"]


def call_llm(api_url: str, api_key: str, model: str, prompt: str,
             max_tokens: int = 2048, temp: float = 0.0, timeout: int = 300):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(api_url, data=body, headers=headers)
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                res = json.loads(r.read().decode())
            msg = res["choices"][0]["message"]
            return (msg.get("content") or "").strip(), res.get("usage", {}), time.time() - t0
        except Exception as e:
            if attempt == 2:
                return f"__ERROR__: {e}", {}, time.time() - t0
            time.sleep(3)
    return "", {}, time.time() - t0


def norm_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    except Exception:
        return s


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
            out.append(c)
        elif c == "}":
            depth -= 1
            if depth > 0:
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out).strip()


def extract_gsm8k(text: str) -> str:
    b = extract_boxed(text)
    if b:
        return norm_num(b)
    m = re.findall(r"####\s*([-+]?\d[\d,\.]*)", text)
    if m:
        return norm_num(m[-1])
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return norm_num(nums[-1]) if nums else ""


def extract_choice(text: str, letters: str) -> str:
    cls = f"[{letters}]"
    for pat in [
        r"\\boxed\{(?:\\text\{)?(" + cls + r")\}?\}",
        rf"(?:정답|답|Answer|answer)\s*[:：은는]?\s*\**\(?\s*({cls})\s*\)?\**",
        rf"\*\*({cls})\*\*",
        rf"\(({cls})\)\s*$",
        rf"(?:^|\s)({cls})(?:\.|입니다|$)",
    ]:
        m = re.findall(pat, text)
        if m:
            return m[-1].upper()
    m = re.findall(rf"\b({cls})\b", text)
    return m[-1].upper() if m else ""


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else text


def run_humaneval_check(prompt_code: str, completion: str, test_code: str, entry_point: str) -> bool:
    code = extract_code(completion)
    if f"def {entry_point}" in code:
        full = code + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    else:
        full = prompt_code + "\n" + code + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full)
        tpath = tf.name
    try:
        r = subprocess.run([sys.executable, tpath], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tpath)
        except OSError:
            pass


def norm_math(s: str) -> str:
    s = s.strip()
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\$", "$", "\\%", "%"):
        s = s.replace(tok, "")
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"\s+", "", s).rstrip(".")


def math_equal(pred: str, gold: str) -> bool:
    p, g = norm_math(pred), norm_math(gold)
    if not p:
        return False
    if p == g:
        return True
    try:
        import sympy
        def to_sym(x):
            x2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", x)
            x2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", x2)
            x2 = x2.replace("\\pi", "pi").replace("^", "**")
            return sympy.simplify(sympy.sympify(x2))
        if sympy.simplify(to_sym(p) - to_sym(g)) == 0:
            return True
    except Exception:
        pass
    try:
        return abs(float(p) - float(g)) < 1e-4
    except Exception:
        return False


def run_parallel(name, items, fn, conc):
    t0 = time.time()
    ok_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(fn, it) for it in items]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            if fut.result():
                ok_cnt += 1
            if i % max(1, min(25, len(items))) == 0 or i == len(items):
                print(f"  [{name}] {i}/{len(items)} | score={ok_cnt}/{i} ({100.0*ok_cnt/i:.1f}%) | {time.time()-t0:.1f}s", flush=True)
    dt = time.time() - t0
    return {
        "task": name, "n": len(items), "correct": ok_cnt,
        "score_pct": round(100.0 * ok_cnt / max(1, len(items)), 2),
        "elapsed_s": round(dt, 1),
    }


def eval_humaneval(cfg, limit):
    ds = load_dataset("openai/openai_humaneval", split="test")
    items = [ds[i] for i in range(len(ds) if limit <= 0 else min(limit, len(ds)))]
    def one(row):
        prompt = f"Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n```python\n{row['prompt']}\n```"
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=2048, temp=0.0)
        return run_humaneval_check(row["prompt"], out, row["test"], row["entry_point"])
    return run_parallel("HumanEval", items, one, cfg.concurrency)


def eval_gsm8k(cfg, limit):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idxs = list(range(len(ds)))
    if 0 < limit < len(idxs):
        idxs = random.Random(42).sample(idxs, limit)
    items = [ds[i] for i in idxs]
    def one(row):
        gold = extract_gsm8k(row["answer"])
        prompt = f"Solve the following math problem step by step and put your final numerical answer inside \\boxed{{}}.\n\nQuestion: {row['question']}"
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=2048, temp=0.0)
        return extract_gsm8k(out) == gold
    return run_parallel("GSM8K", items, one, cfg.concurrency)


def eval_mmlu_pro(cfg, limit):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for i, row in enumerate(ds):
        by_cat.setdefault(row["category"], []).append(i)
    rng = random.Random(42)
    if 0 < limit < len(ds):
        per = max(1, limit // len(by_cat))
        idxs = []
        for cat in sorted(by_cat):
            pool = by_cat[cat]
            idxs.extend(rng.sample(pool, min(per, len(pool))))
        rem = [i for i in range(len(ds)) if i not in set(idxs)]
        if len(idxs) < limit and rem:
            idxs.extend(rng.sample(rem, min(limit - len(idxs), len(rem))))
        idxs = idxs[:limit]
    else:
        idxs = list(range(len(ds)))
    items = [ds[i] for i in idxs]
    letters = "ABCDEFGHIJ"
    def one(row):
        opts = "\n".join(f"{letters[j]}. {o}" for j, o in enumerate(row["options"]))
        prompt = f"Answer the following multiple-choice question. Explain briefly and put ONLY the final option letter inside \\boxed{{}}.\n\nQuestion: {row['question']}\n\n{opts}"
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=2048, temp=0.0)
        return extract_choice(out, letters[:len(row["options"])]) == row["answer"].strip().upper()
    return run_parallel("MMLU-Pro", items, one, cfg.concurrency)


def eval_kmmlu(cfg, limit):
    rng = random.Random(42)
    per = max(1, limit // len(KMMLU_SUBJECTS)) if limit > 0 else 0
    subs = KMMLU_SUBJECTS if (limit == 0 or limit >= len(KMMLU_SUBJECTS)) else rng.sample(KMMLU_SUBJECTS, limit)
    items = []
    for sub in subs:
        try:
            ds = load_dataset("HAERAE-HUB/KMMLU", sub, split="test")
        except Exception:
            continue
        k = per if per > 0 else len(ds)
        for idx in rng.sample(range(len(ds)), min(k, len(ds))):
            items.append(dict(ds[idx]))
    if 0 < limit < len(items):
        items = items[:limit]
    letters = "ABCD"
    def one(row):
        opts = f"A. {row['A']}\nB. {row['B']}\nC. {row['C']}\nD. {row['D']}"
        prompt = f"다음 객관식 문제를 풀고, 최종 정답 알파벳(A, B, C, D 중 하나)을 반드시 \\boxed{{}} 안에 적어주세요.\n\n질문: {row['question']}\n\n{opts}"
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=2048, temp=0.0)
        ans = row["answer"]
        gold = letters[ans - 1] if isinstance(ans, int) else str(ans).strip().upper()
        return extract_choice(out, letters) == gold
    return run_parallel("KMMLU", items, one, cfg.concurrency)


def eval_ifeval(cfg, limit, out_dir):
    t0 = time.time()
    ifeval_dir = os.path.join(out_dir, "ifeval_raw")
    os.makedirs(ifeval_dir, exist_ok=True)
    model_args = (
        f"model={cfg.model},base_url={cfg.api_url},"
        f"num_concurrent={cfg.concurrency},max_retries=3,tokenized_requests=False"
    )
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "local-chat-completions",
        "--model_args", model_args,
        "--tasks", "ifeval",
        "--apply_chat_template",
        "--gen_kwargs", "max_gen_toks=2048,temperature=0.0",
        "--output_path", ifeval_dir,
    ]
    if limit > 0:
        cmd += ["--limit", str(limit)]
    env = os.environ.copy()
    if cfg.api_key:
        env["OPENAI_API_KEY"] = cfg.api_key
    subprocess.check_call(cmd, env=env)
    jsons = sorted(glob.glob(os.path.join(ifeval_dir, "**", "results_*.json"), recursive=True))
    metrics = {}
    if jsons:
        with open(jsons[-1]) as f:
            raw = json.load(f)
        res = raw.get("results", {}).get("ifeval", {})
        for k in ("prompt_level_strict_acc,none", "inst_level_strict_acc,none",
                  "prompt_level_loose_acc,none", "inst_level_loose_acc,none"):
            if k in res:
                metrics[k.split(",")[0]] = round(res[k] * 100.0, 2)
    return {
        "task": "IFEval",
        "n": limit if limit > 0 else 541,
        "correct": None,
        "score_pct": metrics.get("prompt_level_strict_acc", 0.0),
        "metrics": metrics,
        "elapsed_s": round(time.time() - t0, 1),
    }


def eval_gpqa(cfg, limit):
    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    items = [ds[i] for i in range(len(ds) if limit <= 0 else min(limit, len(ds)))]
    def one(row):
        prompt = "Solve the following graduate-level science multiple-choice question carefully. Put ONLY the final answer letter (A, B, C, or D) inside \\boxed{}.\n\n" + row["question"]
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=4096, temp=0.0)
        return extract_choice(out, "ABCD") == row["answer"].strip().upper()
    return run_parallel("GPQA-Diamond", items, one, cfg.concurrency)


def eval_math500(cfg, limit):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    items = [ds[i] for i in range(len(ds) if limit <= 0 else min(limit, len(ds)))]
    def one(row):
        prompt = "Solve the following competition math problem carefully. Put your final simplified answer inside \\boxed{}.\n\n" + row["problem"]
        out, _, _ = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=4096, temp=0.0)
        return math_equal(extract_boxed(out), row["answer"])
    return run_parallel("MATH-500", items, one, cfg.concurrency)


def eval_niah(cfg, lengths, depths):
    t0 = time.time()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chunks = []
    for sub in ("docs", "src/models/inkling2"):
        root_dir = os.path.join(repo_root, sub)
        if not os.path.isdir(root_dir):
            continue
        for r, _, files in os.walk(root_dir):
            for fn in sorted(files):
                if fn.endswith((".md", ".cpp", ".hpp")):
                    try:
                        with open(os.path.join(r, fn), errors="ignore") as f:
                            txt = f.read().strip()
                        if len(txt) > 500:
                            chunks.append(txt)
                    except Exception:
                        pass
    pool = "\n\n".join(chunks) or ("The architecture of modern distributed inference systems balances memory bandwidth and compute throughput. " * 200)
    max_chars = int(max(lengths) * 3.8) + 20000
    parts, idx = [], 0
    while sum(len(x) for x in parts) < max_chars:
        parts.append(f"\n--- Archive Document #{idx} ---\n" + pool)
        idx += 1
    big_text = "".join(parts)

    rng = random.Random(2026)
    runs, passed, total = [], 0, 0
    for target_toks in lengths:
        base = big_text[:int(target_toks * 3.5)]
        for depth in depths:
            total += 1
            secret = f"ORBIT-{rng.randint(100000, 999999)}"
            needle = f"\n\n[CRITICAL RECORD] The secret verification passcode for Project Basalt-Ampere is {secret}. Remember this exact passcode.\n\n"
            ins = int(len(base) * depth)
            doc = base[:ins] + needle + base[ins:]
            prompt = (
                "Read the following long archive carefully and find the secret verification passcode "
                "for Project Basalt-Ampere. Reply with ONLY the exact passcode.\n\n"
                + doc + "\n\nWhat is the exact secret verification passcode for Project Basalt-Ampere?"
            )
            out, usage, dt = call_llm(cfg.api_url, cfg.api_key, cfg.model, prompt, max_tokens=128, temp=0.0, timeout=600)
            ok = secret in out
            if ok:
                passed += 1
            pp = usage.get("prompt_tokens", 0)
            print(f"  [NIAH {target_toks//1000:3d}K @ {int(depth*100):2d}%] pp={pp:6d} | {'PASS' if ok else 'FAIL'} | {dt:5.1f}s", flush=True)
            runs.append({"target_k": target_toks // 1000, "depth": depth, "prompt_tokens": pp, "passed": ok, "elapsed_s": round(dt, 1)})
    return {
        "task": "NIAH", "n": total, "correct": passed,
        "score_pct": round(100.0 * passed / max(1, total), 2),
        "runs": runs, "elapsed_s": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Unified 7-Benchmark Suite (HumanEval, GSM8K, MMLU-Pro, KMMLU, IFEval, GPQA-Diamond, MATH-500, NIAH)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1/chat/completions", help="OpenAI chat completions endpoint")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="API key (or OPENAI_API_KEY env)")
    ap.add_argument("--model", default="qwen3.8-flash-next", help="Model alias served by basalt")
    ap.add_argument("--tasks", default="all", help="Comma-separated: all or subset of humaneval,gsm8k,mmlu_pro,kmmlu,ifeval,gpqa,math500,niah")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="standard", help="Default problem count preset")
    ap.add_argument("--humaneval-n", type=int, default=None, help="HumanEval problem count (0=all 164)")
    ap.add_argument("--gsm8k-n", type=int, default=None, help="GSM8K problem count (0=all 1319)")
    ap.add_argument("--mmlu-pro-n", type=int, default=None, help="MMLU-Pro problem count (0=all 12032)")
    ap.add_argument("--kmmlu-n", type=int, default=None, help="KMMLU problem count (0=all 35000+)")
    ap.add_argument("--ifeval-n", type=int, default=None, help="IFEval prompt count (0=all 541)")
    ap.add_argument("--gpqa-n", type=int, default=None, help="GPQA-Diamond problem count (0=all 198)")
    ap.add_argument("--math500-n", type=int, default=None, help="MATH-500 problem count (0=all 500)")
    ap.add_argument("--niah-lengths", default=None, help="Comma-separated NIAH lengths, e.g. 32000,64000,128000,200000")
    ap.add_argument("--niah-depths", default=None, help="Comma-separated NIAH depths, e.g. 0.1,0.5,0.9")
    ap.add_argument("--concurrency", type=int, default=2, help="Parallel API requests (match PARALLEL)")
    ap.add_argument("--out", default=None, help="Output JSON path")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    cfg = argparse.Namespace(api_url=args.base_url, api_key=args.api_key, model=args.model, concurrency=args.concurrency)
    counts = {
        "humaneval": args.humaneval_n if args.humaneval_n is not None else p["humaneval_n"],
        "gsm8k": args.gsm8k_n if args.gsm8k_n is not None else p["gsm8k_n"],
        "mmlu_pro": args.mmlu_pro_n if args.mmlu_pro_n is not None else p["mmlu_pro_n"],
        "kmmlu": args.kmmlu_n if args.kmmlu_n is not None else p["kmmlu_n"],
        "ifeval": args.ifeval_n if args.ifeval_n is not None else p["ifeval_n"],
        "gpqa": args.gpqa_n if args.gpqa_n is not None else p["gpqa_n"],
        "math500": args.math500_n if args.math500_n is not None else p["math500_n"],
    }
    niah_lengths = [int(x) for x in (args.niah_lengths or p["niah_lengths"]).split(",") if x.strip()]
    niah_depths = [float(x) for x in (args.niah_depths or p["niah_depths"]).split(",") if x.strip()]

    tasks = ALL_TASKS if args.tasks.strip().lower() == "all" else [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = args.out or f"eval_results/bench_{args.model}_{args.preset}_{ts}.json"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    summary = {"model": args.model, "preset": args.preset, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for t in tasks:
        print(f"\n=== [{t}] (n={counts.get(t, len(niah_lengths)*len(niah_depths))}) ===", flush=True)
        if t == "humaneval":
            r = eval_humaneval(cfg, counts["humaneval"])
        elif t == "gsm8k":
            r = eval_gsm8k(cfg, counts["gsm8k"])
        elif t == "mmlu_pro":
            r = eval_mmlu_pro(cfg, counts["mmlu_pro"])
        elif t == "kmmlu":
            r = eval_kmmlu(cfg, counts["kmmlu"])
        elif t == "ifeval":
            r = eval_ifeval(cfg, counts["ifeval"], out_dir)
        elif t == "gpqa":
            r = eval_gpqa(cfg, counts["gpqa"])
        elif t == "math500":
            r = eval_math500(cfg, counts["math500"])
        elif t == "niah":
            r = eval_niah(cfg, niah_lengths, niah_depths)
        else:
            print(f"  Unknown task: {t}, skipping.")
            continue
        summary["results"].append(r)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL BENCHMARK SUMMARY ================")
    for r in summary["results"]:
        corr = f"{r['correct']}/{r['n']}" if r.get("correct") is not None else f"N={r['n']}"
        print(f"  {r['task']:14s}: {corr:10s} = {r['score_pct']:6.2f}%  ({r['elapsed_s']}s)")
    print(f"Saved JSON: {out_path}")


if __name__ == "__main__":
    main()
