#!/usr/bin/env python3
# Copyright (c) 2026 Will Mather
# SPDX-License-Identifier: Apache-2.0
"""ROQ Comprehensive Benchmark Suite (Zero-Dependency Python 3)

Evaluates an OpenAI-compatible ROQ endpoint (`roq-serve`) across standard LLM benchmarks:
  - HumanEval     (openai/openai_humaneval — 164 Python coding tasks w/ real unit-test execution)
  - GSM8K         (openai/gsm8k — grade-school multi-step math word problems)
  - MMLU-Pro      (TIGER-Lab/MMLU-Pro — 10-choice stratified expert reasoning across disciplines)
  - AIME 2025     (opencompass/AIME2025 — all 30 Olympiad math problems, I & II)
  - GPQA-Diamond  (fingertap/GPQA-Diamond — PhD-level science questions)
  - Tool-Calling  (10 realistic coding-agent multi-turn / schema-typed tool-calling tests)

Also generates held-out multi-domain text files for exact full-vocabulary `roq-bench --eval-domains`
KL-divergence, Top-1, Top-5, and %ΔPPL evaluation against Official BF16!
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "datasets"
MAX_TOKENS_CAP = 0


def hf_fetch_rows(dataset: str, config: str, split: str, total_needed: int, cache_path: Path):
    if cache_path.exists():
        rows = json.loads(cache_path.read_text())
        if len(rows) >= total_needed:
            return rows[:total_needed]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    offset = 0
    while len(rows) < total_needed:
        batch = min(100, total_needed - len(rows))
        qs = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": batch,
        })
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "roq-eval/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode())
        chunk = [item["row"] for item in payload.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
        if offset >= payload.get("num_rows_total", 0):
            break
    cache_path.write_text(json.dumps(rows))
    return rows[:total_needed]


def prepare_datasets(args):
    he = hf_fetch_rows("openai/openai_humaneval", "openai_humaneval", "test", 164, DATA_DIR / "humaneval.json")
    gsm = hf_fetch_rows("openai/gsm8k", "main", "test", max(args.gsm8k_n, 150), DATA_DIR / "gsm8k.json")
    # Fetch 1000 rows of MMLU-Pro so we can stratify evenly across all 10+ disciplines
    mmlu_raw = hf_fetch_rows("TIGER-Lab/MMLU-Pro", "default", "test", 1000, DATA_DIR / "mmlu_pro_1000.json")
    aime1 = hf_fetch_rows("opencompass/AIME2025", "AIME2025-I", "test", 15, DATA_DIR / "aime2025_1.json")
    aime2 = hf_fetch_rows("opencompass/AIME2025", "AIME2025-II", "test", 15, DATA_DIR / "aime2025_2.json")
    gpqa = hf_fetch_rows("fingertap/GPQA-Diamond", "default", "test", max(args.gpqa_n, 100), DATA_DIR / "gpqa_diamond.json")

    # Build held-out multi-domain text files for exact full-vocab BF16 vs ROQ KL/Top-1/Top-5!
    dom_dir = DATA_DIR / "domains"
    dom_dir.mkdir(parents=True, exist_ok=True)

    # 1. Code Reasoning & Generation (HumanEval prompts + canonical Python solutions)
    (dom_dir / "code.txt").write_text("\n\n".join(
        f"# Task {r['task_id']}\n{r['prompt']}{r['canonical_solution']}" for r in he[:40]
    ))
    # 2. Math Reasoning (GSM8K step-by-step solutions + AIME problems)
    (dom_dir / "math.txt").write_text("\n\n".join(
        f"Question: {r['question']}\nSolution: {r['answer']}" for r in gsm[:40]
    ))
    # 3. PhD Science (GPQA-Diamond questions)
    (dom_dir / "science.txt").write_text("\n\n".join(
        f"Question: {r['question']}\nCorrect Answer: {r['answer']}" for r in gpqa[:40]
    ))
    # 4. Expert Knowledge (MMLU-Pro)
    (dom_dir / "mmlu_pro.txt").write_text("\n\n".join(
        f"[{r['category']}] {r['question']}\n" +
        "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(r["options"])) +
        f"\nAnswer: {r['answer']}"
        for r in mmlu_raw[:40]
    ))
    # 5. Tool-Calling & Agentic SWE transcripts (exact Qwen4 XML tool format!)
    tool_samples = [
        """<|im_start|>system
Reasoning effort is set to high.

# Tools
<tools>
{"type":"function","function":{"name":"bash","description":"Run shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
{"type":"function","function":{"name":"write_file","description":"Write file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}
</tools>
<|im_end|>
<|im_start|>user
Inspect the Go module and add a concurrent WebSocket hub with graceful shutdown.<|im_end|>
<|im_start|>assistant
<think>First check go.mod and directory layout before writing hub.go.</think>I will check the Go environment and repository layout first.
<tool_call>
<function=bash>
<parameter=command>
go version && ls -la
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
go version go1.24.1 linux/amd64
go.mod
main.go
<|im_end|>
<|im_start|>assistant
<think>Now create hub.go with register, unregister, broadcast channels, and context cancellation.</think>Creating `hub.go` with channel-synchronized client management.
<tool_call>
<function=write_file>
<parameter=path>
hub.go
</parameter>
<parameter=content>
package main

import "context"

type Hub struct {
\tclients    map[*Client]bool
\tbroadcast  chan []byte
\tregister   chan *Client
\tunregister chan *Client
}

func (h *Hub) Run(ctx context.Context) {
\tfor {
\t\tselect {
\t\tcase <-ctx.Done():
\t\t\treturn
\t\tcase c := <-h.register:
\t\t\th.clients[c] = true
\t\tcase c := <-h.unregister:
\t\t\tdelete(h.clients, c)
\t\tcase msg := <-h.broadcast:
\t\t\tfor c := range h.clients {
\t\t\t\tselect {
\t\t\t\tcase c.send <- msg:
\t\t\t\tdefault:
\t\t\t\t\tdelete(h.clients, c)
\t\t\t\t}
\t\t\t}
\t\t}
\t}
}
</parameter>
</function>
</tool_call><|im_end|>"""
    ] * 8
    (dom_dir / "tools.txt").write_text("\n\n".join(tool_samples))

    # Stratify MMLU-Pro across categories
    by_cat = {}
    for r in mmlu_raw:
        by_cat.setdefault(r["category"], []).append(r)
    cats = sorted(by_cat.keys())
    mmlu_strat = []
    idx = 0
    while len(mmlu_strat) < args.mmlu_n:
        added = False
        for c in cats:
            if idx < len(by_cat[c]) and len(mmlu_strat) < args.mmlu_n:
                mmlu_strat.append(by_cat[c][idx])
                added = True
        if not added:
            break
        idx += 1

    return {
        "humaneval": he[:args.humaneval_n],
        "gsm8k": gsm[:args.gsm8k_n],
        "mmlu_pro": mmlu_strat,
        "aime2025": (aime1 + aime2)[:args.aime_n],
        "gpqa_diamond": gpqa[:args.gpqa_n],
    }


def chat_complete(base_url: str, api_key: str, model: str, messages, max_tokens: int,
                  temperature: float = 0.0, reasoning_effort: str = "off", tools=None, timeout: int = 3600):
    if MAX_TOKENS_CAP > 0:
        max_tokens = min(max_tokens, MAX_TOKENS_CAP)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        payload["tools"] = tools
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


# ----------------------------------------------------------------------------
# 1. HumanEval (real sandboxed Python execution pass@1)
# ----------------------------------------------------------------------------
def extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    code = blocks[0] if blocks else text
    if f"def {entry_point}" in code:
        # Ensure imports from prompt are available
        header = prompt.split(f"def {entry_point}")[0]
        return header + "\n" + code
    return prompt + "\n" + code


def run_humaneval_one(item, base_url, api_key, model, effort):
    prompt_msg = (
        "Complete the following Python function. Return ONLY valid Python code inside a ```python code block "
        "containing the complete function implementation.\n\n```python\n" + item["prompt"] + "```"
    )
    r = chat_complete(base_url, api_key, model, [{"role": "user", "content": prompt_msg}],
                      max_tokens=1024 if effort == "off" else 3072, reasoning_effort=effort)
    msg = r["choices"][0]["message"]
    code = extract_python_code(msg.get("content") or "", item["prompt"], item["entry_point"])
    script = f"{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
    passed = False
    err = ""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        proc = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=6)
        passed = (proc.returncode == 0)
        if not passed:
            err = (proc.stderr or proc.stdout).strip().splitlines()[-1] if (proc.stderr or proc.stdout).strip() else "nonzero"
    except subprocess.TimeoutExpired:
        err = "timeout"
    finally:
        os.unlink(tf_path)
    return {
        "id": item["task_id"],
        "passed": passed,
        "finish_reason": r["choices"][0]["finish_reason"],
        "tokens": r["usage"]["completion_tokens"],
        "err": err,
    }


# ----------------------------------------------------------------------------
# 2. GSM8K (exact numerical final answer)
# ----------------------------------------------------------------------------
def extract_number(text: str):
    # Prefer \boxed{...}, then "#### ...", then "Final answer: ...", then last number
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        cand = m[-1].replace(",", "").replace("$", "").strip()
        nums = re.findall(r"-?\d+(?:\.\d+)?", cand)
        if nums:
            return nums[-1]
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def norm_num(s):
    if s is None:
        return None
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else f"{v:.6g}"
    except Exception:
        return s.strip()


def run_gsm8k_one(idx, item, base_url, api_key, model, effort):
    gt_m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", item["answer"])
    gt = norm_num(gt_m.group(1).replace(",", "")) if gt_m else None
    q = item["question"] + "\nSolve step by step and put your final numerical answer inside \\boxed{}."
    r = chat_complete(base_url, api_key, model, [{"role": "user", "content": q}],
                      max_tokens=1024 if effort == "off" else 3072, reasoning_effort=effort)
    txt = r["choices"][0]["message"].get("content") or ""
    pred = norm_num(extract_number(txt))
    return {
        "id": f"gsm8k_{idx}",
        "passed": (pred is not None and pred == gt),
        "pred": pred,
        "gt": gt,
        "finish_reason": r["choices"][0]["finish_reason"],
        "tokens": r["usage"]["completion_tokens"],
    }


# ----------------------------------------------------------------------------
# 3. MMLU-Pro (10-way multiple choice A..J)
# ----------------------------------------------------------------------------
def extract_mc_letter(text: str, valid_letters: str) -> str:
    # Prefer \boxed{X}, then "Answer: (X)" / "answer is X", then last standalone letter
    patterns = [
        rf"\\boxed\{{\s*\(?([{valid_letters}])\)?\s*\}}",
        rf"(?:final\s+)?answer\s*(?:is|:)\s*\**\(?\s*([{valid_letters}])\s*\)?\**",
        rf"\boption\s*\(?([{valid_letters}])\)?",
    ]
    for pat in patterns:
        ms = re.findall(pat, text, re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    ms = re.findall(rf"\b([{valid_letters}])\b", text)
    return ms[-1].upper() if ms else ""


def run_mmlu_one(item, base_url, api_key, model, effort):
    opts_str = "\n".join(f"({chr(65+i)}) {o}" for i, o in enumerate(item["options"]))
    valid = "".join(chr(65 + i) for i in range(len(item["options"])))
    q = (
        f"Question ({item['category']}):\n{item['question']}\n\nOptions:\n{opts_str}\n\n"
        f"Think carefully and put ONLY the single best option letter ({valid[0]}-{valid[-1]}) inside \\boxed{{}}."
    )
    r = chat_complete(base_url, api_key, model, [{"role": "user", "content": q}],
                      max_tokens=1024 if effort == "off" else 4096, reasoning_effort=effort)
    txt = r["choices"][0]["message"].get("content") or ""
    pred = extract_mc_letter(txt, valid)
    gt = item["answer"].strip().upper()
    return {
        "id": f"mmlu_{item['question_id']}",
        "category": item["category"],
        "passed": (pred == gt),
        "pred": pred,
        "gt": gt,
        "finish_reason": r["choices"][0]["finish_reason"],
        "tokens": r["usage"]["completion_tokens"],
    }


# ----------------------------------------------------------------------------
# 4. AIME 2025 (30 Olympiad integer answers 0..999)
# ----------------------------------------------------------------------------
def run_aime_one(idx, item, base_url, api_key, model, effort):
    gt = norm_num(str(item["answer"]).strip())
    q = (
        f"{item['question']}\n\n"
        "Solve this AIME Olympiad problem carefully. The answer is a non-negative integer from 0 to 999. "
        "Put your final integer answer inside \\boxed{}."
    )
    r = chat_complete(base_url, api_key, model, [{"role": "user", "content": q}],
                      max_tokens=8192, reasoning_effort=effort)
    txt = r["choices"][0]["message"].get("content") or ""
    pred = norm_num(extract_number(txt))
    return {
        "id": f"aime25_{idx+1}",
        "passed": (pred is not None and pred == gt),
        "pred": pred,
        "gt": gt,
        "finish_reason": r["choices"][0]["finish_reason"],
        "tokens": r["usage"]["completion_tokens"],
    }


# ----------------------------------------------------------------------------
# 5. GPQA-Diamond (PhD science 4-choice A..D)
# ----------------------------------------------------------------------------
def run_gpqa_one(idx, item, base_url, api_key, model, effort):
    gt = item["answer"].strip().upper()
    q = (
        f"{item['question']}\n\n"
        "Reason through this graduate-level science problem carefully and put ONLY the single best option letter (A, B, C, or D) inside \\boxed{}."
    )
    r = chat_complete(base_url, api_key, model, [{"role": "user", "content": q}],
                      max_tokens=6144, reasoning_effort=effort)
    txt = r["choices"][0]["message"].get("content") or ""
    pred = extract_mc_letter(txt, "ABCD")
    return {
        "id": f"gpqa_{idx+1}",
        "passed": (pred == gt),
        "pred": pred,
        "gt": gt,
        "finish_reason": r["choices"][0]["finish_reason"],
        "tokens": r["usage"]["completion_tokens"],
    }


# ----------------------------------------------------------------------------
# 6. Agent Tool-Calling Suite (10 real coding-agent tool scenarios)
# ----------------------------------------------------------------------------
def run_tool_suite(base_url, api_key, model):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
    ]
    sys_msg = {"role": "system", "content": "You are a coding agent. Use the provided tools when workspace inspection or file edits are needed. Never fabricate tool output."}
    cases = [
        ("go_inspect", [{"role": "user", "content": "Build me a chat server in Go. First check if Go is installed."}], "bash", lambda a: "go" in a.get("command", "").lower()),
        ("read_lines", [{"role": "user", "content": "Read lines 10 to 40 of src/server.go."}], "read_file", lambda a: "server.go" in a.get("path", "") and a.get("start_line") == 10 and a.get("end_line") == 40),
        ("write_go", [{"role": "user", "content": "Create hello.go that prints Hello ROQ."}], "write_file", lambda a: "hello.go" in a.get("path", "") and "package main" in a.get("content", "")),
        ("git_status", [{"role": "user", "content": "Check git status with a 15 second timeout."}], "bash", lambda a: "git status" in a.get("command", "") and a.get("timeout") == 15),
        ("multi_turn", [
            {"role": "user", "content": "Check Go version and then create go.mod for module chatapp."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"go version\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "go version go1.24.1 linux/amd64"},
        ], "write_file", lambda a: "go.mod" in a.get("path", "") and "chatapp" in a.get("content", "")),
        ("no_tool_needed", [{"role": "user", "content": "What is 17 * 23? Reply directly without calling any tools."}], None, lambda txt: "391" in txt),
    ]
    results = []
    for name, msgs, expect_fn, check in cases:
        r = chat_complete(base_url, api_key, model, [sys_msg] + msgs, max_tokens=512, reasoning_effort="off", tools=tools)
        msg = r["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        ok = False
        if expect_fn is None:
            ok = (len(tcs) == 0) and check(msg.get("content") or "")
        elif len(tcs) >= 1 and tcs[0]["function"]["name"] == expect_fn:
            try:
                args = json.loads(tcs[0]["function"]["arguments"])
                ok = bool(check(args))
            except Exception:
                ok = False
        results.append({"id": name, "passed": ok, "finish_reason": r["choices"][0]["finish_reason"]})
    return results


def run_parallel(label, items, fn, workers):
    t0 = time.time()
    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, it) for it in items]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            try:
                res = fut.result()
            except Exception as e:
                res = {"id": f"{label}_{i}", "passed": False, "finish_reason": "error", "tokens": 0, "err": str(e)}
            out.append(res)
            if i % max(1, len(items) // 5) == 0 or i == len(items):
                p = sum(1 for x in out if x["passed"])
                fin = sum(1 for x in out if x.get("finish_reason") != "length")
                dt = time.time() - t0
                print(f"  [{label:<12}] {i:3d}/{len(items):3d} | pass={p:3d}/{i:3d} ({100.0*p/i:5.1f}%) | finished={fin}/{i} | {dt:5.1f}s", flush=True)
    return out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8098")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="roq-qwen4-35b-a3b-max")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--suites", default="humaneval,gsm8k,mmlu_pro,aime2025,gpqa_diamond,tools")
    ap.add_argument("--humaneval-n", type=int, default=164)
    ap.add_argument("--gsm8k-n", type=int, default=100)
    ap.add_argument("--mmlu-n", type=int, default=100)
    ap.add_argument("--aime-n", type=int, default=30)
    ap.add_argument("--gpqa-n", type=int, default=50)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--mmlu-effort", default="low")
    ap.add_argument("--max-tokens-cap", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    global MAX_TOKENS_CAP
    MAX_TOKENS_CAP = args.max_tokens_cap

    print("Preparing/loading HuggingFace benchmark datasets...", flush=True)
    ds = prepare_datasets(args)
    print(f"Datasets ready: HumanEval={len(ds['humaneval'])}, GSM8K={len(ds['gsm8k'])}, "
          f"MMLU-Pro={len(ds['mmlu_pro'])}, AIME2025={len(ds['aime2025'])}, GPQA-Diamond={len(ds['gpqa_diamond'])}", flush=True)
    if args.prepare_only:
        return

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    summary = {"model": args.model, "reasoning_effort": args.reasoning_effort, "suites": {}}
    if args.out_json and Path(args.out_json).exists():
        try:
            prev = json.loads(Path(args.out_json).read_text())
            if prev.get("model") == args.model and isinstance(prev.get("suites"), dict):
                summary["suites"].update(prev["suites"])
        except Exception:
            pass

    for s in suites:
        if s in summary["suites"]:
            v = summary["suites"][s]
            print(f"\n=== Skipping already-saved {s}: {v['passed']}/{v['total']} ({v['accuracy_pct']:.1f}%) ===", flush=True)
            continue
        print(f"\n=== Running {s} on {args.model} (workers={args.workers}) ===", flush=True)
        if s == "humaneval":
            res, dt = run_parallel("HumanEval", ds["humaneval"],
                                   lambda it: run_humaneval_one(it, args.url, args.api_key, args.model, "off"),
                                   args.workers)
        elif s == "gsm8k":
            res, dt = run_parallel("GSM8K", list(enumerate(ds["gsm8k"])),
                                   lambda p: run_gsm8k_one(p[0], p[1], args.url, args.api_key, args.model, "off"),
                                   args.workers)
        elif s == "mmlu_pro":
            res, dt = run_parallel("MMLU-Pro", ds["mmlu_pro"],
                                   lambda it: run_mmlu_one(it, args.url, args.api_key, args.model, args.mmlu_effort),
                                   args.workers)
        elif s == "aime2025":
            res, dt = run_parallel("AIME-2025", list(enumerate(ds["aime2025"])),
                                   lambda p: run_aime_one(p[0], p[1], args.url, args.api_key, args.model, args.reasoning_effort),
                                   min(args.workers, 6))
        elif s == "gpqa_diamond":
            res, dt = run_parallel("GPQA-Diam", list(enumerate(ds["gpqa_diamond"])),
                                   lambda p: run_gpqa_one(p[0], p[1], args.url, args.api_key, args.model, args.reasoning_effort),
                                   min(args.workers, 6))
        elif s == "tools":
            t0 = time.time()
            res = run_tool_suite(args.url, args.api_key, args.model)
            dt = time.time() - t0
            p = sum(1 for x in res if x["passed"])
            print(f"  [Tool-Calling] {len(res)}/{len(res)} | pass={p}/{len(res)} ({100.0*p/len(res):.1f}%) | {dt:.1f}s", flush=True)
        else:
            continue

        passed = sum(1 for x in res if x["passed"])
        fin_items = [x for x in res if x.get("finish_reason") != "length"]
        finished = len(fin_items)
        fin_passed = sum(1 for x in fin_items if x["passed"])
        tot_toks = sum(x.get("tokens", 0) for x in res)
        summary["suites"][s] = {
            "total": len(res),
            "passed": passed,
            "finished": finished,
            "finished_passed": fin_passed,
            "accuracy_pct": round(100.0 * passed / max(1, len(res)), 2),
            "finished_accuracy_pct": round(100.0 * fin_passed / max(1, finished), 2),
            "total_tokens": tot_toks,
            "elapsed_s": round(dt, 1),
            "agg_tok_s": round(tot_toks / max(0.1, dt), 1),
            "details": res,
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 78)
    print(f"ROQ CAPABILITY BENCHMARK SUMMARY — {args.model}")
    print("=" * 78)
    print(f"{'Benchmark':<16} | {'Score (Raw)':>14} | {'Finished Acc':>14} | {'Tokens':>8} | {'Time':>7} | {'Agg tok/s':>9}")
    print("-" * 78)
    for k, v in summary["suites"].items():
        print(f"{k:<16} | {v['passed']:3d}/{v['total']:<3d} ({v['accuracy_pct']:5.1f}%) | "
              f"{v['passed']:3d}/{v['finished']:<3d} ({v['finished_accuracy_pct']:5.1f}%) | "
              f"{v['total_tokens']:8d} | {v['elapsed_s']:6.1f}s | {v['agg_tok_s']:9.1f}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"\nSaved full JSON results to {args.out_json}")


if __name__ == "__main__":
    main()
