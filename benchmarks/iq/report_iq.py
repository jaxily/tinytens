#!/usr/bin/env python3
import json, os, sys, shutil

HERE=os.path.dirname(os.path.abspath(__file__))
run,repo=sys.argv[1:3]
dst=os.path.join(repo,"benchmarks","iq")
rd=os.path.join(dst,"r5_cal")
os.makedirs(rd,exist_ok=True)
for fn in ["run_iq.py","supervise_iq.py","score_iq.py","report_iq.py","items.jsonl","manifest.json","limit_compile.c"]:
    src=os.path.join(HERE,fn);target=os.path.join(dst,fn)
    if os.path.abspath(src)!=os.path.abspath(target):shutil.copy(src,target)
if os.path.abspath(HERE)!=os.path.abspath(dst):
 shutil.copytree(os.path.join(HERE,"instruction_following_eval"),os.path.join(dst,"instruction_following_eval"),
                 ignore=shutil.ignore_patterns("__pycache__"),dirs_exist_ok=True)
for fn in ["outputs.jsonl","scores.jsonl","summary.json","plan.json","run.json","monitor.json"]:
 p=os.path.join(run,fn);q=os.path.join(rd,fn)
 if os.path.exists(p) and os.path.abspath(p)!=os.path.abspath(q):shutil.copy(p,q)

summary=json.load(open(os.path.join(rd,"summary.json")))
meta=json.load(open(os.path.join(rd,"run.json")))
plan=json.load(open(os.path.join(rd,"plan.json")))
manifest=json.load(open(os.path.join(dst,"manifest.json")))
names={"humaneval":"HumanEval","ifeval":"IFEval","gsm8k":"GSM8K","mmlu_pro":"MMLU-Pro","math":"MATH-500"}
ref={"humaneval":88.4,"ifeval":92.1,"gsm8k":None,"mmlu_pro":68.9,"math":77.0}
order=manifest["order"]
def pct(x):return "—" if x is None else f"{100*x:.1f}%"
def ci(x):return "—" if x[0] is None else f"{100*x[0]:.1f}–{100*x[1]:.1f}%"
L=[]
a=L.append
a("# Standard benchmarks: Llama-3.3-70B-Instruct on TinyTens\n")
a(f"Real 80-layer **r5_cal (3.30 bpw)** model on **Tenstorrent P150a Card 1**. Status at this checkpoint: **{meta['status']}**; updated {meta['updated_at']} (Pacific time). Incomplete rows are interim results.\n")
a("Reference scores were verified against [Meta's Llama-3.3-70B-Instruct model card on Hugging Face](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct). Meta does not list GSM8K in its English benchmark table.\n")
a("## Scores\n")
a("| Benchmark | Answered / planned | Correct | Local accuracy | 95% Wilson CI | Meta BF16 | Truncated | Local decode tok/s |")
a("|---|---:|---:|---:|---:|---:|---:|---:|")
for b in order:
 s=summary[b]
 speed="—" if s["decode_tokens_per_second"] is None else f"{s['decode_tokens_per_second']:.2f}"
 m="Not listed" if ref[b] is None else f"{ref[b]:.1f}%"
 state="" if s["complete"] else " (incomplete)" if s["n"] else " (not started)"
 a(f"| {names[b]}{state} | {s['n']}/{s['planned']} | {s['correct'] if s['n'] else '—'} | {pct(s['accuracy'])} | {ci(s['wilson95'])} | {m} | {s['truncated']} | {speed} |")
a("\n![Local benchmark scores compared with Meta BF16](../../assets/chart-iq-r5cal.png)\n")
a("## Scheduling and runtime\n")
a("Order: HumanEval → IFEval → GSM8K → MMLU-Pro → MATH-500. The budget ends at approximately 7:00 AM PT on December 30, 2026. Initial sizes: 164, 250, 300, 300 and 200.\n")
if plan["changes"]:
 if any(len(plan["active"][b])!=manifest["benchmarks"][b]["count"] for b in order):
  a("Subsets differ from initial sizes following throughput-based scheduling:\n")
 else:
  a("An initial throughput-based reduction was reversed after revising the scheduler; all original items are currently active.\n")
 for b in order:
  ini=manifest["benchmarks"][b]["count"];cur=len(plan["active"][b])
  if ini!=cur:a(f"- {names[b]}: {ini} → {cur}.")
 a("\nThe full history is in [r5_cal/plan.json](r5_cal/plan.json).\n")
else:a("No subsets have been reduced.\n")
a(f"Total answer time so far: {sum(summary[b]['seconds'] for b in order)/3600:.2f} hours, excluding loading. Every answer is saved immediately; restarting skips saved answers.\n")
for i,se in enumerate(meta["sessions"],1):
 parts=[f"Session {i}: {se['started_at']} to {se.get('ended_at','ongoing')}"]
 if "load_and_warmup_seconds" in se:parts.append(f"loading {se['load_and_warmup_seconds']:.1f} s")
 if "dram_bytes" in se:parts.append(f"device memory {se['dram_bytes']/2**30:.2f} GiB")
 parts.append(f"peak host RSS {se.get('peak_host_rss_bytes',0)/2**30:.2f} GiB")
 parts.append(f"thermal trips {se['thermal_before']['tenstorrent!1']} → {se.get('thermal_after',{'tenstorrent!1':'ongoing'})['tenstorrent!1']}")
 a("- "+"; ".join(parts)+".")
a("\nTruncated answers remain in the denominator and are scored on the generated text.\n")
if meta.get("deepseek_detected_at"):
 a(f"DeepSeek-R1-Distill-Llama-70B packing completed; detected at {meta['deepseek_detected_at']}. This evaluation paused at an item boundary. DeepSeek was not evaluated here.\n")
sys.path.insert(0,HERE)
from score_iq import wilson
if summary["ifeval"]["n"]:
 f=summary["ifeval"];v=f["ifeval"]
 a("## IFEval details\n\n| Metric | Passed | Rate | 95% Wilson CI |\n|---|---:|---:|---:|")
 for n,(k,t) in [("Strict prompt",(f["correct"],f["n"])),("Loose prompt",v["loose_prompt"]),("Strict instruction",v["strict_instruction"]),("Loose instruction",v["loose_instruction"])]:
  a(f"| {n} | {k}/{t} | {pct(k/t)} | {ci(wilson(k,t))} |")
 a("")
if summary["mmlu_pro"]["n"]:
 m=summary["mmlu_pro"]
 a(f"## MMLU-Pro details\n\nMacro-average across evaluated categories: **{pct(m['macro_accuracy'])}**.\n")
 a("| Category | Correct | Total |\n|---|---:|---:|")
 for c,(k,n) in m["categories"].items():a(f"| {c} | {k} | {n} |")
 a("")
a("## Methodology\n")
a(f"- Fixed seed: **{manifest['seed']}**. Dataset revisions, file hashes and exact IDs: [manifest.json](manifest.json). Frozen prompts and reference data: [items.jsonl](items.jsonl). Active subsets after any time-based reduction: [r5_cal/plan.json](r5_cal/plan.json).")
a("- MMLU-Pro is balanced across 14 categories and interleaved, keeping shortened prefixes balanced.")
a("- Each item uses an independent chat with the model's own chat template. Greedy decoding, up to 1,024 new tokens, 2,048-token context. Every selected prompt fits.")
a("- **HumanEval:** pass@1. Extracted code runs against official tests in a Linux bubblewrap sandbox without network access and with a 10-second timeout.")
a("- **IFEval:** official [Google IFEval checks](https://github.com/google-research/google-research/tree/master/instruction_following_eval). Main score is strict prompt-level accuracy.")
a("- **GSM8K:** numeric equality of the final answer, preferring the requested final-answer line and otherwise using the last number.")
a("- **MMLU-Pro:** zero-shot chain of thought followed by extraction of the final answer letter. Meta reports **5-shot** macro-average accuracy.")
a("- **MATH-500:** extracts the last complete boxed answer; compares normalized LaTeX and then mathematical equivalence using Math-Verify. Meta reports MATH with a sympy intersection score and does not specify that it used MATH-500.")
a("- Confidence intervals capture sampling uncertainty only. Prompting, subsets and grading differ from Meta's evaluation, so these results are indicative rather than a controlled measurement of compression loss.")
a("- Runtime limits: nice 10, two OpenMP/PyTorch threads, maximum two concurrent build processes.\n")
a("## Files and reproduction\n")
a("- [r5_cal/outputs.jsonl](r5_cal/outputs.jsonl): raw answers and timings.")
a("- [r5_cal/scores.jsonl](r5_cal/scores.jsonl), [r5_cal/summary.json](r5_cal/summary.json): grades and aggregates.")
a("- [r5_cal/run.json](r5_cal/run.json): sessions and resource usage.\n")
a("Copy §run_iq.py§, §supervise_iq.py§, §items.jsonl§, §manifest.json§ and §limit_compile.c§ into §~/tinytens/out/iq-eval/§ on the test machine. Repeating a command resumes that model's saved progress. Pass §--plan-file /absolute/path/to/plan.json§ to reuse the same active subsets for another model.\n")
tick=chr(96)*3
a(tick+"bash\ncd ~/tinytens/out/iq-eval\ngcc -shared -fPIC -o limit_compile.so limit_compile.c -ldl -pthread\n/home/jake/tt-metal/python_env/bin/python supervise_iq.py r5\n# For another model:\n# /home/jake/tt-metal/python_env/bin/python supervise_iq.py r6 --plan-file /home/jake/tinytens/out/iq-eval/r5/plan.json --no-shrink --deadline 2099-01-01T00:00:00-08:00\n# Create r5/PAUSE to stop at an item boundary; remove it before resuming.\n"+tick+"\n")
a("Score on Linux with bubblewrap installed, from the repository root:\n")
a(tick+"bash\npython3 -m pip install numpy sympy math-verify nltk langdetect immutabledict absl-py\npython3 -m nltk.downloader punkt punkt_tab\npython3 benchmarks/iq/score_iq.py benchmarks/iq/r5_cal\n"+tick+"\n")
a("Official IFEval code is vendored unchanged; see [license](instruction_following_eval/LICENSE) and [upstream revision](instruction_following_eval/UPSTREAM_COMMIT).\n")
open(os.path.join(dst,"RESULTS.md"),"w").write("\n".join(L).replace("§",chr(96)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
fig,ax=plt.subplots(figsize=(10,4.8))
x=np.arange(len(order));w=.36
local=[100*(summary[b]["accuracy"] or 0) for b in order]
lo=[100*((summary[b]["accuracy"] or 0)-(summary[b]["wilson95"][0] or 0)) for b in order]
hi=[100*((summary[b]["wilson95"][1] or 0)-(summary[b]["accuracy"] or 0)) for b in order]
ax.bar(x-w/2,local,w,color="#0e7490",label="TinyTens r5_cal, 3.30 bpw",yerr=[lo,hi],capsize=4)
ax.bar([i+w/2 for i,b in enumerate(order) if ref[b] is not None],[ref[b] for b in order if ref[b] is not None],w,color="#94a3b8",label="Meta published BF16")
for i,b in enumerate(order):
 s=summary[b]
 if s["n"]:ax.text(i-w/2,100*s["wilson95"][1]+1.5,f"{local[i]:.1f}",ha="center",fontsize=9)
 else:ax.text(i-w/2,2,"pending",ha="center",fontsize=8,rotation=90)
 if ref[b] is not None:ax.text(i+w/2,ref[b]+1.5,f"{ref[b]:.1f}",ha="center",fontsize=9)
 else:ax.text(i+w/2,2,"not listed",ha="center",fontsize=8,rotation=90)
ax.set_xticks(x,[f"{names[b]}\nn={summary[b]['n']}/{summary[b]['planned']}" for b in order])
ax.set_ylim(0,108);ax.set_ylabel("Accuracy (%)")
ax.set_title("Llama-3.3-70B-Instruct: TinyTens on Card 1 vs. Meta BF16\nLocal error bars: 95% Wilson confidence intervals",fontsize=12)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=2,frameon=False)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(repo,"assets","chart-iq-r5cal.png"),dpi=160,bbox_inches="tight")

p=os.path.join(repo,"README.md")
readme="\n".join(l for l in open(p).read().split("\n") if "<!-- iq-benchmark-link -->" not in l)
link="**Standard benchmarks:** [70B HumanEval, IFEval, GSM8K, MMLU-Pro and MATH-500 results](benchmarks/iq/RESULTS.md), compared with Meta's published Llama-3.3-70B-Instruct scores. <!-- iq-benchmark-link -->"
assert "## Why TinyTens?" in readme
open(p,"w").write(readme.replace("## Why TinyTens?",link+"\n\n## Why TinyTens?",1))
