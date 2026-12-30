#!/usr/bin/env python3
"""Score saved TinyTens benchmark outputs without using an accelerator."""
import argparse, ast, json, math, os, re, subprocess, sys, tempfile, random
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

HERE=os.path.dirname(os.path.abspath(__file__))
ORDER=["humaneval","ifeval","gsm8k","mmlu_pro","math"]

def jsonl(path):
    if not os.path.exists(path): return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def read_checkpoint(path):
    # A concurrently written final line may be incomplete.
    if not os.path.exists(path): return []
    rows=[]
    with open(path) as f:
        for line in f:
            if not line.strip(): continue
            try: rows.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"): raise
    return rows

def code_blocks(text):
    tick=chr(96)*3
    pat=re.compile(tick+r"([^\n]*)\n(.*?)(?:"+tick+r"|\Z)",re.S)
    return [(m.group(1).strip().lower(),m.group(2)) for m in pat.finditer(text)]

def defines(code,name):
    return re.search(r"(?m)^\s*(?:async\s+)?def\s+"+re.escape(name)+r"\s*\(",code) is not None

def human_program(ref,text):
    blocks=code_blocks(text)
    py=[b for lang,b in blocks if lang in ("python","py","python3","")]
    selected=[b for b in py if defines(b,ref["entry_point"])]
    if selected:
        idx=py.index(selected[-1])
        code="\n".join(py[:idx+1]) if idx>0 and all(
            all(not l.strip() or l.lstrip().startswith(("import ","from ")) for l in p.splitlines())
            for p in py[:idx]) else selected[-1]
        return ref["prompt"]+"\n\n"+code
    if py:
        code=py[0]
        return ref["prompt"]+code if code[:1] in (" ","\t") else ref["prompt"]+"\n"+code
    if defines(text,ref["entry_point"]):
        return ref["prompt"]+"\n\n"+text
    return ref["prompt"]+text

def sandbox(program,timeout=10):
    # Linux bubblewrap: no network, isolated PID namespace, read-only system files.
    # Keep the official tests and completion marker inaccessible to accidental early exits.
    prefix=nonce=None
    import secrets
    nonce="TINYTENS_PASS_"+secrets.token_hex(16)
    wrapper=(
        "import os,resource,sys,json\n"
        "resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))\n"
        "resource.setrlimit(resource.RLIMIT_CPU,(8,8))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))\n"
        "resource.setrlimit(resource.RLIMIT_NPROC,(32,32))\n"
        "data=json.loads(sys.stdin.read())\n"
        "sys.stdin=open('/dev/null')\n"
        "sys.path.insert(0,'/tmp')\n"
        "control=os.dup(1)\n"
        "os.set_inheritable(control,False)\n"
        "null=os.open('/dev/null',os.O_WRONLY)\n"
        "os.dup2(null,1)\n"
        "os.close(null)\n"
        "g={'__name__':'__main__'}\n"
        "exec(compile(data['program'],'<program>','exec'),g)\n"
        "os.write(control,(data['nonce']+'\\n').encode())\n"
    )
    cmd=["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv",
         "--ro-bind","/usr","/usr","--ro-bind","/bin","/bin",
         "--ro-bind","/lib","/lib","--ro-bind-try","/lib64","/lib64",
         "--proc","/proc","--dev","/dev","--tmpfs","/tmp","--chdir","/tmp",
         "--setenv","PATH","/usr/bin:/bin","--setenv","HOME","/tmp",
         "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","OMP_NUM_THREADS","1",
         "/usr/bin/python3","-c",wrapper]
    try:
        p=subprocess.run(cmd,input=json.dumps(dict(program=program,nonce=nonce)),
                         text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(correct=False,error="timeout")
    ok=p.returncode==0 and p.stdout.strip()==nonce
    err=p.stderr.strip().splitlines()
    return dict(correct=ok,error=None if ok else (err[-1][:500] if err else f"exit {p.returncode}"))

NUM=r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+"

def number(s):
    s=s.replace("−","-").replace(",","")
    try:
        d=Decimal(s)
        return d if d.is_finite() else None
    except (InvalidOperation,ValueError):
        return None

def extract_gsm(text):
    final=list(re.finditer(r"final\s+answer\s*[:=\-]\s*(.*)",text,re.I))
    if final:
        tail=final[-1].group(1)
        boxed=last_boxed(tail)
        if boxed is not None: tail=boxed
        m=re.search(NUM,tail)
        if m:return m.group(0),"final_answer"
    b=last_boxed(text)
    if b is not None:
        m=re.fullmatch(r"\s*[$]?\s*("+NUM+r")\s*",b)
        if m:return m.group(1),"boxed"
    nums=list(re.finditer(NUM,text))
    if nums:return nums[-1].group(0),"last_number"
    return None,None

def last_boxed(text):
    matches=list(re.finditer(r"\\(?:boxed|fbox)\s*\{",text))
    for m in reversed(matches):
        depth=1;i=m.end()
        while i<len(text) and depth:
            if text[i]=="\\" and i+1<len(text):
                i+=2;continue
            if text[i]=="{":depth+=1
            elif text[i]=="}":depth-=1
            i+=1
        if depth==0:return text[m.end():i-1].strip()
    return None

def norm_math(s):
    if s is None:return None
    s=str(s).strip().strip("$").strip()
    for a,b in [("\\left",""),("\\right",""),("\\dfrac","\\frac"),("\\tfrac","\\frac"),
                ("\\displaystyle",""),("\\!",""),("\\,",""),("\\;",""),
                ("\\ "," ")]:
        s=s.replace(a,b)
    s=re.sub(r"\\(?:text|mathrm|textbf|mbox)\s*\{([^{}]*)\}",r"\1",s)
    s=re.sub(r"\\frac\s*(\d)\s*(\d)",r"\\frac{\1}{\2}",s)
    s=re.sub(r"\\frac\s*(\d)\s*\{",r"\\frac{\1}{",s)
    s=re.sub(r"\\frac\s*\{([^{}]+)\}\s*(\d)",r"\\frac{\1}{\2}",s)
    s=re.sub(r"\\sqrt\s*(\d)",r"\\sqrt{\1}",s)
    s=s.replace("\\%","%").replace("^{\\circ}","").replace("^\\circ","")
    s=re.sub(r"\s+","",s)
    s=s.rstrip(".")
    s=re.sub(r"(?<![\d.])0+(\d)",lambda m:m.group(0),s)
    return s

def math_equal(pred,gold):
    if pred is None:return False,"missing"
    if norm_math(pred)==norm_math(gold):return True,"normalized"
    a,b=number(norm_math(pred)),number(norm_math(gold))
    if a is not None and b is not None:
        return a==b,"numeric"
    try:
        from math_verify import parse,verify
        def parsed(s):
            return parse("$"+s+"$",parsing_timeout=3)
        g=parsed(gold);p=parsed(pred)
        if g and p and verify(g,p,timeout_seconds=3):
            return True,"equivalent"
    except Exception:
        pass
    return False,"different"

def extract_letter(text,n):
    valid=chr(65+n-1)
    patterns=[
        r"(?:the\s+)?(?:final\s+|correct\s+)?answer\s*(?:is|:)\s*[:*]*\s*[\(\[]?\s*\**([A-J])\b",
        r"\\boxed\s*\{\s*(?:\\text\s*\{\s*)?\(?([A-J])\)?\s*\}",
        r"(?:final\s+answer|answer)\s*[:\-]\s*\**([A-J])\b",
    ]
    found=[]
    for p in patterns:
        for m in re.finditer(p,text,re.I):
            letter=m.group(1).upper()
            if "A"<=letter<=valid:found.append((m.start(),letter))
    if found:return max(found)[1]
    m=re.fullmatch(r"\s*[\*(\[]*([A-J])[\*.)\]]*\s*",text)
    if m and m.group(1)<=valid:return m.group(1)
    return None

def wilson(k,n):
    if not n:return [None,None]
    z=1.959963984540054
    p=k/n;d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,c-h),min(1,c+h)]

class IFEval:
    def __init__(self):
        sys.path.insert(0,HERE)
        import nltk
        if os.environ.get("NLTK_DATA"):
            nltk.data.path.insert(0,os.environ["NLTK_DATA"])
        from instruction_following_eval import evaluation_lib
        self.lib=evaluation_lib

    def grade(self,item,text):
        import random,langdetect
        random.seed(0)
        langdetect.DetectorFactory.seed=0
        inp=self.lib.InputExample(**item["reference"])
        mapping={inp.prompt:text}
        strict=self.lib.test_instruction_following_strict(inp,mapping)
        loose=self.lib.test_instruction_following_loose(inp,mapping)
        return dict(correct=bool(strict.follow_all_instructions),
                    strict=[bool(x) for x in strict.follow_instruction_list],
                    loose=[bool(x) for x in loose.follow_instruction_list],
                    loose_correct=bool(loose.follow_all_instructions))

def grade(item,output,ifeval=None):
    b=item["benchmark"];r=item["reference"]
    if b=="humaneval":
        p=human_program(r,output)
        p+="\n\n"+r["test"]+"\n\ncheck("+r["entry_point"]+")\n"
        return sandbox(p)
    if b=="gsm8k":
        pred,method=extract_gsm(output)
        return dict(correct=pred is not None and number(pred)==number(r["answer"]),
                    predicted=pred,expected=r["answer"],extraction=method)
    if b=="math":
        pred=last_boxed(output)
        ok,method=math_equal(pred,r["answer"])
        return dict(correct=bool(ok),predicted=pred,expected=r["answer"],method=method)
    if b=="mmlu_pro":
        pred=extract_letter(output,r["n_options"])
        return dict(correct=pred==r["answer"],predicted=pred,expected=r["answer"],category=r["category"])
    if b=="ifeval":
        return ifeval.grade(item,output)
    raise ValueError(b)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run_dir")
    a=ap.parse_args()
    items={(x["benchmark"],str(x["id"])):x for x in jsonl(os.path.join(HERE,"items.jsonl"))}
    outputs=read_checkpoint(os.path.join(a.run_dir,"outputs.jsonl"))
    score_path=os.path.join(a.run_dir,"scores.jsonl")
    cached={(x["benchmark"],str(x["id"])):x for x in read_checkpoint(score_path)}
    ife=None;scores=[]
    for o in outputs:
        k=(o["benchmark"],str(o["id"]))
        if k in cached:
            scores.append(cached[k]);continue
        if k[0]=="ifeval" and ife is None:ife=IFEval()
        g=grade(items[k],o["output"],ife)
        scores.append(dict(benchmark=k[0],id=o["id"],**g))
    with open(score_path+".tmp","w") as f:
        for x in scores:f.write(json.dumps(x,ensure_ascii=False)+"\n")
    os.replace(score_path+".tmp",score_path)

    plan=json.load(open(os.path.join(a.run_dir,"plan.json")))
    manifest=json.load(open(os.path.join(HERE,"manifest.json")))
    summary={}
    for b in ORDER:
        ss=[x for x in scores if x["benchmark"]==b]
        oo=[x for x in outputs if x["benchmark"]==b]
        n=len(ss);k=sum(bool(x["correct"]) for x in ss)
        steps=sum(x["decode_steps"] for x in oo)
        ds=sum(x["decode_seconds"] for x in oo)
        s=dict(n=n,correct=k,accuracy=k/n if n else None,wilson95=wilson(k,n),
               planned=len(plan["active"][b]),initial=manifest["benchmarks"][b]["count"],
               complete=n==len(plan["active"][b]),
               truncated=sum(x["finish_reason"]=="length" for x in oo),
               seconds=sum(x["time_to_answer_seconds"] for x in oo),
               output_tokens=sum(x["output_tokens"] for x in oo),
               decode_tokens_per_second=steps/ds if ds else None)
        if b=="ifeval" and n:
            st=[v for x in ss for v in x["strict"]]
            lo=[v for x in ss for v in x["loose"]]
            lc=sum(x["loose_correct"] for x in ss)
            s["ifeval"]=dict(strict_instruction=[sum(st),len(st)],loose_prompt=[lc,n],
                              loose_instruction=[sum(lo),len(lo)])
        if b=="mmlu_pro" and n:
            cats=defaultdict(list)
            for x in ss:cats[x["category"]].append(bool(x["correct"]))
            s["categories"]={c:[sum(v),len(v)] for c,v in sorted(cats.items())}
            s["macro_accuracy"]=sum(sum(v)/len(v) for v in cats.values())/len(cats)
        summary[b]=s
    with open(os.path.join(a.run_dir,"summary.json"),"w") as f:
        json.dump(summary,f,indent=2);f.write("\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
