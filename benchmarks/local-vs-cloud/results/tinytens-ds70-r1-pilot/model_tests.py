import json, re, subprocess, sys, tempfile, os
from evaluate import blocks

def run(name, text):
    code = blocks(text)
    impl = None
    tests = []
    import ast
    for lang, b in code:
        try:
            tree = ast.parse(b)
        except SyntaxError:
            continue
        if any(isinstance(n, ast.FunctionDef) and n.name == name for n in tree.body) and impl is None:
            imports = []
            for _, bb in code:
                try:
                    tt = ast.parse(bb)
                except SyntaxError:
                    continue
                for n in tt.body:
                    if isinstance(n, (ast.Import, ast.ImportFrom)):
                        mod = getattr(n, "module", None) or ",".join(a.name for a in n.names)
                        if mod.split(".")[0] in ("collections", "math", "typing", "numbers", "functools", "itertools", "copy"):
                            imports.append(ast.unparse(n))
            defs = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Assign,ast.AnnAssign,ast.Import,ast.ImportFrom)) or
                    (isinstance(n, ast.ClassDef) and not any("Test" in ast.unparse(x) for x in n.bases))]
            impl = "\n".join(imports) + "\n" + "\n".join(ast.unparse(n) for n in defs)
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and any("Test" in ast.unparse(x) for x in n.bases):
                tests.append(ast.unparse(n))
            elif isinstance(n, ast.Assert):
                tests.append(ast.unparse(n))
    if not impl:
        return {"error":"implementation missing"}
    script = impl + "\nimport unittest, json\n" + "\n".join(
        t for t in tests if not t.startswith("assert")
    ) + "\n"
    # Execute top-level assertion statements inside a dedicated test.
    assertions = [t for t in tests if t.startswith("assert")]
    if assertions:
        script += "class AssertionChecks(unittest.TestCase):\n    def test_assertions(self):\n" + "".join("        "+a+"\n" for a in assertions)
    script += """
suite = unittest.defaultTestLoader.loadTestsFromModule(__import__('__main__'))
result = unittest.TestResult()
suite.run(result)
print(json.dumps({"run":result.testsRun,"failures":[{"test":str(t),"detail":e.strip().splitlines()[-1]} for t,e in result.failures],"errors":[{"test":str(t),"detail":e.strip().splitlines()[-1]} for t,e in result.errors]}))
"""
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, "-c", script], cwd=d, text=True, capture_output=True, timeout=10,
                           env={"PATH":"/usr/bin:/bin","HOME":d})
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error":p.stderr[-1000:]}

if __name__ == "__main__":
    cloud = open(sys.argv[2]).read()
    sections = re.split(r"^## Task [1-5]:.*$",cloud,flags=re.M)[1:]
    d=json.load(open(sys.argv[1]))
    out={}
    for i,(k,n) in enumerate([("task1_merge_intervals","merge_intervals"),("task2_add_item","add_item")]):
        out[k]={"local":run(n,d["tasks"][k]["output"]),"cloud":run(n,sections[i])}
    print(json.dumps(out,indent=2))
