import ast, copy, json, math, os, re, subprocess, sys, tempfile

def blocks(text):
    found = re.findall(r"\x60\x60\x60([^\n\x60]*)\n(.*?)\x60\x60\x60", text, re.S)
    return found

def child(payload):
    name = payload["name"]
    srcs = payload["sources"]
    chosen = None
    for src in srcs:
        try:
            tree = ast.parse(src)
        except SyntaxError:
            # A truncated test block should not prevent evaluating a complete implementation.
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                chosen = (src, tree)
                break
        if chosen:
            break
    if not chosen:
        print(json.dumps({"error": "no complete function implementation found", "tests": []}))
        return

    src, tree = chosen
    ns = {"__name__": "candidate"}
    imports = []
    for s in srcs:
        try:
            t = ast.parse(s)
        except SyntaxError:
            continue
        for n in t.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                try:
                    exec(compile(ast.Module(body=[n], type_ignores=[]), "<import>", "exec"), ns)
                except Exception:
                    pass
    selected = [n for n in tree.body if not (
        isinstance(n, ast.ClassDef) and any("Test" in ast.unparse(b) for b in n.bases)
    ) and not isinstance(n, (ast.If, ast.Expr)) and not isinstance(n, ast.Assert)]
    # Keep only definitions preceding model-written tests when combined in one block.
    exec(compile(ast.Module(body=selected, type_ignores=[]), "<candidate>", "exec"), ns)
    f = ns[name]
    tests = []

    def add(label, fn):
        try:
            fn()
            tests.append({"name": label, "passed": True})
        except BaseException as e:
            tests.append({"name": label, "passed": False, "error": type(e).__name__ + ": " + str(e)[:200]})

    def eq(actual, expected):
        if isinstance(actual, list):
            actual = [list(x) if isinstance(x, (list, tuple)) else x for x in actual]
        expected = [list(x) for x in expected]
        assert actual == expected, f"got {actual!r}, expected {expected!r}"

    def same(a, b):
        assert a is b, f"identity mismatch: {a!r} is not {b!r}"

    def equal(a, b):
        assert a == b, f"got {a!r}, expected {b!r}"

    if name == "merge_intervals":
        cases = [
            ("empty", [], []),
            ("single", [(1, 3)], [(1, 3)]),
            ("unsorted overlaps", [(8, 10), (2, 6), (1, 3), (15, 18)], [(1, 6), (8, 10), (15, 18)]),
            ("touching", [(3, 5), (1, 3), (5, 7)], [(1, 7)]),
            ("nested and duplicates", [(1, 6), (2, 3), (1, 6), (6, 6)], [(1, 6)]),
            ("negative and fractional", [(-4, -2), (-3, 0.5), (2, 2)], [(-4, 0.5), (2, 2)]),
            ("distinct integer points", [(1, 1), (2, 2)], [(1, 1), (2, 2)]),
        ]
        for label, data, expected in cases:
            add(label, lambda data=data, expected=expected: eq(f(copy.deepcopy(data)), expected))
        add("generator", lambda: eq(f(iter([(5, 7), (1, 3)])), [(1, 3), (5, 7)]))
        def nonmutation():
            data = [[5, 7], [1, 3]]
            original = copy.deepcopy(data)
            f(data)
            equal(data, original)
        def nonmutation_tuples():
            data = [(5, 7), (1, 3)]
            original = copy.deepcopy(data)
            f(data)
            equal(data, original)
        add("tuple input not mutated", nonmutation_tuples)
        add("list-interval input (nonmutation check)", nonmutation)
        bad = [
            ("reversed", (5, 1)), ("missing endpoint", (1,)), ("extra endpoint", (1, 2, 3)),
            ("none interval", None), ("string endpoint", ("1", 2)), ("boolean", (True, 2)),
            ("infinity", (0, float("inf"))), ("negative infinity", (float("-inf"), 0)),
            ("nan", (float("nan"), 1)),
        ]
        for label, interval in bad:
            def invalid(interval=interval):
                try:
                    result = f([interval])
                except ValueError:
                    return
                except BaseException as e:
                    raise AssertionError(f"raised {type(e).__name__}, expected ValueError")
                raise AssertionError(f"returned {result!r}, expected ValueError")
            add("invalid: " + label, invalid)
    else:
        def independent():
            a = f("a")
            b = f("b")
            equal(a, ["a"]); equal(b, ["b"])
            assert a is not b
        add("independent defaults", independent)
        def supplied():
            x = ["a"]; r = f("b", x)
            same(r, x); equal(x, ["a", "b"])
        add("caller-supplied list", supplied)
        def empty():
            x = []; r = f("a", x)
            same(r, x); equal(x, ["a"])
        add("empty supplied list", empty)
        def after():
            f("new", ["existing"])
            equal(f("fresh"), ["fresh"])
        add("default after supplied list", after)
        def keyword():
            x = [1]; r = f(item=2, items=x)
            same(r, x); equal(x, [1, 2])
        add("keyword arguments", keyword)
        def none():
            equal(f("a", None), ["a"])
        add("explicit None", none)
    print(json.dumps({"implementation": ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)),
                      "tests": tests}))

def evaluate(text, name):
    srcs = [b for lang, b in blocks(text) if lang.strip().lower() in ("python", "py", "python3", "")]
    with tempfile.TemporaryDirectory(prefix="tinytens-eval-") as d:
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child"],
                               input=json.dumps({"name": name, "sources": srcs}),
                               text=True, capture_output=True, timeout=10, cwd=d,
                               env={"PATH": "/usr/bin:/bin", "HOME": d})
        except subprocess.TimeoutExpired:
            return {"error": "timeout", "tests": [], "passed_count": 0}
    try:
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (p.stderr or p.stdout)[-1500:], "tests": [], "passed_count": 0}
    r["passed_count"] = sum(t["passed"] for t in r["tests"])
    r["total_count"] = len(r["tests"])
    return r

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(json.load(sys.stdin))
    else:
        cloud = open(sys.argv[1]).read()
        local = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
        result = {}
        keys = ["task1_merge_intervals", "task2_add_item", "task3_server_math", "task4_property_json", "task5_architecture"]
        sections = re.split(r"^## Task [1-5]:.*$", cloud, flags=re.M)[1:]
        sections[-1] = sections[-1].split("## Pilot provenance")[0]
        for i, (key, name) in enumerate(zip(keys, ["merge_intervals", "add_item"])):
            result[key] = {"cloud": evaluate(sections[i], name)}
            if local and key in local["tasks"]:
                result[key]["local"] = evaluate(local["tasks"][key]["output"], name)
        if local:
            for label, text in [
                ("cloud", sections[3]),
                ("local", local["tasks"].get(keys[3], {}).get("output", ""))
            ]:
                expected = {"purchase_price": 700000, "renovation_cost": 50000,
                            "total_investment": 750000, "annual_rental_income": 78000,
                            "annual_operating_expenses": 18000, "annual_noi": 60000,
                            "unlevered_yield_pct": 8.0}
                strict = False
                try:
                    obj = json.loads(text)
                    strict = True
                except Exception:
                    try:
                        m = re.search(r"\{.*\}", text, re.S)
                        obj = json.loads(m.group(0)) if m else None
                    except Exception:
                        obj = None
                checks = {}
                for k, v in expected.items():
                    val = obj.get(k) if isinstance(obj, dict) else None
                    checks[k] = isinstance(val, (int, float)) and not isinstance(val, bool) and math.isclose(val, v, abs_tol=1e-9)
                result[keys[3]] = result.get(keys[3], {})
                result[keys[3]][label] = {"strict_json_only": strict, "parsed": obj, "fields": checks,
                    "exact_keys": isinstance(obj, dict) and set(obj) == set(expected),
                    "passed": all(checks.values()) and isinstance(obj, dict) and set(obj) == set(expected)}
        math_expected = {}
        for label, rate, watts in [("A", 120, 450), ("B", 80, 200)]:
            day = rate * 86400
            kwh = watts / 1000 * 24
            cost = kwh * .30
            math_expected[label] = dict(daily_tokens=day, daily_kwh=kwh, daily_cost=cost,
                cost_per_million=cost / (day / 1e6), joules_per_token=watts / rate,
                tokens_per_joule=rate / watts)
        result[keys[2]] = {"expected": math_expected,
                           "relative": {"tokens_per_joule_increase": (.4 / (120 / 450)) - 1,
                                        "energy_reduction": 1 - 2.5 / 3.75}}
        rendered = json.dumps(result, indent=2, ensure_ascii=False)
        if len(sys.argv) > 3:
            open(sys.argv[3], "w").write(rendered + "\n")
        print(rendered)
