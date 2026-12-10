"""anneal/buildcheck.py: the build check for fresh code rows (10 Dec 2026), with the real compilers on PATH."""
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from anneal import buildcheck as B  # noqa: E402
from anneal import polyglot as P  # noqa: E402

TOOLS = {"go": "go", "rust": "rustc", "cpp": "g++", "java": "javac", "typescript": "node"}


def row(answer, lang=None, think="reasoning"):
    body = f"```{lang}\n{answer}\n```" if lang else answer
    return {"messages": [{"role": "user", "content": "task"},
                         {"role": "assistant", "content": f"<think>{think}</think>Here it is.\n\n{body}\n"}]}


GO_OK = 'package main\n\nimport "fmt"\n\nfunc main() {\n\tfmt.Println(1)\n}'
GO_UNUSED = 'package main\n\nimport (\n\t"fmt"\n\t"os"\n)\n\nfunc main() {\n\tfmt.Println(1)\n}'
GO_MODULE = 'package main\n\nimport (\n\t"fmt"\n\t"github.com/x/y"\n)\n\nfunc main() {\n\tfmt.Println(y.Z)\n}'
GO_LOCAL = 'package main\n\nimport "myapp/internal/store"\n\nfunc main() {\n\tstore.Open()\n}'
RUST_OK = 'fn main() {\n    let v = vec![1, 2];\n    println!("{}", v.len());\n}'
RUST_BAD = 'fn main() {\n    let x: i32 = "a";\n    println!("{}", x);\n}'
RUST_CRATE = 'use rand::Rng;\n\nfn main() {\n    let n: u32 = rand::thread_rng().gen();\n    println!("{}", n);\n}'
RUST_UNIX = 'use std::os::unix::fs::PermissionsExt;\n\nfn main() {\n    println!("x");\n}'
CPP_OK = '#include \x3cbits/stdc++.h\x3e\nusing namespace std;\nsigned main() {\n    vector\x3cint\x3e v{1};\n    cout \x3c\x3c v[0];\n}'
CPP_BAD = '#include \x3ccstdio\x3e\nint main() {\n    undefined_fn();\n    return 0;\n}'
CPP_BOOST = '#include \x3cboost/algorithm/string.hpp\x3e\nint main() { return 0; }'
CPP_UNLOCKED = '#include \x3ccstdio\x3e\nint main() { int c = getchar_unlocked(); return c; }'
JAVA_OK = 'public class Main {\n    public static void main(String[] args) {\n        System.out.println(1);\n    }\n}'
JAVA_BAD = 'public class Main {\n    public static void main(String[] args) {\n        int x = "a";\n    }\n}'
JAVA_LIB = 'import com.google.gson.Gson;\n\npublic class Main {\n    public static void main(String[] a) {}\n}'
TS_OK = ('import * as readline from "readline";\n\nconst rl = readline.createInterface({ input: process.stdin });\n'
         'const lines: string[] = [];\nrl.on("line", (line: string) => lines.push(line));\nrl.on("close", () => {\n'
         '  const nums = lines[1].split(" ").map(Number);\n  console.log(Math.max(...nums));\n});\n')
TS_FS = ('const input: string = require("fs").readFileSync(0, "utf8");\nconst [a, b] = input.trim().split(/\\s+/).map(Number);\n'
         'function gcd(x: number, y: number): number {\n  return y === 0 ? x : gcd(y, x % y);\n}\n'
         'const name = "gcd";  // no clash with the dom lib\'s global name: every file is a module\nconsole.log(name, gcd(a, b));\n')
TS_CONST = 'const total = 1;\ntotal = 2;\nconsole.log(total);\n'
TS_POP = 'function main(): void {\n  const s = "abc";\n  console.log(s.popCount());\n}\nmain();\n'
TS_EXPRESS = 'import express from "express";\n\nconst app = express();\napp.get("/", (req, res) => res.send("hi"));\napp.listen(3000);\n'
TS_EXPORT = 'export function add(a: number, b: number): number {\n  return a + b;\n}\nconsole.log(add(1, 2));\n'
TS_SNIPPET = ('function twoSum(nums: number[], target: number): number[] {\n  const seen = new Map\x3cnumber, number\x3e();\n'
              '  for (let i = 0; i \x3c nums.length; i++) {\n    const j = seen.get(target - nums[i]);\n'
              '    if (j !== undefined) return [j, i];\n    seen.set(nums[i], i);\n  }\n  return [];\n}\n')
TS_FRAGMENT = 'const result = twoSum([2, 7, 11, 15], 9);\nconsole.log(result);\n'   # its function is elsewhere
TS_TYPO = ('function solve(n: number): number {\n  let total = 0;\n  for (let i = 0; i \x3c n; i++) totl += i;\n'
           '  return total;\n}\nconsole.log(solve(5));\n')
TS_NODE_TYPES = ('import { Interface, createInterface } from "node:readline";\n\nconst rl: Interface = createInterface({ input: '
                 'process.stdin });\nconst t: NodeJS.Timeout = setTimeout(() => rl.close(), 10);\nt.unref();\n')
TS_ES2025 = 'const m = new Map([["a", 1]]);\nconsole.log([...m.keys().map((k) => k + "!")], new Set([1]).union(new Set([2])));\n'


def have(*langs):
    ts = P.Toolchain.local().typescript
    return all(shutil.which(TOOLS[x]) and (x != "typescript" or os.path.isfile(os.path.join(ts, "lib", "typescript.js")))
               for x in langs)


def test_programs_and_outside_code():
    assert B.programs(row(GO_OK, "go")) == [("go", GO_OK + "\n", 1)]
    assert B.programs(row("func helper() int { return 1 }", "go")) == []                 # a snippet: no entry point
    assert B.programs(row("print(1)", "python")) == []                                   # not a checked language
    assert B.programs(row('#include \x3cstdio.h\x3e\nint main(){}', "c")) == []           # C is left out
    assert B.programs(row(GO_OK, "go"), langs=("rust",)) == []
    two = row(GO_OK, "go")
    two["messages"][1]["content"] += "\n```cpp\n" + CPP_OK + "\n```\n"
    assert [x[0] for x in B.programs(two)] == ["go", "cpp"]
    # the test's pick: the last block at least 60% as long as the longest (the buggy original shown first is skipped)
    fixed = row(GO_UNUSED, "go")
    fixed["messages"][1]["content"] += "\nFixed:\n\n```go\n" + GO_OK + "\n```\n"
    assert B.programs(fixed) == [("go", GO_OK + "\n", 2)]
    assert B.programs({"messages": []}) == [] and B.programs(None) == []
    assert B.outside_code("go", GO_OK) is None
    assert B.outside_code("go", GO_MODULE).startswith("outside or local package github.com/x/y")
    assert B.outside_code("go", GO_LOCAL).startswith("outside or local package myapp/internal/store")
    assert B.outside_code("go", 'package main\nimport "C"\nfunc main(){}') == "uses cgo"
    assert B.outside_code("go", 'package main\nimport _ "embed"\n//go:embed x.txt\nvar s string\nfunc main(){}') == \
        "embeds files"
    assert B.outside_code("go", 'package main\nimport (\n\t"fmt"\n\tstr "strings"\n)\nfunc main(){ fmt.Println("a/b.c") }') \
        is None
    assert B.outside_code("rust", RUST_UNIX) == "one platform's calls"
    assert B.outside_code("rust", "extern crate regex;\nfn main(){}") == "outside crate regex"
    assert B.outside_code("cpp", CPP_OK) is None
    assert B.outside_code("cpp", CPP_BOOST).startswith("header boost/algorithm/string.hpp")
    assert B.outside_code("cpp", '#include "solver.h"\nint main(){}').startswith("header solver.h")
    assert B.outside_code("cpp", '#include \x3cprint\x3e\nint main(){}').startswith("header print")
    assert B.outside_code("cpp", '#include \x3cunistd.h\x3e\nint main(){}').startswith("header unistd.h")
    assert B.outside_code("cpp", CPP_UNLOCKED) == "Linux-only call getchar_unlocked"
    assert B.outside_code("java", JAVA_OK) is None
    assert B.outside_code("java", "import java.util.*;\nimport static java.lang.Math.max;\n" + JAVA_OK) is None
    assert B.outside_code("java", JAVA_LIB) == "outside library com.google.gson.Gson"


def test_typescript_programs():
    # a whole program: code run at the top level, no export, Node's own modules only (else not judged)
    assert B.programs(row(TS_OK, "ts")) == [("typescript", TS_OK + "\n", 1)]
    assert B.programs(row(TS_FS, "typescript")) == [("typescript", TS_FS + "\n", 1)]
    assert B.programs(row(TS_EXPORT, "typescript")) == []                   # a module
    assert B.programs(row(TS_SNIPPET, "typescript")) == []                  # nothing runs at the top level
    assert B.programs(row(TS_OK, "tsx")) == []                              # tsx is left out
    assert B.programs(row(TS_OK, "javascript")) == []
    assert B.programs(row(TS_OK, "ts"), langs=("go", "java")) == []
    assert B.programs(row("const x = 1;\nconsole.log(x);\nexport {};\n", "ts"))  # "export {}" alone: still a program
    assert B.outside_code("typescript", TS_OK) is None
    assert B.outside_code("typescript", TS_FS) is None
    assert B.outside_code("typescript", 'import { readFileSync } from "node:fs";\nimport os = require("os");\n'
                                        'import "fs/promises";\nconst p = await import("node:path");\n') is None
    assert B.outside_code("typescript", TS_EXPRESS) == "outside or local module express"
    assert B.outside_code("typescript", 'const _ = require("lodash");\n_.chunk([1], 1);\n') == \
        "outside or local module lodash"
    assert B.outside_code("typescript", 'import { solve } from "./solver";\nsolve();\n') == \
        "outside or local module ./solver"
    # an import in a comment or a string is not one
    assert B.outside_code("typescript", '// import express from "express"\nconst s = "require(\'react\')";\n'
                                        'console.log(Array.from("ab"), s);\n') is None
    assert B.outside_code("typescript", 'const t = await Deno.readTextFile("x");\nconsole.log(t);\n') == \
        "another runtime's calls (Deno)"
    assert B.ts_imports('import a from "fs";\nimport {\n  b,\n} from \'node:path\';\nimport "os";\n'
                        'import x = require("util");\nexport * from "./m";\n') == ["fs", "node:path", "os", "util", "./m"]


def test_typescript_shape():
    runs = ["main();\n", "console.log(1)\n", 'process.stdin.on("data", (d) => {});\n', "void main();\n",
            "main().catch(console.error);\n", ";(async () => {\n  await go();\n})();\n", "[1, 2].forEach((x) => f(x));\n",
            "function main() {}\nif (require.main === module) {\n  main();\n}\n", "for (const x of xs) console.log(x);\n",
            "try {\n  main();\n} catch {}\n", "const n = Number(lines[0]);\n",
            'const lines = require("fs")\n  .readFileSync(0, "utf8")\n  .split("\\n");\n', "class A {}\nnew A().run();\n",
            "const f = (a: number) => a\nconsole.log(f(2))\n", "/* x */ main(); // y\n",
            "function main() {\n  const x = [1, 2;\n}\nmain();\n"]   # a bracket left open inside a function
    still = ["class A {\n  run() {\n    foo();\n  }\n}\n", "interface X { f(): void }\n", "type F = (a: number) => void;\n",
             "const f = (a: number) => helper(a);\n", "const f = async (a) => {\n  await g();\n};\n",
             "const o = { m() { foo(); } };\n", "const m = new Map\x3cstring, number\x3e();\n", "declare function f(): void;\n",
             "enum E { A = 1 }\n", "// main();\nlet y = 1;\n", 'const s = "main()";\n', "const re = /a(b)c/;\n",
             "const f = function name(a) { return g(a); };\n", "@Component({ s: 1 })\nclass X {}\n",
             "namespace NS {\n  foo();\n}\n", 'import fs = require("fs");\n', TS_SNIPPET,
             "const add = (a: number, b: number): number =\x3e\n  a + b;\n"]
    assert [c for c in runs if not B.ts_shape(c)["runs"]] == []
    assert [c for c in still if B.ts_shape(c)["runs"]] == []
    assert B.ts_shape(TS_EXPORT)["exports"] and not B.ts_shape(TS_OK)["exports"]
    assert B.ts_shape(TS_TYPO)["defines"] and B.ts_shape("const f = (x) =\x3e x;\nf(1);\n")["defines"]
    assert not B.ts_shape(TS_FRAGMENT)["defines"] and not B.ts_shape(TS_OK)["defines"]
    s = 'let a = "x // y"; /* z */ const r = /[{(]/g;\nmain();'
    assert len(B.ts_strip(s)) == len(s) and "z" not in B.ts_strip(s) and "{" not in B.ts_strip(s)


def test_classify():
    # the test's Windows compilers: another platform's calls are not the program's mistake
    assert B.classify("go", "# command-line-arguments\n.\\main.go:9:12: undefined: syscall.Mmap", 1)[0] == "not_judged"
    assert B.classify("go", ".\\main.go:4:2: \"os\" imported and not used", 1) == \
        ("fails", '.\\main.go:4:2: "os" imported and not used')
    assert B.classify("go", "./main.go:7:2: undefined: helper", 1)[0] == "fails"
    assert B.classify("go", "./main.go:7:2: undefined: helper", 2)[0] == "not_judged"     # its other file's block
    assert B.classify("go", "build timed out; ", 1) == ("not_judged", "build timed out")
    assert B.classify("go", "go: cannot write to cache", 1)[0] == "not_judged"             # no program line
    assert B.classify("cpp", "main.cpp:3:5: error: 'fork' was not declared in this scope", 1)[0] == "fails"
    assert B.classify("cpp", "main.cpp:1:10: fatal error: sys/mman.h: No such file or directory", 1)[0] == "not_judged"
    assert B.classify("cpp", "main.cpp:5:3: error: 'if consteval' only available with '-std=c++2b'", 1)[0] == \
        "not_judged"
    assert B.classify("java", "Main.java:3: error: incompatible types: String cannot be converted to int", 1)[0] == "fails"
    assert B.classify("java", "Main.java:1: error: class Helper is public, should be declared in a file named "
                              "Helper.java", 1)[0] == "not_judged"
    rust = ("error[E0432]: unresolved import `rand`\n --> main.rs:1:5\n  |\n1 | use rand::Rng;\n  |     ^^^^ use of "
            "unresolved module or unlinked crate `rand`")
    assert B.classify("rust", rust, 1)[0] == "not_judged"
    assert B.classify("rust", "error[E0308]: mismatched types\n --> main.rs:2:18", 1) == \
        ("fails", "error[E0308]: mismatched types --> main.rs:2:18")
    # TypeScript: the first error at a line of main.ts, other than an outside module, Node's types, a newer library or
    # module settings
    ver = "\ntypescript 6.0.3\n"
    const = "main.ts(2,1): error TS2588: Cannot assign to 'total' because it is a constant."
    assert B.classify("typescript", const + ver, 1) == ("fails", const)
    skip = ("main.ts(1,21): error TS2307: Cannot find module 'express' or its corresponding type declarations.\n"
            "main.ts(3,8): error TS2709: Cannot use namespace 'Interface' as a type.\n"
            "main.ts(4,9): error TS2694: Namespace '\"fs\"' has no exported member 'Stats'.\n"
            "main.ts(5,9): error TS2694: Namespace 'NodeJS' has no exported member 'Dict'.\n"
            "main.ts(6,20): error TS2550: Property 'fromAsync' does not exist on type 'ArrayConstructor'. Do you need "
            "to change your target library? Try changing the 'lib' compiler option to 'esnext' or later.\n"
            "main.ts(7,12): error TS1378: Top-level 'await' expressions are only allowed when the 'module' option is ..."
            "\nmain.ts(8,1): error TS2591: Cannot find name 'require'. Do you need to install type definitions for node?")
    assert B.classify("typescript", skip + ver, 1)[0] == "not_judged"
    assert B.classify("typescript", skip + "\n" + const + ver, 1) == ("fails", const)
    pop = "main.ts(3,17): error TS2339: Property 'popCount' does not exist on type '\"abc\"'."
    assert B.classify("typescript", pop + ver, 1) == ("fails", pop)
    # a name not found: the program's mistake only in one block that defines its own functions
    name = "main.ts(1,16): error TS2304: Cannot find name 'twoSum'."
    assert B.classify("typescript", name + ver, 1, TS_FRAGMENT)[0] == "not_judged"
    assert B.classify("typescript", name + ver, 2, TS_TYPO)[0] == "not_judged"
    assert B.classify("typescript", name + ver, 1, TS_TYPO) == ("fails", name)
    # the check's own setup (an option, the lib, the declarations) and a crash are never the program's fault
    assert B.classify("typescript", "error TS6053: File 'lib.es2025.d.ts' not found.\n" + const + ver, 1)[0] == \
        "not_judged"
    assert B.classify("typescript", "node_env.d.ts(3,1): error TS2300: Duplicate identifier 'x'.\n" + const, 1)[1] \
        .startswith("the check's own setup")
    assert B.classify("typescript", "Error: Cannot find module 'typescript.js'\nNode.js v24.1.0", 1) == \
        ("not_judged", "no program line in the check output: Error: Cannot find module 'typescript.js'")
    assert B.classify("typescript", "build timed out; ", 1) == ("not_judged", "build timed out")


def test_real_builds():
    langs = [x for x in B.LANGS if have(x)]
    assert langs, "no compilers on PATH"
    tmp = tempfile.mkdtemp(prefix="anneal-buildcheck-")
    try:
        bc = B.BuildCheck.for_loop(tmp, {"workers": 4}, log=lambda m: None)
        cases = {"go": [(GO_OK, "builds"), (GO_UNUSED, "fails"), (GO_MODULE, "not_judged")],
                 "rust": [(RUST_OK, "builds"), (RUST_BAD, "fails"), (RUST_CRATE, "not_judged"), (RUST_UNIX, "not_judged")],
                 "cpp": [(CPP_OK, "builds"), (CPP_BAD, "fails"), (CPP_BOOST, "not_judged"), (CPP_UNLOCKED, "not_judged")],
                 "java": [(JAVA_OK, "builds"), (JAVA_BAD, "fails"), (JAVA_LIB, "not_judged")],
                 "typescript": [(TS_OK, "builds"), (TS_CONST, "fails"), (TS_EXPRESS, "not_judged"), (TS_EXPORT, "none")]}
        rows = [row("Use a loop.")] + [row(code, lang) for lang in langs for code, _ in cases[lang]]
        want = ["none"] + [v for lang in langs for _, v in cases[lang]]
        path = os.path.join(tmp, "train.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for i, r in enumerate(rows):
                fh.write(json.dumps(r) + "\n" + ("\n" if i == 2 else ""))  # a blank line: indices skip it
        keys = [f"k{i}" for i in range(len(rows))]
        bc.prefetch(path, list(enumerate(keys)))
        got = [bc.verdict("pool", k) for k in keys]
        assert got == want, list(zip(got, want, [bc.known(k).get("why") for k in keys]))
        failed = [bc.known(k) for k, v in zip(keys, got) if v == "fails"]
        assert all(":" in f["why"] for f in failed), failed                          # the compiler's line
        if "go" in langs:
            assert '"os" imported and not used' in bc.known(keys[2])["why"]
        s = bc.summary("pool")
        assert (s["built"], s["failed"], s["not_judged"], s["no_program"]) == \
            (want.count("builds"), want.count("fails"), want.count("not_judged"), want.count("none")), s
        assert len(s["dropped"]) == want.count("fails") and s["dropped"][0]["lang"] == langs[0]
        # cached: a new check reads the verdicts back and builds nothing
        saved = P.judge, B.typecheck
        P.judge = B.typecheck = lambda *a, **k: (_ for _ in ()).throw(AssertionError("built again"))
        try:
            again = B.BuildCheck.for_loop(tmp, {"workers": 4}, log=lambda m: None)
            assert [again.verdict("pool", k) for k in keys] == want
            # pick: along the order, failing rows are passed over and the next rows stand in
            taken = {keys[1]}
            idx = again.pick("pool", path, list(range(len(rows))), keys, 4, taken)
            ok = [i for i in range(len(rows)) if i != 1 and want[i] != "fails"]
            assert idx == ok[:4], (idx, ok)
            assert taken == {keys[1]} | {keys[i] for i in idx}
            assert again.summary("pool")["failed"] == sum(1 for i in range(max(idx) + 1) if want[i] == "fails")
            # only the languages build_check lists; another list never reuses these verdicts
            only_go = B.BuildCheck.for_loop(tmp, {"languages": ["go"]}, log=lambda m: None)
            assert only_go.langs == ("go",) and not only_go.cache
        finally:
            P.judge, B.typecheck = saved
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_typescript_real_type_check():
    """Real Node and TypeScript (the toolchain's package): tsc --noEmit's verdict, with Node's modules as any."""
    if not have("typescript"):
        import pytest
        pytest.skip("node or the typescript package is missing")
    tmp = tempfile.mkdtemp(prefix="anneal-buildcheck-")
    try:
        bc = B.BuildCheck.for_loop(tmp, {"languages": ["typescript"]}, log=lambda m: None)
        assert bc.langs == ("typescript",)
        cases = [(TS_CONST, "fails", "error TS2588"), (TS_OK, "builds", None), (TS_FS, "builds", None),
                 (TS_POP, "fails", "error TS2339"), (TS_EXPRESS, "not_judged", "outside or local module express"),
                 (TS_EXPORT, "none", None), (TS_SNIPPET, "none", None),
                 (TS_FRAGMENT, "not_judged", "may be part of a larger program"), (TS_TYPO, "fails", "error TS2552"),
                 (TS_NODE_TYPES, "not_judged", "only Node's types"), (TS_ES2025, "builds", None)]
        for i, (code, want, why) in enumerate(cases):
            got = bc.verdict("ts", f"t{i}", lambda: row(code, "typescript"))
            rec = bc.known(f"t{i}")
            assert got == want, (i, got, rec)
            if why:
                assert why in rec["why"], (i, rec)
            if want == "fails":
                assert rec["why"].startswith("main.ts(") and rec["lang"] == "typescript", rec
        assert bc.known("t0")["why"] == "main.ts(2,1): error TS2588: Cannot assign to 'total' because it is a constant."
        assert bc.known("t3")["why"].startswith("main.ts(3,17): error TS2339: Property 'popCount' does not exist")
        s = bc.summary("ts")
        assert (s["built"], s["failed"], s["not_judged"], s["no_program"]) == (3, 3, 3, 2), s
        assert "without a whole typescript program" in bc.line("ts")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_cached_verdicts_reused_when_a_language_is_added():
    """Verdicts cached for go/rust/cpp/java before TypeScript was added: a fail or not judged stands (the check stopped
    there, as it would now); after builds or none only TypeScript is checked, and the new verdict is cached."""
    tmp = tempfile.mkdtemp(prefix="anneal-buildcheck-")
    saved = P.judge, B.typecheck
    built = []
    try:
        old = {"toolchain": "tc-1", "langs": list(B.LANGS_UNTIL_TS), "time": "2026-12-10 09:00:00"}
        with open(os.path.join(tmp, "checked.jsonl"), "w", encoding="utf-8") as fh:
            for key, verdict in (("go-fails", "fails"), ("go-builds", "builds"), ("plain", "none"), ("nj", "not_judged")):
                fh.write(json.dumps(dict(old, key=key, verdict=verdict, lang="go")) + "\n")
            fh.write(json.dumps(dict(old, key="other-tc", verdict="none", toolchain="tc-2")) + "\n")
            fh.write(json.dumps(dict(old, key="go-only", verdict="none", langs=["go"])) + "\n")
        P.judge = lambda lang, *a, **k: built.append(lang) or P.Verdict(True, "ok", [], "", 0.1, 0.0)
        B.typecheck = lambda code, *a, **k: built.append("typescript") or P.Verdict(
            "BROKEN" not in code, "ok", [], "main.ts(1,1): error TS2588: Cannot assign to 'x' because it is a constant.",
            0.1, 0.0)
        bc = B.BuildCheck(tmp, None, None, "tc-1", None, log=lambda m: None)
        assert bc.langs == B.LANGS and sorted(bc.cache) == ["go-fails", "nj"]
        assert sorted(bc.older) == ["go-builds", "go-only", "plain"]
        both = row(GO_OK, "go")
        both["messages"][1]["content"] += "\n```ts\n" + TS_CONST + "// BROKEN\n```\n"
        assert bc.verdict("s", "go-fails", lambda: both) == "fails" and built == []      # from the cache
        assert bc.verdict("s", "go-builds", lambda: both) == "fails" and built == ["typescript"]
        assert bc.known("go-builds")["lang"] == "typescript"
        assert bc.verdict("s", "plain", lambda: row(TS_OK, "ts")) == "builds" and built[-1] == "typescript"
        # cached for go alone: rust, cpp, java and typescript are checked (none here), go is not built again
        assert bc.verdict("s", "go-only", lambda: row(GO_OK, "go")) == "none"
        assert bc.verdict("s", "other-tc", lambda: row(GO_OK, "go")) == "builds" and built[-1] == "go"
        assert built == ["typescript", "typescript", "go"]
        again = B.BuildCheck(tmp, None, None, "tc-1", None)
        assert {k: again.known(k)["verdict"] for k in ("go-builds", "plain", "go-only", "other-tc")} == \
            {"go-builds": "fails", "plain": "builds", "go-only": "none", "other-tc": "builds"}
        assert all(again.known(k)["langs"] == list(B.LANGS) for k in ("go-builds", "plain", "go-only"))
    finally:
        P.judge, B.typecheck = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_faults_and_unstable_results_not_cached():
    tmp = tempfile.mkdtemp(prefix="anneal-buildcheck-")
    saved = P.judge
    logs = []
    try:
        bc = B.BuildCheck(tmp, None, None, "tc-1", None, log=logs.append)
        P.judge = lambda *a, **k: (_ for _ in ()).throw(OSError("sandbox gone"))
        assert bc.verdict("s", "k1", lambda: row(GO_OK, "go")) == "not_judged"
        assert logs and "sandbox gone" in logs[0]
        P.judge = lambda *a, **k: P.Verdict(False, "compile_error", [], "build timed out; ", 60.0, 0.0)
        assert bc.verdict("s", "k2", lambda: row(GO_OK, "go")) == "not_judged"
        assert bc.verdict("s", "k3", lambda: None) == "not_judged"                   # row missing from the pool
        P.judge = lambda *a, **k: P.Verdict(True, "ok", [], "", 1.0, 0.0)
        assert bc.verdict("s", "k4", lambda: row(GO_OK, "go")) == "builds"
        with open(os.path.join(tmp, "checked.jsonl"), encoding="utf-8") as fh:
            assert [json.loads(x)["key"] for x in fh] == ["k4"]
        # another toolchain: the cache is not used
        assert not B.BuildCheck(tmp, None, None, "tc-2", None).cache
        assert list(B.BuildCheck(tmp, None, None, "tc-1", None).cache) == ["k4"]
    finally:
        P.judge = saved
        shutil.rmtree(tmp, ignore_errors=True)
