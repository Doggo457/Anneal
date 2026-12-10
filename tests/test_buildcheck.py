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

TOOLS = {"go": "go", "rust": "rustc", "cpp": "g++", "java": "javac"}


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


def have(*langs):
    return all(shutil.which(TOOLS[x]) for x in langs)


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


def test_real_builds():
    langs = [x for x in B.LANGS if have(x)]
    assert langs, "no compilers on PATH"
    tmp = tempfile.mkdtemp(prefix="anneal-buildcheck-")
    try:
        bc = B.BuildCheck.for_loop(tmp, {"workers": 4}, log=lambda m: None)
        cases = {"go": [(GO_OK, "builds"), (GO_UNUSED, "fails"), (GO_MODULE, "not_judged")],
                 "rust": [(RUST_OK, "builds"), (RUST_BAD, "fails"), (RUST_CRATE, "not_judged"), (RUST_UNIX, "not_judged")],
                 "cpp": [(CPP_OK, "builds"), (CPP_BAD, "fails"), (CPP_BOOST, "not_judged"), (CPP_UNLOCKED, "not_judged")],
                 "java": [(JAVA_OK, "builds"), (JAVA_BAD, "fails"), (JAVA_LIB, "not_judged")]}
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
            (want.count("builds"), want.count("fails"), want.count("not_judged"), 1), s
        assert len(s["dropped"]) == want.count("fails") and s["dropped"][0]["lang"] == langs[0]
        # cached: a new check reads the verdicts back and builds nothing
        saved = P.judge
        P.judge = lambda *a, **k: (_ for _ in ()).throw(AssertionError("built again"))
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
            P.judge = saved
    finally:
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
