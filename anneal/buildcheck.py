"""Build check for fresh code rows (10 Dec 2026, my call after round 6's coding-test Go drop).

A fresh row from a code source (experiments/loop.yaml build_check: groups) whose answer is a whole program in Go,
Rust, C++ or Java is built with the coding test's own compilers and flags (anneal/polyglot.py build_plan, in the
test's build sandbox on the PC); nothing is run. A whole TypeScript program is type-checked as tsc --noEmit would
(typecheck below: the test's TypeScript package run by its Node, in the same build sandbox), although the test itself
compiles TypeScript without a type check. The loop's plan (scripts/loop.py) hands such a row out only if its
program builds or the check can't judge it fairly. A row that fails is passed over like a used row and the next row
stands in, so a round still gets all its fresh rows; it is not marked used, and stays passed over in later rounds.

Not judged (the row is kept): programs that need outside libraries, modules or headers, use one platform's calls,
need a newer language version than the test's compilers, embed files, or may be one file of several. Snippets, other
languages and every row carried over from earlier rounds are never checked. A failure counts only when the compiler
points at a line of the program.

Verdicts are cached by row key and toolchain in checked.jsonl in the cache folder, so a row is built once (a verdict
cached before a language was added to the end of the list is reused, and only the new language is checked).
"""
import collections
import json
import operator
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anneal import polyglot as P  # noqa: E402
from anneal.rowkeys import answer_text  # noqa: E402

LANGS = ("go", "rust", "cpp", "java", "typescript")  # a new language goes at the end (cached verdicts stay usable)
LANGS_UNTIL_TS = ("go", "rust", "cpp", "java")  # the list of cached verdicts written before TypeScript (10 Dec 2026)
GROUPS = ("code",)
WORKERS = 4  # builds at once: the plan runs between rounds, when nothing else is building
TAGS = {"go": {"go", "golang"}, "rust": {"rust", "rs"}, "cpp": {"cpp", "c++", "cc", "cxx"}, "java": {"java"},
        "typescript": {"typescript", "ts"}}
# "c" blocks are left out: C built as C++ fails for C's reasons, not the program's; "tsx" blocks too (JSX, a browser
# page's code)
MAIN = {"go": (re.compile(r"^package main\b", re.M), re.compile(r"\bfunc main\s*\(\s*\)")),
        "rust": (re.compile(r"\bfn main\s*\(\s*\)"),),
        "cpp": (re.compile(r"\b(?:int|signed)\s+main\s*\("),),
        "java": (re.compile(r"\bstatic\s+void\s+main\s*\("),)}
# TypeScript has no entry point to look for: ts_shape decides (code that runs at the top level, no export)
# where the compiler names a line of the program: a failure without one is the build's fault, not the program's
AT_LINE = {"go": re.compile(r"main\.go:\d+:\d+"), "rust": re.compile(r"main\.rs:\d+:\d+"),
           "cpp": re.compile(r"main\.cpp:\d+:\d+: (?:fatal )?error"), "java": re.compile(r"\.java:\d+: error"),
           "typescript": re.compile(r"main\.ts\(\d+,\d+\): error TS\d+")}
GO_STD = set("archive bufio builtin bytes cmp compress container context crypto database debug embed encoding errors "
             "expvar flag fmt go hash html image index io iter log maps math mime net os path plugin reflect regexp "
             "runtime slices sort strconv strings structs sync syscall testing text time unicode unique unsafe weak"
             .split())
RUST_ROOTS = {"std", "core", "alloc", "crate", "self", "super", "proc_macro"}
JAVA_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)", re.M)
JAVA_JDK = ("java.", "javax.", "jdk.", "sun.", "com.sun.", "org.w3c.", "org.xml.", "org.ietf.")
# the C++20 standard library and C headers, and GNU's own (bits/, ext/): any other header is outside code, another
# platform's (unistd.h, windows.h) or a newer standard's (print, expected)
CPP_STD = set(
    "algorithm any array atomic barrier bit bitset cassert ccomplex cctype cerrno cfenv cfloat charconv chrono "
    "cinttypes ciso646 climits clocale cmath codecvt compare complex concepts condition_variable coroutine csetjmp "
    "csignal cstdalign cstdarg cstdbool cstddef cstdint cstdio cstdlib cstring ctgmath ctime cuchar cwchar cwctype "
    "deque exception execution filesystem format forward_list fstream functional future initializer_list iomanip ios "
    "iosfwd iostream istream iterator latch limits list locale map memory memory_resource mutex new numbers numeric "
    "optional ostream queue random ranges ratio regex scoped_allocator semaphore set shared_mutex source_location span "
    "sstream stack stdexcept stop_token streambuf string string_view strstream syncstream system_error thread tuple "
    "type_traits typeindex typeinfo unordered_map unordered_set utility valarray variant vector version "
    "assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h math.h setjmp.h "
    "signal.h stdalign.h stdarg.h stdatomic.h stdbool.h stddef.h stdint.h stdio.h stdlib.h string.h tgmath.h time.h "
    "uchar.h wchar.h wctype.h".split())
CPP_INCLUDE = re.compile(r'^\s*#\s*include\s*[\x3c"]([^\x3e"\n]+)[\x3e"]', re.M)
# Linux-only calls that competitive programs use (glibc declares them in stdio.h; the test's Windows compiler doesn't)
CPP_POSIX = re.compile(r"\b(?:getchar|putchar|getc|putc|fgets|fputs|fread|fwrite|feof|fileno)_unlocked\b|"
                       r"\b(?:mmap|fork|getpid|sysconf|usleep|gettimeofday|clock_gettime)\s*\(")
# compiler messages that mean "not this program's mistake here": outside code, another platform, a newer language
# version, files not given
OUTSIDE = {
    "go": re.compile(r"no required module provides|cannot find (?:module|package)|go\.mod file not found|"
                     r"is not in std|undefined: (?:syscall|unix|windows)\.|build constraints exclude|"
                     r"no matching files|requires go1\.|or later \(-lang"),
    "rust": re.compile(r"undeclared crate|unlinked crate|can't find crate|extern crate|"
                       r"could not find `(?:unix|windows)`|file not found for module|os::unix|os::windows|"
                       r"Rust 20(?:2[4-9]|[3-9]\d)|edition 20(?:2[4-9]|[3-9]\d)|is unstable|unstable feature|"
                       r"#!\[feature\]|may not be used on the stable"),
    "cpp": re.compile(r"No such file or directory|undefined reference to|cannot find -l|only available with|"
                      r"-std=(?:c|gnu)\+\+(?:2[3-9b]|2c)"),
    "java": re.compile(r"package [\w.]+ does not exist|cannot access [\w.]+|should be declared in a file named|"
                       r"preview feature|not supported in -source|class file has wrong version"),
}
# name lookups that fail when a program's other files are in other blocks of the answer
NAMES = {"go": re.compile(r"undefined: "), "rust": re.compile(r"cannot find |unresolved import|failed to resolve"),
         "cpp": re.compile(r"was not declared|has not been declared|does not name a type|not a member of"),
         "java": re.compile(r"cannot find symbol"),
         # Cannot find name (and its "Did you mean" forms), namespace, shorthand property's value
         "typescript": re.compile(r"error TS(?:2304|2552|2662|2663|2503|2833|18004): ")}

# TypeScript (10 Dec 2026). The coding test runs TypeScript on Node.js 24 with no packages, compiled without a type
# check; here a whole program is type-checked by TS_SCRIPT (tsc --noEmit with TS_OPTIONS) beside TS_GLOBALS: Node's
# globals and built-in modules typed as any, since the toolchains have no @types/node. lib es2025 is the language
# level of Node.js 24 (es2023 would fail its iterator helpers, Set methods and Float16Array); dom gives console,
# timers, URL, TextEncoder and fetch. strict off: what is checked is what tsc checks by default for plain code.
NODE_MODULES = tuple(
    "assert async_hooks buffer child_process cluster console constants crypto dgram diagnostics_channel dns domain "
    "events fs http http2 https inspector module net os path perf_hooks process punycode querystring readline repl "
    "stream string_decoder sys timers tls trace_events tty url util v8 vm wasi worker_threads zlib assert/strict "
    "dns/promises fs/promises inspector/promises path/posix path/win32 readline/promises stream/consumers "
    "stream/promises stream/web timers/promises util/types".split())
TS_GLOBALS = """// Node.js globals as any (anneal/buildcheck.py writes this file for each TypeScript check)
declare var process: any;
declare var require: any;
declare var module: any;
declare var exports: any;
declare var global: any;
declare var __dirname: any;
declare var __filename: any;
declare var Buffer: any;
declare type Buffer = any;
declare type BufferEncoding = any;
declare type NodeRequire = any;
declare type NodeModule = any;
declare var setImmediate: any;
declare var clearImmediate: any;
declare function setTimeout(callback: any, ms?: any, ...args: any[]): any;
declare function setInterval(callback: any, ms?: any, ...args: any[]): any;
declare namespace NodeJS {
    type Timeout = any; type Timer = any; type Immediate = any; type Process = any; type ProcessEnv = any;
    type ReadStream = any; type WriteStream = any; type ReadableStream = any; type WritableStream = any;
    type ErrnoException = any; type Signals = any; type Require = any; type Module = any; type Global = any;
}
declare module "node:*";
""" + "".join(f'declare module "{m}";\n' for m in NODE_MODULES)
TS_DECLS = "node_env.d.ts"
TS_CHECKER = "ts_check.js"
TS_OPTIONS = ("noEmit: true, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, "
              "moduleDetection: ts.ModuleDetectionKind.Force, lib: ['lib.es2025.d.ts', 'lib.dom.d.ts'], strict: false, "
              "skipLibCheck: true, esModuleInterop: true, types: [], noResolve: true, preserveSymlinks: true")
# module CommonJS and esModuleInterop as the test compiles; every file a module (moduleDetection Force), as Node runs
# CommonJS inside a function, so top-level names don't clash with the dom lib's globals (name, close, status);
# types [] and noResolve: nothing but these files and the lib is read
TS_SCRIPT = r"""'use strict';
// node ts_check.js TYPESCRIPT_FOLDER main.ts node_env.d.ts (written by anneal/buildcheck.py into each check's work
// folder): type-checks main.ts as tsc --noEmit would, with the stable compiler API only. Prints one line per error,
// main.ts(line,column): error TSnnnn: message. Exit 0: no errors; 1: errors in main.ts; 2: errors elsewhere (the
// check's own setup: the options, the lib, the declarations).
var path = require('path');
var args = process.argv.slice(2);
var ts = require(path.join(args[0], 'lib', 'typescript.js'));
var program = ts.createProgram([args[1], args[2]], { OPTIONS });
var main = path.basename(args[1]);
var status = 0;
var lines = [];
ts.getPreEmitDiagnostics(program).forEach(function (d) {
  if (d.category !== ts.DiagnosticCategory.Error) return;
  var name = d.file ? path.basename(d.file.fileName) : '';
  var at = name ? name + ': ' : '';
  if (d.file && typeof d.start === 'number') {
    var lc = d.file.getLineAndCharacterOfPosition(d.start);
    at = name + '(' + (lc.line + 1) + ',' + (lc.character + 1) + '): ';
  }
  status = Math.max(status, name === main ? 1 : 2);
  if (lines.length !== 100) {
    var text = ts.flattenDiagnosticMessageText(d.messageText, ' ').replace(/\s+/g, ' ');
    lines.push(at + 'error TS' + d.code + ': ' + text);
  }
});
lines.push('typescript ' + ts.version);
process.stdout.write(lines.join('\n') + '\n');
process.exitCode = status;
""".replace("OPTIONS", TS_OPTIONS)
# diagnostics that are not the program's mistake: a module or type definitions not given (Node's own modules are
# any here, so their types are unknown: namespace as a type, a member of a module's namespace), a lib newer than
# Node.js 24's (TS2550/2583/2584: "Do you need to change your target library?"), module settings (top-level await
# and for await, import.meta, interop), a runtime other than Node.js (Bun)
TS_SKIP = re.compile(r"error TS(?:2307|2792|2580|2591|2581|2592|2582|2593|2688|6053|7016|2354|2343|2664|2665|2709|"
                     r"2867|2868|2550|2583|2584|1375|1378|1431|1432|1343|1470|1259|1202|1479|2497|1323): |"
                     r"error TS2694: Namespace '(?:\"|NodeJS')")
TS_SPEC = re.compile(r"(?:^|[^.\w$])(?:(?:from|import)\s*|(?:require|import)\s*\(\s*)([\"'])", re.M)
TS_TOKEN = re.compile(r"[A-Za-z_$][\w$]*|=\x3e|\?\.|\n|\S")
ARROW = "=\x3e"
TS_DECL = {"function", "class", "interface", "type", "enum", "declare", "namespace", "module", "abstract", "import",
           "@"}
TS_VARS = {"const", "let", "var", "using"}
TS_CTRL = {"if", "for", "while", "do", "switch", "try", "else", "catch", "finally", "{"}
TS_NOT_CALLED = {"if", "for", "while", "switch", "catch", "function", "return", "typeof", "async", "import", "super",
                 "in", "of", "instanceof", "delete", "void", "await", "yield", "case", "throw", "new", "as",
                 "satisfies", "keyof", "extends", "constructor"}
TS_NOT_CALLER = {"function", "*", "new", "class", "get", "set", "interface", "type"}
# a line ending in one of these goes on; a line starting with one of these continues the line before
TS_GOES_ON = {"=", ",", "(", "[", "{", ".", "?.", "+", "-", "*", "/", "%", "&", "|", "^", "!", "?", ":", "~", ARROW,
              "\x3c", "\x3e", "extends", "implements", "as", "satisfies", "new", "return", "await", "typeof"}
TS_CONTINUES = {".", "?.", "?", ":", ARROW, "=", "|", "&", ",", "+", "*", "%", "as", "satisfies", "extends",
                "implements", ")", "]"}


def lang_blocks(answer, lang):
    """The non-empty fenced blocks of the answer tagged with this language."""
    return [b for t, b in P.code_blocks(answer) if t in TAGS[lang] and b.strip()]


def programs(row, langs=LANGS):
    """[(lang, code, blocks)] of the whole programs in a row's answer: per language, the block the coding test would
    take (the last one at least 60% as long as the longest), when it has an entry point (TypeScript: when ts_shape
    finds code run at the top level and no export); blocks = that language's block count."""
    msgs = (row or {}).get("messages") or []
    last = next((m for m in reversed(msgs) if m.get("role") == "assistant"), {})
    content = last.get("content") if isinstance(last.get("content"), str) else ""
    answer = answer_text(content)
    out = []
    for lang in langs:
        blocks = lang_blocks(answer, lang)
        if not blocks:
            continue
        longest = max(len(b) for b in blocks)
        code = [b for b in blocks if operator.ge(len(b), 0.6 * longest)][-1]
        if lang == "typescript":
            shape = ts_shape(code)
            whole = shape["runs"] and not shape["exports"]
        else:
            whole = all(rx.search(code) for rx in MAIN[lang])
        if whole:
            out.append((lang, code, len(blocks)))
    return out


def ts_strip(code):
    """TypeScript with comments blanked and string, template and regular expression literals emptied (their quotes
    kept): the same length and lines, so statements, brackets and module names can be read off it."""
    out, i, n = [], 0, len(code)
    prev = ""  # the last code character before i that is not a space: whether a / starts a regular expression
    while operator.lt(i, n):
        c, two = code[i], code[i:i + 2]
        j = i + 1
        if two == "//":
            j = code.find("\n", i)
            j = n if j == -1 else j
            out.append(_blank(code[i:j]))
        elif two == "/*":
            j = code.find("*/", i + 2)
            j = n if j == -1 else j + 2
            out.append(_blank(code[i:j]))
        elif c in "'\"`":
            while operator.lt(j, n) and code[j] != c and (c == "`" or code[j] != "\n"):
                j += 2 if code[j] == "\\" else 1
            j = min(j + 1, n) if operator.lt(j, n) and code[j] == c else min(j, n)
            body = code[i + 1:j - 1] if code[j - 1] == c and operator.gt(j - i, 1) else code[i + 1:j]
            out.append(c + _blank(body) + code[i + 1 + len(body):j])
            prev = c
        elif c == "/" and (prev == "" or prev in "(,=:[!&|?{};+-*%~^"):
            k, cls, closed = i + 1, False, False
            while operator.lt(k, n) and code[k] != "\n":
                if code[k] == "\\":
                    k += 2
                    continue
                if code[k] == "/" and not cls:
                    closed = True
                    k += 1
                    break
                cls = True if code[k] == "[" else False if code[k] == "]" else cls
                k += 1
            if closed:
                while operator.lt(k, n) and code[k].isalpha():
                    k += 1
                j = k
                out.append("/" + _blank(code[i + 1:j - 1]) + "/" if code[j - 1] == "/" else
                           "/" + _blank(code[i + 1:j]))
                prev = "/"
            else:
                out.append(c)
                prev = c
        else:
            out.append(c)
            if not c.isspace():
                prev = c
        i = j
    return "".join(out)


def _blank(text):
    return re.sub(r"[^\n]", " ", text)


def ts_shape(code):
    """{"runs": a top-level statement calls something (main(), console.log(...), rl.on(...), process.stdin.on(...),
    an IIFE, a call in a top-level if, for, while or try), "exports": an export at the top level (a module, not a
    program), "defines": a top-level function or class of its own}. Read off ts_strip's tokens, statement by
    statement: declarations (function, class, interface, type, enum, import, declare, namespace) never run anything;
    a const, let or var runs its initializer up to an arrow function or function expression; an expression statement
    runs what it calls outside brackets; a control statement runs everything in it."""
    toks = TS_TOKEN.findall(ts_strip(code))
    res = {"runs": False, "exports": False, "defines": False}
    kind, stop, start = None, False, True
    opened = []  # brackets open at this token; a closing one also closes any left open inside it (a syntax error)
    prev = prev2 = ""
    for idx, tok in enumerate(toks):
        depth = len(opened)
        if tok == "\n":
            if depth == 0 and kind is not None and prev not in TS_GOES_ON:
                start = True
            continue
        if depth == 0 and start and not (kind is not None and tok in TS_CONTINUES):
            after = [t for t in toks[idx + 1:idx + 6] if t != "\n"]
            nxt = after[0] if after else ""
            stop, start = False, False
            prev = prev2 = ""
            if tok == "export":
                res["exports"] = res["exports"] or after[:2] != ["{", "}"]  # "export {}" only makes a file a module
                kind = "decl"
            elif tok in TS_DECL and nxt not in (".", "=", "(", "[", "?."):
                kind = "decl"
                if tok in ("function", "class") or (tok, nxt) in (("abstract", "class"), ("async", "function")):
                    res["defines"] = True
            elif tok == "async" and nxt == "function":
                kind = "decl"
                res["defines"] = True
            elif tok in TS_VARS:
                kind = "decl" if nxt == "enum" else "var"
            elif tok in TS_CTRL:
                kind = "ctrl"
            else:
                kind = "expr"
        start = False
        if depth == 0 and kind in ("var", "expr") and tok in (ARROW, "function", "class"):
            stop = True
            if kind == "var":
                res["defines"] = True
        if tok == "(" and not stop and (kind == "ctrl" or (depth == 0 and kind in ("var", "expr"))):
            if (re.match(r"[A-Za-z_$]", prev) and prev not in TS_NOT_CALLED and prev2 not in TS_NOT_CALLER) or \
                    prev in (")", "]"):
                res["runs"] = True
        if tok in ("(", "[", "{"):
            opened.append(tok)
        elif tok in (")", "]", "}"):
            opener = {")": "(", "]": "[", "}": "{"}[tok]
            if opener in opened:
                while opened.pop() != opener:
                    pass
            if not opened and tok == "}" and kind in ("decl", "ctrl"):
                start = True
        elif tok == ";" and depth == 0:
            start = True
        prev2, prev = prev, tok
    return res


def ts_imports(code):
    """The module names a TypeScript program imports or requires (import ... from, import "x", import x =
    require("x"), require("x"), import("x")), read where ts_strip finds them, so comments and strings don't count."""
    stripped, out = ts_strip(code), []
    for m in TS_SPEC.finditer(stripped):
        q = m.start(1)
        end = code.find(code[q], q + 1)
        if end != -1 and "\n" not in code[q + 1:end]:
            out.append(code[q + 1:end])
    return out


def outside_code(lang, code):
    """Why a program can't be judged fairly by building it alone (outside code, one platform's calls, embedded files),
    or None."""
    if lang == "go":
        if "//go:embed" in code:
            return "embeds files"
        for path in _go_imports(code):
            if path == "C":
                return "uses cgo"
            if path.split("/")[0] not in GO_STD:
                return f"outside or local package {path}"
    elif lang == "java":
        for name in JAVA_IMPORT.findall(code):
            if not name.startswith(JAVA_JDK):
                return f"outside library {name}"
    elif lang == "rust":
        for name in re.findall(r"^\s*extern\s+crate\s+(\w+)", code, re.M):
            if name not in RUST_ROOTS:
                return f"outside crate {name}"
        if re.search(r"\bos::(?:unix|windows)\b", code):
            return "one platform's calls"
    elif lang == "cpp":
        for name in CPP_INCLUDE.findall(code):
            name = name.strip()
            if name not in CPP_STD and not name.startswith(("bits/", "ext/")):
                return f"header {name} is outside the C++20 library"
        m = CPP_POSIX.search(code)
        if m:
            return f"Linux-only call {m.group(0).rstrip('( ')}"
    elif lang == "typescript":
        for name in ts_imports(code):
            if not (name.startswith("node:") or name in NODE_MODULES):
                return f"outside or local module {name}"
        m = re.search(r"\b(Deno|Bun)\s*\.\s*\w", ts_strip(code))
        if m:
            return f"another runtime's calls ({m.group(1)})"
    return None


def _go_imports(code):
    """The import paths of a Go file (single and grouped declarations), so strings elsewhere are not read as imports."""
    out = []
    for group in re.findall(r"^import\s*\(([^)]*)\)", code, re.M):
        out += re.findall(r'"([^"\n]+)"', group)
    out += re.findall(r'^import\s+(?:[\w.]+\s+)?"([^"\n]+)"', code, re.M)
    return out


def classify(lang, detail, blocks, code=None):
    """("fails" | "not_judged", why) for a build that failed with this compiler output (code: the program, which
    TypeScript's name errors need)."""
    text = detail or ""
    if "build timed out" in text:
        return "not_judged", "build timed out"
    if lang == "typescript":
        return _classify_ts(text, blocks, code)
    if not AT_LINE[lang].search(text):
        return "not_judged", "no program line in the build output: " + _first(text, lang)
    if OUTSIDE[lang].search(text):
        return "not_judged", "outside code, another platform or a newer version: " + _first(text, lang)
    if lang == "rust":
        for root in re.findall(r"(?:crate or module|unresolved import) `(\w+)", text):
            if root not in RUST_ROOTS:
                return "not_judged", f"outside crate {root}"
    if operator.gt(blocks, 1) and NAMES[lang].search(text):
        return "not_judged", "may be one file of several: " + _first(text, lang)
    return "fails", _first(text, lang)


def _first(text, lang):
    """The first compiler line that names the program, else the last line, shortened."""
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    hit = next((x for x in lines if AT_LINE[lang].search(x) or x.startswith("error")), lines[-1] if lines else "")
    if lang == "rust" and hit.startswith("error"):
        at = next((x for x in lines if AT_LINE[lang].search(x)), "")
        hit = f"{hit} {at}".strip()
    return hit[:240]


def _classify_ts(text, blocks, code):
    """classify for TS_SCRIPT's output. Fails on the first error at a line of main.ts that TS_SKIP leaves; a name not
    found fails only a program in one block that defines a function or class of its own (otherwise the name may be
    in another block, or in the code the answer builds on). Errors outside main.ts are the check's own setup."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    setup = [x for x in lines if re.match(r"(?:[^\s:()]+(?:\(\d+,\d+\))?: )?error TS\d+", x)
             and not x.startswith("main.ts")]
    if setup:
        return "not_judged", "the check's own setup: " + setup[0][:200]
    errs = [x for x in lines if AT_LINE["typescript"].match(x)]
    if not errs:
        hit = next((x for x in lines if re.search(r"error", x, re.I)), lines[-1] if lines else "")
        return "not_judged", "no program line in the check output: " + hit[:200]
    real = [x for x in errs if not TS_SKIP.search(x)]
    if not real:
        return "not_judged", "only Node's types, a newer library or module settings: " + errs[0][:200]
    names = [x for x in real if NAMES["typescript"].search(x)]
    if names and (operator.gt(blocks, 1) or not (code is None or ts_shape(code)["defines"])):
        return "not_judged", "may be part of a larger program: " + names[0][:200]
    return "fails", real[0][:240]


def typecheck(code, executor, tc):
    """P.Verdict of type-checking a TypeScript program: main.ts, TS_GLOBALS (as node_env.d.ts) and TS_SCRIPT (as
    ts_check.js) are written into a fresh work folder, and the toolchain's Node runs the script with the toolchain's
    TypeScript package as a build step (on the PC: in the build sandbox, like the other languages' compilers; no file
    has to be installed for it). detail: the script's output, one line per error."""
    with executor.workdir() as wd:
        tmp = os.path.join(wd.path, "tmp")
        os.makedirs(tmp, exist_ok=True)
        wd.write("main.ts", code)
        wd.write(TS_DECLS, TS_GLOBALS)
        wd.write(TS_CHECKER, TS_SCRIPT)
        t0 = time.time()
        r = executor.run(wd, tc.node, P.NODE_PATH_FLAGS + [TS_CHECKER, tc.typescript, "main.ts", TS_DECLS],
                         {"TMPDIR": tmp, "TEMP": tmp, "TMP": tmp}, b"", P.BUILD_TIMEOUT_S, P.BUILD_MEM, phase="build",
                         path_dirs=tc.path_dirs.get("typescript"))
        secs = round(time.time() - t0, 3)
    out = ((r.stdout or b"") + b"\n" + (r.stderr or b"")).decode("utf-8", "replace")[:6000]
    if r.timed_out:
        return P.Verdict(False, "compile_error", [], "build timed out; " + out, secs, 0.0)
    return P.Verdict(r.returncode == 0, "ok" if r.returncode == 0 else "compile_error", [], out, secs, 0.0)


def read_rows(path, indices):
    """{index: row} for these indices of a JSONL file (indices count non-empty lines, as the loop's pools do)."""
    want = set(indices)
    got = {}
    if not want:
        return got
    last = max(want)
    with open(path, encoding="utf-8") as fh:
        idx = 0
        for line in fh:
            if not line.strip():
                continue
            if idx in want:
                got[idx] = json.loads(line)
            idx += 1
            if operator.gt(idx, last):
                break
    return got


class BuildCheck:
    """Verdicts for rows: "builds", "fails", "not_judged", or "none" (no whole program in a checked language)."""

    def __init__(self, cache_dir, executor, toolchain, fingerprint=None, conf=None, log=print):
        conf = conf if isinstance(conf, dict) else {}
        self.dir, self.ex, self.tc, self.fp, self.log = cache_dir, executor, toolchain, fingerprint, log
        self.groups = set(conf.get("groups") or GROUPS)
        self.langs = tuple(x for x in LANGS if x in set(conf.get("languages") or LANGS))
        self.workers = max(1, int(conf.get("workers") or WORKERS))
        self.path = os.path.join(cache_dir, "checked.jsonl")
        self.cache = {}  # key: verdict record, from checked.jsonl (this toolchain only)
        self.older = {}  # key: "builds" or "none" record for the first of these languages (one was added since)
        self.memo = {}  # key: verdict record worked out in this run, kept or not
        self.lock = threading.Lock()
        self.counts = {}
        self.dropped = {}
        self.why = {}
        self.secs = {}
        if os.path.exists(self.path):
            exact = set()
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    langs = tuple(r.get("langs") or LANGS_UNTIL_TS)
                    if r.get("toolchain") != self.fp or not r.get("key"):
                        continue
                    if langs == self.langs:
                        self.cache[r["key"]] = r
                        exact.add(r["key"])
                    elif langs and self.langs[:len(langs)] == langs:
                        # languages were added after these: a fail or not judged stopped the check before them, as it
                        # would now; after builds or none only the added languages are checked (_check)
                        if r.get("verdict") in ("fails", "not_judged"):
                            if r["key"] not in exact:
                                self.cache[r["key"]] = r
                        elif not operator.gt(len((self.older.get(r["key"]) or {}).get("langs") or ()), len(langs)):
                            self.older[r["key"]] = r

    @classmethod
    def for_loop(cls, cache_dir, conf=None, log=print):
        """The coding test's build sandbox and toolchains on the PC; the tools on PATH elsewhere (tests)."""
        if P.WINDOWS:
            return cls(cache_dir, P.SandboxExecutor(), P.Toolchain.windows(), P.toolchain_fingerprint(), conf, log)
        return cls(cache_dir, P.LocalExecutor(), P.Toolchain.local(), None, conf, log)

    def covers(self, src):
        """True when a loop source's fresh rows are checked (its group is one of build_check's groups)."""
        return bool(src) and src.get("group") in self.groups

    def known(self, key):
        return self.memo.get(key) or self.cache.get(key)

    def prefetch(self, path, items):
        """Works out the verdicts of [(row index, key)] not known yet, self.workers builds at once."""
        todo = [(i, k) for i, k in items if k and not self.known(k)]
        if not todo:
            return
        rows = read_rows(path, [i for i, _ in todo])
        if operator.lt(len(todo), 2) or self.workers == 1:
            results = [self._check(k, rows.get(i)) for i, k in todo]
        else:
            with ThreadPoolExecutor(min(self.workers, len(todo))) as pool:
                results = list(pool.map(lambda ik: self._check(ik[1], rows.get(ik[0])), todo))
        for (_, k), res in zip(todo, results):
            self.memo[k] = res

    def verdict(self, source, key, get_row=None):
        """The row's verdict, counted for source; get_row() reads the row only when its key has no verdict yet."""
        hit = self.known(key)
        if hit is None:
            hit = self._check(key, get_row() if get_row else None)
            self.memo[key] = hit
        c = self.counts.setdefault(source, collections.Counter())
        c[hit["verdict"]] += 1
        if hit["verdict"] == "fails":
            self.dropped.setdefault(source, []).append({"key": key, "lang": hit.get("lang"), "why": hit.get("why")})
        elif hit["verdict"] == "not_judged":
            self.why.setdefault(source, collections.Counter())[(hit.get("why") or "").split(":")[0][:80]] += 1
        if hit.get("error") and not hit.get("logged"):
            hit["logged"] = True
            self.log(f"build check: row {key[:10]} not judged ({hit['error']})")
        return hit["verdict"]

    def pick(self, source, path, order, keys, take, taken):
        """Up to take row indices along order whose key is not in taken and whose program doesn't fail to build; their
        keys join taken (the plan's new_keys). Rows are read and built a batch at a time; a row that fails is passed
        over like a used one, so the next row stands in."""
        for d in (self.counts, self.dropped, self.why):
            d.pop(source, None)
        t0 = time.time()
        idx, pos = [], 0
        while operator.lt(len(idx), take) and operator.lt(pos, len(order)):
            need = take - len(idx)
            batch, seen = [], set()
            while operator.lt(len(batch), need + need // 2 + 16) and operator.lt(pos, len(order)):
                i = order[pos]
                pos += 1
                if keys[i] not in taken and keys[i] not in seen:
                    seen.add(keys[i])
                    batch.append(i)
            self.prefetch(path, [(i, keys[i]) for i in batch])
            for i in batch:
                if not operator.lt(len(idx), take):
                    break
                if keys[i] in taken or self.verdict(source, keys[i]) == "fails":
                    continue
                taken.add(keys[i])
                idx.append(i)
        self.secs[source] = round(time.time() - t0, 1)
        return idx

    def _check(self, key, row):
        """The verdict record of one row (never raises: a fault leaves the row not judged, and is not cached). A row
        whose cached verdict covers the first of these languages ("builds" or "none") is checked in the rest only."""
        prior = self.older.get(key) or {}
        res = {"key": key, "toolchain": self.fp, "langs": list(self.langs), "verdict": prior.get("verdict") or "none",
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        if prior.get("lang"):
            res["lang"] = prior["lang"]
        keep = True
        try:
            if row is None:
                raise LookupError("row not found in its pool")
            for lang, code, blocks in programs(row, self.langs[len(prior.get("langs") or ()):]):
                why = outside_code(lang, code)
                if why:
                    res.update(verdict="not_judged", lang=lang, why=why)
                    break
                t0 = time.time()
                if lang == "typescript":
                    v = typecheck(code, self.ex, self.tc)
                else:
                    v = P.judge(lang, code, [], self.ex, self.tc)
                res["build_s"] = round(time.time() - t0, 1)
                if v.ok:
                    res.update(verdict="builds", lang=lang)
                    continue
                verdict, why = classify(lang, v.detail, blocks, code)
                res.update(verdict=verdict, lang=lang, why=why)
                # may pass another time
                keep = not why.startswith(("build timed out", "no program line", "the check's own setup"))
                break
        except Exception as exc:  # noqa: BLE001  (a fault in the check never stops a plan)
            res.update(verdict="not_judged", why="check error", error=f"{type(exc).__name__}: {exc}"[:300])
            keep = False
        if keep:
            with self.lock:
                self.cache[key] = res
                os.makedirs(self.dir, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res) + "\n")
        return res

    def summary(self, source):
        c = self.counts.get(source) or {}
        return {"built": c.get("builds", 0), "failed": c.get("fails", 0), "not_judged": c.get("not_judged", 0),
                "no_program": c.get("none", 0), "seconds": self.secs.get(source, 0),
                "not_judged_why": dict(self.why.get(source) or {}), "dropped": list(self.dropped.get(source) or [])}

    def report(self):
        return {n: self.summary(n) for n in sorted(self.counts)}

    def line(self, source):
        s = self.summary(source)
        return (f"build check {source}: {s['built']} whole programs built, {s['failed']} failed to build (passed "
                f"over, the next rows stand in), {s['not_judged']} not judged, {s['no_program']} rows without a whole "
                f"{'/'.join(self.langs)} program; {s['seconds']:g} s")


def main():
    """Dry run on a pool: python anneal/buildcheck.py POOL_TRAIN_JSONL CACHE_DIR [LIMIT]. Builds the whole programs of
    the first LIMIT rows (default 40) that have one, prints each verdict, and caches them like the plan does."""
    path, cache_dir = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if operator.gt(len(sys.argv), 3) else 40
    from anneal.rowkeys import row_key
    bc = BuildCheck.for_loop(cache_dir)
    picked = []
    with open(path, encoding="utf-8") as fh:
        idx = 0
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if programs(row):
                picked.append((idx, row_key(row)))
                if not operator.lt(len(picked), limit):
                    break
            idx += 1
    t0 = time.time()
    bc.prefetch(path, picked)
    for _, key in picked:
        v = bc.verdict("dry", key)
        hit = bc.known(key) or {}
        print(f"{v:10s} {hit.get('lang') or '':5s} {key[:10]} {(hit.get('why') or hit.get('error') or '')[:150]}")
    print("BUILD CHECK DRY RUN DONE: " + json.dumps({k: v for k, v in bc.summary("dry").items() if k != "dropped"})
          + f" in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
