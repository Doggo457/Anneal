"""Build check for fresh code rows (10 Dec 2026, my call after round 6's coding-test Go drop).

A fresh row from a code source (experiments/loop.yaml build_check: groups) whose answer is a whole program in Go,
Rust, C++ or Java is built with the coding test's own compilers and flags (anneal/polyglot.py build_plan, in the
test's build sandbox on the PC); nothing is run. The loop's plan (scripts/loop.py) hands such a row out only if its
program builds or the check can't judge it fairly. A row that fails is passed over like a used row and the next row
stands in, so a round still gets all its fresh rows; it is not marked used, and stays passed over in later rounds.

Not judged (the row is kept): programs that need outside libraries, modules or headers, use one platform's calls,
need a newer language version than the test's compilers, embed files, or may be one file of several. Snippets, other
languages and every row carried over from earlier rounds are never checked. A failure counts only when the compiler
points at a line of the program.

Verdicts are cached by row key and toolchain in checked.jsonl in the cache folder, so a row is built once.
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

LANGS = ("go", "rust", "cpp", "java")
GROUPS = ("code",)
WORKERS = 4  # builds at once: the plan runs between rounds, when nothing else is building
TAGS = {"go": {"go", "golang"}, "rust": {"rust", "rs"}, "cpp": {"cpp", "c++", "cc", "cxx"}, "java": {"java"}}
# "c" blocks are left out: C built as C++ fails for C's reasons, not the program's
MAIN = {"go": (re.compile(r"^package main\b", re.M), re.compile(r"\bfunc main\s*\(\s*\)")),
        "rust": (re.compile(r"\bfn main\s*\(\s*\)"),),
        "cpp": (re.compile(r"\b(?:int|signed)\s+main\s*\("),),
        "java": (re.compile(r"\bstatic\s+void\s+main\s*\("),)}
# where the compiler names a line of the program: a failure without one is the build's fault, not the program's
AT_LINE = {"go": re.compile(r"main\.go:\d+:\d+"), "rust": re.compile(r"main\.rs:\d+:\d+"),
           "cpp": re.compile(r"main\.cpp:\d+:\d+: (?:fatal )?error"), "java": re.compile(r"\.java:\d+: error")}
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
         "java": re.compile(r"cannot find symbol")}


def lang_blocks(answer, lang):
    """The non-empty fenced blocks of the answer tagged with this language."""
    return [b for t, b in P.code_blocks(answer) if t in TAGS[lang] and b.strip()]


def programs(row, langs=LANGS):
    """[(lang, code, blocks)] of the whole programs in a row's answer: per language, the block the coding test would
    take (the last one at least 60% as long as the longest), when it has an entry point; blocks = that language's
    block count."""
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
        if all(rx.search(code) for rx in MAIN[lang]):
            out.append((lang, code, len(blocks)))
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
    return None


def _go_imports(code):
    """The import paths of a Go file (single and grouped declarations), so strings elsewhere are not read as imports."""
    out = []
    for group in re.findall(r"^import\s*\(([^)]*)\)", code, re.M):
        out += re.findall(r'"([^"\n]+)"', group)
    out += re.findall(r'^import\s+(?:[\w.]+\s+)?"([^"\n]+)"', code, re.M)
    return out


def classify(lang, detail, blocks):
    """("fails" | "not_judged", why) for a build that failed with this compiler output."""
    text = detail or ""
    if "build timed out" in text:
        return "not_judged", "build timed out"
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
        self.memo = {}  # key: verdict record worked out in this run, kept or not
        self.lock = threading.Lock()
        self.counts = {}
        self.dropped = {}
        self.why = {}
        self.secs = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if r.get("toolchain") == self.fp and r.get("key") and tuple(r.get("langs") or LANGS) == self.langs:
                        self.cache[r["key"]] = r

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
        """The verdict record of one row (never raises: a fault leaves the row not judged, and is not cached)."""
        res = {"key": key, "toolchain": self.fp, "langs": list(self.langs), "verdict": "none",
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        keep = True
        try:
            if row is None:
                raise LookupError("row not found in its pool")
            for lang, code, blocks in programs(row, self.langs):
                why = outside_code(lang, code)
                if why:
                    res.update(verdict="not_judged", lang=lang, why=why)
                    break
                t0 = time.time()
                v = P.judge(lang, code, [], self.ex, self.tc)
                res["build_s"] = round(time.time() - t0, 1)
                if v.ok:
                    res.update(verdict="builds", lang=lang)
                    continue
                verdict, why = classify(lang, v.detail, blocks)
                res.update(verdict=verdict, lang=lang, why=why)
                keep = not why.startswith(("build timed out", "no program line"))  # may pass another time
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
