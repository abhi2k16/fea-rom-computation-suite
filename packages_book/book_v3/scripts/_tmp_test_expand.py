"""Diagnose math-mode state at \\cbtExMomA in ch09."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_html import (
    BOOK,
    _MATH_ENVS,
    load_simple_macros,
    strip_comments,
)

macros = load_simple_macros()
names = sorted(macros, key=len, reverse=True)
import re
pattern = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(\{\})?")

tex = strip_comments((BOOK / "chapters/ch09.tex").read_text(encoding="utf-8"))
s = tex
i, n = 0, len(s)
in_inline = False
in_display = False
math_env = None
last_open = None

def in_math():
    return in_inline or in_display or math_env is not None

while i < n:
    if s[i] == "\\" and i + 1 < n:
        nxt = s[i + 1]
        if nxt in "$%&#_{}":
            i += 2
            continue
        if s.startswith(r"\begin{", i):
            close = s.find("}", i + 7)
            if close > i:
                env = s[i + 7 : close]
                i = close + 1
                if env in _MATH_ENVS:
                    math_env = env
                    last_open = ("begin", env, i)
                continue
        if s.startswith(r"\end{", i):
            close = s.find("}", i + 5)
            if close > i:
                env = s[i + 5 : close]
                i = close + 1
                if math_env == env:
                    math_env = None
                continue
        if s.startswith(r"\[", i) and (i == 0 or s[i - 1] != "\\"):
            in_display = True
            last_open = ("[", i, repr(s[max(0, i - 20) : i + 20]))
            print("OPEN display", last_open)
            i += 2
            continue
        if s.startswith(r"\]", i) and (i == 0 or s[i - 1] != "\\"):
            in_display = False
            i += 2
            continue
        if s.startswith(r"\(", i) and (i == 0 or s[i - 1] != "\\"):
            in_inline = True
            last_open = ("(", i)
            i += 2
            continue
        if s.startswith(r"\)", i) and (i == 0 or s[i - 1] != "\\"):
            in_inline = False
            i += 2
            continue
        m = pattern.match(s, i)
        if m and m.group(1) == "cbtExMomA":
            print("at cbtExMomA: inline", in_inline, "display", in_display, "env", math_env)
            print("last_open", last_open)
            print("context:", repr(s[max(0, i - 80) : i + 40]))
            i = m.end()
            continue
        if m:
            i = m.end()
            continue
        i += 1
        continue
    if s[i] == "$":
        if s.startswith("$$", i):
            in_display = not in_display
            if in_display:
                last_open = ("$$", i)
            i += 2
            continue
        in_inline = not in_inline
        if in_inline:
            last_open = ("$", i, repr(s[max(0, i - 40) : i + 40]))
        i += 1
        continue
    i += 1

print("end state", in_inline, in_display, math_env, last_open)
