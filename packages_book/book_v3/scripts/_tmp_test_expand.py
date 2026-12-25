import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_html import load_simple_macros, expand_zero_arg_macros

macros = load_simple_macros()
tex = (
    r"which are \cbtExMomA, \cbtExMomB, \cbtExMomC{} and \cbtExMomD{} "
    r"for $c=\cbtExHeavyC$. Its second moment is $c^2/k=\cbtExMomRedC$ "
    r"against $m_2=\cbtExMomC$; the difference $-1/k^2$. "
    r"Bound \cbtMathBtBound and inside $\cbtMathBtBound$."
)
out = expand_zero_arg_macros(tex, macros)
print(out)
assert "$m_2=$8$$" not in out, "still nested dollars"
assert "$m_2=8$" in out, out
assert "$c=3$" in out
assert r"$3.8\times10^{-10}$" in out
assert r"3.8\times10^{-10}" in out  # unwrapped inside math
print("OK")
