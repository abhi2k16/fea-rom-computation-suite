class Var:
    """A number that remembers how it was computed."""
    def __init__(self, value, parents=()):
        self.value, self.parents, self.grad = value, parents, 0.0
    def __add__(a, b):
        b = var(b); return Var(a.value + b.value, ((a, 1.0), (b, 1.0)))
    def __mul__(a, b):
        b = var(b); return Var(a.value * b.value, ((a, b.value), (b, a.value)))
    def __pow__(a, n):
        return Var(a.value ** n, ((a, n * a.value ** (n - 1)),))
    __radd__, __rmul__ = __add__, __mul__
    def __neg__(a): return a * -1.0
    def __sub__(a, b): return a + var(b) * -1.0
    def __rsub__(a, b): return var(b) + a * -1.0
    def __truediv__(a, b): return a * var(b) ** -1

def var(x):
    return x if isinstance(x, Var) else Var(float(x))

def backward(out):
    """Derivative of `out` with respect to every number it was computed from."""
    order, seen, todo = [], set(), [(out, False)]
    while todo:
        v, done = todo.pop()
        if done:
            order.append(v)
        elif id(v) not in seen:
            seen.add(id(v)); todo.append((v, True))
            todo += [(p, False) for p, _ in v.parents]
    for v in order:
        v.grad = 0.0
    out.grad = 1.0
    for v in reversed(order):
        for p, slope in v.parents:
            p.grad += slope * v.grad
