x, y = Var(2.0), Var(3.0)
f = x * y + x ** 2
backward(f)
print("f =", f.value, "  df/dx =", x.grad, "  df/dy =", y.grad)
