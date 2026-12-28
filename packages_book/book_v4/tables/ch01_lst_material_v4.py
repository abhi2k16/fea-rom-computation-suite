import numpy as np

class Ballast:
    """Bed that cannot pull and touches after the settlement `gap`."""
    def __init__(self, k, gap=0.0):
        self.k, self.gap = k, gap
    def response(self, u):               # u: deflection, upwards
        depth = -u - self.gap
        return (self.k * depth, self.k) if depth > 0 else (0.0, 0.0)
