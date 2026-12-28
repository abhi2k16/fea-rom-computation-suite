import numpy as np

class Ballast:
    """Pressure (N/m) of a bed that cannot pull; it touches the rail after the settlement `gap`."""
    def __init__(self, k, gap=0.0):
        self.k, self.gap = k, gap
    def response(self, u):                                   # u: deflection, positive upwards
        depth = -u - self.gap
        return (self.k * depth, self.k) if depth > 0 else (0.0, 0.0)
