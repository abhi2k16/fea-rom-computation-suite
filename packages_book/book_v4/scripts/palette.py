# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""palette.py -- colours of the drawings in the book (sketches, geometries, meshes).  Plots of results keep their own colours."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

# one meaning per colour in all chapters
UPPER, LOWER = "#3fa7dc", "#ffc84a"                                            # upper and lower arm
FIBRE_C, RESIN_C = "#6480ea", "#ffe08a"                                        # fibre, epoxy
PLATE, STEEL, LEVER = "#45c0a5", "#8b93a7", "#b79be0"                          # plate of the joint, tube; clamps, rollers, bolt; lever
RED, LOAD, CRACK = "#e3203a", "#12904a", "#ff8a1f"                             # cracks at the start and bonds; loads; grown crack
PLIES = {0: "#3fa7dc", 45: "#ffc84a", 90: "#c3a2f5", -45: "#6fcf6a"}
INK, FRAME = "#2b3550", "#d81b9a"                                              # element edges; frame around an enlarged region
SIZES = ["#b58cf5", "#6fb0ff", "#45d3cc", "#a5e874", "#fff06b"]                # small to large elements
PINK = "#f0739a"
DAMPER = "#ff8a1f"                                                            # damper in the sketches of springs and dampers
