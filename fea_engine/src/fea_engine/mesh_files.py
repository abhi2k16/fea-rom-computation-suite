# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Read mesh files of other programs, with their named sets, without any extra package.

========================  ==========================================================================================
Abaqus ``.inp``           nodes, elements, node and element sets, parts and instances (moved and turned), ``*INCLUDE``
Gmsh ``.msh``             text formats 2.2 and 4.1; physical groups become sets
Ansys ``.cdb``/``.inp``   text files written by CDWRITE: NBLOCK, EBLOCK (SOLID), CMBLOCK (components), ``material_<n>`` sets
========================  ==========================================================================================

``read_mesh_file(path, dim)`` returns a ``Mesh``, or a ``MultiBlockMesh`` if the file mixes shapes.  Named node groups are in
``mesh.node_sets``, element groups in ``mesh.element_sets``.  Groups on edges or faces (elements of lower dimension than ``dim``)
become node sets, ready for loads and supports.  Elements without a counterpart in this package are left out with a warning.

Not read: materials, sections, surfaces, loads and boundary conditions.  Commands that generate nodes or elements inside the file
(``*NGEN``, ``*ELGEN``, ...) raise an error, because the mesh would be incomplete.

References (methods in this module are adopted from)
----------------------------------------------------
- Abaqus Keywords Reference Guide (input file syntax, element node numbering).
- Gmsh Reference Manual, chapter "File formats" (MSH 2.2 and 4.1), Geuzaine & Remacle (2009) IJNME 79:1309.
- Ansys Mechanical APDL Programmer's Reference, chapter "The CDWRITE file format" (NBLOCK, EBLOCK, CMBLOCK).
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from .mesh import Mesh, MultiBlockMesh

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["read_mesh_file", "UnsupportedMeshFile", "IncompleteMeshFile"]

_DIM = {"line2": 1, "tri3": 2, "quad4": 2, "tri6": 2, "quad8": 2, "tet4": 3, "hex8": 3, "tet10": 3, "hex20": 3}


class UnsupportedMeshFile(ValueError):
    """The file is of a kind this reader does not know (another format, a binary file)."""


class IncompleteMeshFile(UnsupportedMeshFile):
    """The file makes nodes or elements by commands, so any reader of its tables would return only a part of the mesh."""


# ------------------------------------------------------------------------------------------------ common part
class _Raw:
    """Nodes, cells and sets with the numbers of the file.  ``cells``: ``(shape, dimension, element number, node numbers)``."""

    def __init__(self):
        self.nodes, self.cells, self.node_sets, self.element_sets, self.skipped = {}, [], {}, {}, Counter()

    def build(self, dim, path):
        if dim not in (1, 2, 3):
            raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
        if self.skipped:
            warnings.warn(f"{path}: left out, no such element in this package: "
                          + ", ".join(f"{n} x {t}" for t, n in sorted(self.skipped.items())), stacklevel=4)
        kept, lower = {}, {}
        for shape, number, conn in self.cells:
            if _DIM[shape] == dim:
                kept.setdefault(shape, []).append((number, conn))
            else:
                lower[number] = conn
        if not kept:
            raise RuntimeError(f"{path}: no element of dimension {dim} (shapes in the file: {sorted({c[0] for c in self.cells})})")
        used = sorted({n for block in kept.values() for _, conn in block for n in conn})
        missing = [n for n in used if n not in self.nodes]
        if missing:
            raise ValueError(f"{path}: node {missing[0]} is used by an element but not defined")
        new = {n: i for i, n in enumerate(used)}
        x = np.array([self.nodes[n] for n in used], float)
        if dim < 3 and np.ptp(x[:, dim:], axis=0).max() > 1e-9 * max(np.ptp(x, axis=0).max(), 1e-300):
            warnings.warn(f"{path}: the mesh is not flat; the coordinates beyond the first {dim} are dropped", stacklevel=4)
        blocks = {s: np.array([[new[n] for n in conn] for _, conn in b]) for s, b in kept.items()}
        at = {number: (s, i) for s, b in kept.items() for i, (number, _) in enumerate(b)}
        one = next(iter(blocks)) if len(blocks) == 1 else None
        mesh = Mesh(x[:, :dim], blocks[one], dim=dim) if one else MultiBlockMesh(x[:, :dim], blocks, dim=dim)
        points, empty = {k: set(v) for k, v in self.node_sets.items()}, []
        for name, numbers in self.element_sets.items():
            here = {}
            for e in numbers:
                if e in at:
                    here.setdefault(at[e][0], []).append(at[e][1])
            if here:
                mesh.add_element_set(name, here[one] if one else here)
            on = {n for e in numbers if e in lower for n in lower[e]}
            if on and not here:                                                       # a group of edges or faces
                points.setdefault(name, set()).update(on)
            elif not here:
                empty.append(name)
        for name, numbers in points.items():
            ids = [new[n] for n in numbers if n in new]
            if ids:
                mesh.add_node_set(name, ids)
            else:
                empty.append(name)
        if empty:
            warnings.warn(f"{path}: sets without anything in this mesh: {', '.join(sorted(empty))}", stacklevel=4)
        return mesh


def read_mesh_file(path, dim):
    """Read an Abaqus, Gmsh or Ansys text file (chosen by content); ``dim``: 1, 2 or 3, the dimension of the elements to keep."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(200000)
    text = head.decode("latin-1")
    if text.lstrip().startswith("$MeshFormat"):
        raw = _gmsh(path)
    elif re.search(r"^\s*\*(node|part|include)\b", text, re.I | re.M):
        raw = _abaqus(path)
    elif re.search(r"^\s*nblock\s*,", text, re.I | re.M):
        raw = _ansys(path)
    else:
        raise UnsupportedMeshFile(f"{path}: not an Abaqus, Gmsh or Ansys text file")
    return raw.build(dim, path.name)


# ------------------------------------------------------------------------------------------------------ Abaqus
_ABAQUS = ((r"D?C3D(4|8|10|20)(?!\d)", {4: "tet4", 8: "hex8", 10: "tet10", 20: "hex20"}),
           (r"(?:CPS|CPEG|CPE|CAX|CGAX|DC2D|DCAX|M3D|R3D|SFM3D|DS|S)(3|4|6|8)(?!\d)", {3: "tri3", 4: "quad4", 6: "tri6", 8: "quad8"}),
           (r"STRI(3|65)", {3: "tri3", 65: "tri6"}), (r"(?:T[23]D|R2D|RAX|DC1D)(2)(?!\d)", {2: "line2"}), (r"B[23]([13])", {1: "line2", 3: "line2"}))
_INCOMPLETE = {"NGEN", "NFILL", "NCOPY", "NMAP", "ELGEN", "ELCOPY", "SYSTEM"}


def _abaqus_shape(kind):
    for pattern, shapes in _ABAQUS:
        m = re.match(pattern, kind)
        if m:
            return shapes[int(m.group(1))]
    return None


def _abaqus_blocks(path):
    """``(keyword, options, data lines)`` of a file and the files it includes."""
    key, options, data = None, {}, []
    lines = path.read_text(encoding="latin-1").splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if not s or s.startswith("**"):
            continue
        if not s.startswith("*"):
            data.append(s)
            continue
        while s.endswith(",") and i < len(lines):                                 # a keyword line may continue
            s, i = s + lines[i].strip(), i + 1
        if key:
            yield key, options, data
        parts = [p.strip() for p in s[1:].split(",")]
        key, data, options = " ".join(parts[0].upper().split()), [], {}
        for p in filter(None, parts[1:]):
            k, _, v = p.partition("=")
            options[k.strip().upper()] = v.strip().strip('"')
        if key == "INCLUDE":
            yield from _abaqus_blocks(path.parent / options["INPUT"])
            key = None
    if key:
        yield key, options, data


class _Part:
    def __init__(self):
        self.nodes, self.cells, self.nsets, self.elsets, self.skipped = {}, [], {}, {}, Counter()

    def group(self, sets, name):
        """The list stored under ``name`` (capital letters do not matter); new if needed."""
        for k in sets:
            if k.upper() == name.upper():
                return sets[k]
        return sets.setdefault(name, [])


def _members(data, generate, known):
    """Numbers of a set given as lists, ranges or names of other sets."""
    out = []
    for line in data:
        v = [t.strip().strip('"') for t in line.split(",") if t.strip()]
        if generate:
            a, b, c = (int(t) for t in (v + ["1"])[:3])
            out += range(a, b + 1, c)
        else:
            for t in v:
                out += [int(t)] if re.fullmatch(r"\d+", t) else known(t)
    return out


def _turned(x, data):
    """Coordinates of an instance: moved, then turned about an axis given by two points and an angle."""
    v = [[float(t) for t in line.split(",") if t.strip()] for line in data]
    if v:
        x = x + np.array((v[0] + [0.0] * 3)[:3])
    if len(v) > 1:
        a, b, angle = np.array(v[1][:3]), np.array(v[1][3:6]), np.radians(v[1][6])
        n = (b - a) / np.linalg.norm(b - a)
        r = x - a
        x = a + r * np.cos(angle) + np.cross(n, r) * np.sin(angle) + np.outer(r @ n, n) * (1 - np.cos(angle))
    return x


def _abaqus(path):
    top = _Part()
    parts, instances, here, late = {}, {}, top, []
    for key, opt, data in _abaqus_blocks(path):
        if key in _INCOMPLETE:
            raise IncompleteMeshFile(f"{path}: *{key} creates nodes or elements while the file is read; export the finished mesh instead")
        if key == "PART":
            here = parts[opt["NAME"].upper()] = _Part()
        elif key == "INSTANCE":
            here = _Part()
            instances[opt["NAME"]] = (here, opt.get("PART", "").upper(), data)
        elif key in ("END PART", "END INSTANCE"):
            here = top
        elif key == "NODE":
            ids = []
            for line in data:
                v = line.split(",")
                ids.append(int(v[0]))
                here.nodes[ids[-1]] = ([float(t) if t.strip() else 0.0 for t in v[1:4]] + [0.0] * 3)[:3]
            if "NSET" in opt:
                here.group(here.nsets, opt["NSET"]).extend(ids)
        elif key == "ELEMENT":
            kind = opt.get("TYPE", "").upper()
            shape, rows, more = _abaqus_shape(kind), [], False
            count = None if shape is None else int(re.search(r"\d+$", shape).group())
            for line in data:
                v = [int(t) for t in line.split(",") if t.strip()]
                rows = rows[:-1] + [rows[-1] + v] if more else rows + [v]
                more = len(rows[-1]) < 1 + count if count else line.endswith(",")
            if shape is None:
                here.skipped[kind] += len(rows)
            else:
                if any(len(r) != 1 + count for r in rows):
                    raise ValueError(f"{path}: an element of type {kind} does not have {count} nodes")
                here.cells += [(shape, r[0], r[1:]) for r in rows]
            if "ELSET" in opt:
                here.group(here.elsets, opt["ELSET"]).extend(r[0] for r in rows)
        elif key in ("NSET", "ELSET") and key in opt:
            late.append((key, opt, data, here))                                    # may name sets that follow
    # sets of parts and instances first, then those of the assembly, which can refer to an instance
    model, out = {}, _Raw()

    def fill(owner, key, opt, data):
        sets = owner.nsets if key == "NSET" else owner.elsets
        if key == "NSET" and "ELSET" in opt:
            chosen = set(owner.group(owner.elsets, opt["ELSET"]))
            numbers = [n for _, e, conn in owner.cells if e in chosen for n in conn]
        else:
            numbers = _members(data, "GENERATE" in opt, lambda name: owner.group(sets, name))
        owner.group(sets, opt[key]).extend(numbers)
    for key, opt, data, owner in late:
        if owner is not top or not instances:
            fill(owner, key, opt, data)
    if not instances:
        copies = {"": top} if top.nodes else {k: v for k, v in parts.items()}
    else:
        copies = {}
        for name, (own, part, data) in instances.items():
            src = parts.get(part, own)
            c = _Part()
            c.cells, c.skipped = src.cells + (own.cells if src is not own else []), src.skipped
            c.nsets, c.elsets = dict(src.nsets), dict(src.elsets)
            nodes = dict(src.nodes) if src is own else {**src.nodes, **own.nodes}
            c.nodes = dict(zip(nodes, _turned(np.array(list(nodes.values())), data))) if nodes else {}
            copies[name] = c
        if top.nodes:
            copies[""] = top                                                    # reference points and the like
    alone = sum(bool(c.cells) for c in copies.values()) == 1
    for name, c in copies.items():
        model[name.upper()] = c
        out.nodes.update({(name, n): x for n, x in c.nodes.items()})
        out.cells += [(s, (name, e), [(name, n) for n in conn]) for s, e, conn in c.cells]
        out.skipped += c.skipped
        for sets, target in ((c.nsets, out.node_sets), (c.elsets, out.element_sets)):
            for k, v in sets.items():
                target.setdefault(k if alone or not name else f"{name}.{k}", []).extend((name, i) for i in v)
        if instances and name and c.cells:
            out.element_sets.setdefault(name, []).extend((name, e) for _, e, _ in c.cells)
    if instances:
        spelled = {n.upper(): n for n in copies}
        for key, opt, data, owner in late:
            if owner is top:
                inst = opt.get("INSTANCE", "").upper()
                if inst not in model:
                    continue
                target = out.node_sets if key == "NSET" else out.element_sets
                src = model[inst]

                def known(name):                                                # another set of the instance or of the assembly
                    for k, v in (src.nsets if key == "NSET" else src.elsets).items():
                        if k.upper() == name.upper():
                            return v
                    joined.extend(i for k, v in target.items() if k.upper() == name.upper() for i in v)
                    return []
                joined = []
                numbers = _members(data, "GENERATE" in opt, known)
                target.setdefault(opt[key], []).extend([(spelled[inst], i) for i in numbers] + joined)
    return out


# -------------------------------------------------------------------------------------------------------- Gmsh
_GMSH = {1: "line2", 2: "tri3", 3: "quad4", 4: "tet4", 5: "hex8", 9: "tri6", 11: "tet10", 16: "quad8", 17: "hex20"}
_GMSH_OTHER = {6: "prism (6 nodes)", 7: "pyramid (5 nodes)", 8: "line (3 nodes)", 10: "quadrilateral (9 nodes)", 12: "hexahedron (27 nodes)",
               13: "prism (18 nodes)", 14: "pyramid (14 nodes)", 18: "prism (15 nodes)", 19: "pyramid (13 nodes)"}
_GMSH_ORDER = {"tet10": [0, 1, 2, 3, 4, 5, 6, 7, 9, 8], "hex20": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]}


def _gmsh(path):
    sections, name = {}, None
    with open(path, "rb") as f:
        first = [f.readline() for _ in range(2)][1].split()
    if first[1] != b"0" or first[0] not in (b"2.2", b"4.1"):
        raise UnsupportedMeshFile(f"{path}: only text files of the formats 2.2 and 4.1 can be read, this is {first[0].decode()}"
                                  f"{' (binary)' if first[1] != b'0' else ''}; in Gmsh use File > Export with 'Version 4 ASCII'")
    for line in path.read_text(encoding="latin-1").splitlines():
        s = line.strip()
        if s.startswith("$End"):
            name = None
        elif s.startswith("$"):
            name = s[1:]
            sections.setdefault(name, [])
        elif name and s:
            sections[name].append(s)
    if "PartitionedEntities" in sections:
        raise UnsupportedMeshFile(f"{path}: partitioned meshes are not supported")
    names = {}
    for line in sections.get("PhysicalNames", [])[1:]:
        d, tag, label = line.split(None, 2)
        names[int(d), int(tag)] = label.strip().strip('"')
    out, seen = _Raw(), {}

    def add(kind, number, conn, groups):
        shape = _GMSH.get(kind)
        if shape is None:
            if kind == 15:                                                      # a point: only its group matters
                for g in groups:
                    out.node_sets.setdefault(names.get((0, g), f"point_{g}"), []).extend(conn)
            else:
                out.skipped[_GMSH_OTHER.get(kind, f"Gmsh type {kind}")] += 1
            return
        conn = [conn[i] for i in _GMSH_ORDER[shape]] if shape in _GMSH_ORDER else conn
        same = tuple(conn)
        if same in seen:                                                         # format 2.2 repeats an element for each of its groups
            number = seen[same]
        else:
            seen[same] = number
            out.cells.append((shape, number, conn))
        for g in groups:
            label = names.get((_DIM[shape], g), f"{('point', 'line', 'surface', 'volume')[_DIM[shape]]}_{g}")
            out.element_sets.setdefault(label, []).append(number)
    if first[0] == b"2.2":
        for line in sections["Nodes"][1:]:
            v = line.split()
            out.nodes[int(v[0])] = [float(t) for t in v[1:4]]
        for line in sections["Elements"][1:]:
            v = [int(t) for t in line.split()]
            add(v[1], v[0], v[3 + v[2]:], [v[3]] if v[2] and v[3] else [])
        return out
    groups = {}
    if "Entities" in sections:
        rows = [r.split() for r in sections["Entities"]]
        i = 1
        for d, n in enumerate(int(t) for t in rows[0]):
            for v in rows[i:i + n]:
                k = 4 if d == 0 else 7                                            # point: tag x y z; others: tag and a box
                groups[d, int(v[0])] = [abs(int(t)) for t in v[k + 1:k + 1 + int(v[k])]]
            i += n
    rows, i = sections["Nodes"], 1
    for _ in range(int(rows[0].split()[0])):
        n = int(rows[i].split()[3])
        for a, b in zip(rows[i + 1:i + 1 + n], rows[i + 1 + n:i + 1 + 2 * n]):
            out.nodes[int(a)] = [float(t) for t in b.split()[:3]]
        i += 1 + 2 * n
    rows, i = sections["Elements"], 1
    for _ in range(int(rows[0].split()[0])):
        d, entity, kind, n = (int(t) for t in rows[i].split())
        for line in rows[i + 1:i + 1 + n]:
            v = [int(t) for t in line.split()]
            add(kind, v[0], v[1:], groups.get((d, entity), []))
        i += 1 + n
    return out


# ------------------------------------------------------------------------------------------------------- Ansys
_PLANE = {42, 55, 77, 82, 162, 182, 183, 63, 93, 181, 281, 41, 131, 132}                      # flat elements and shells
_SOLID = {5, 45, 46, 62, 64, 65, 69, 70, 72, 73, 87, 90, 92, 95, 98, 185, 186, 187, 190, 226, 227, 278, 279, 285, 291}
_LINE = {1, 3, 4, 8, 10, 11, 33, 180, 188}


def _ansys_shape(kind, n):
    """Shape and node numbers of an element; bricks and quadrilaterals with repeated nodes are tetrahedra and triangles."""
    k = len(n)
    if kind in _LINE and k >= 2:
        return "line2", n[:2]
    if kind in _PLANE:
        if k == 3 or (k == 4 and n[2] == n[3]):
            return "tri3", n[:3]
        if k == 8 and n[2] == n[3]:
            return "tri6", [n[0], n[1], n[2], n[4], n[5], n[7]]
        return {4: "quad4", 6: "tri6", 8: "quad8"}.get(k), n
    if kind in _SOLID:
        if k in (8, 20) and n[2] == n[3] and len(set(n[4:8])) == 1:
            return ("tet4", n[:3] + n[4:5]) if k == 8 else ("tet10", n[:3] + n[4:5] + [n[8], n[9], n[11], n[16], n[17], n[18]])
        if k in (8, 20) and len(set(n[:8])) == 8:
            return "hex8" if k == 8 else "hex20", n
        return ({4: "tet4", 10: "tet10"}.get(k) if len(set(n)) == k else None), n
    return None, n


def _ansys(path):
    out, kinds, lines = _Raw(), {}, path.read_text(encoding="latin-1").splitlines()
    i = 0

    def widths(fmt):
        """``(3i9,6e21.13e3)`` -> widths of the integers and of the numbers."""
        return [(int(n or 1), int(w)) for n, w in re.findall(r"(\d*)[ie](\d+)", fmt.lower().split("e3)")[0])]
    while i < len(lines):
        word = [t.strip() for t in lines[i].split("!")[0].split(",")]
        key = word[0].upper()
        i += 1
        if key == "ET" and len(word) > 2:
            m = re.search(r"\d+$", word[2])
            if m and word[1].isdigit():
                kinds[int(word[1])] = int(m.group())
        elif key == "ETBLOCK":                                                  # table of the element types, newer files
            i += 1
            while (v := lines[i].split()) and v[0] != "-1":
                kinds[int(v[0])] = int(v[1])
                i += 1
        elif key == "NBLOCK":
            (ni, wi), (_, wx) = widths(lines[i])[:2]
            i += 1
            while not re.match(r"\s*(N,|-1)", lines[i]):
                s = lines[i].rstrip()
                x = [float(s[a:a + wx]) for a in range(ni * wi, len(s), wx)][:3]          # trailing zeros are not written
                out.nodes[int(s[:wi])] = x + [0.0] * (3 - len(x))
                i += 1
        elif key == "EBLOCK":
            if len(word) < 3 or word[2].upper() != "SOLID":
                raise UnsupportedMeshFile(f"{path}: only EBLOCK with the SOLID option is supported")
            w = widths(lines[i])[0][1]
            i += 1
            while True:
                v = [int(lines[i][a:a + w]) for a in range(0, len(lines[i].rstrip()), w)]
                i += 1
                if v[0] == -1:
                    break
                while len(v) < 11 + v[8]:
                    v += [int(lines[i][a:a + w]) for a in range(0, len(lines[i].rstrip()), w)]
                    i += 1
                mat, kind, number, conn = v[0], kinds.get(v[1], 0), v[10], v[11:11 + v[8]]
                shape, conn = _ansys_shape(kind, conn)
                if shape is None:
                    out.skipped[f"type {kind} with {len(set(conn))} different nodes"] += 1
                    continue
                out.cells.append((shape, number, conn))
                out.element_sets.setdefault(f"material_{mat}", []).append(number)
        elif key == "CMBLOCK":
            count, w = int(word[3]), widths(lines[i])[0][1]
            i += 1
            v = []
            while len(v) < count:
                v += [int(lines[i][a:a + w]) for a in range(0, len(lines[i].rstrip()), w)]
                i += 1
            ids = []
            for t in v:                                                         # a negative number ends a range
                ids += range(ids[-1] + 1, -t + 1) if t < 0 else [t]
            (out.node_sets if word[2].upper().startswith("NODE") else out.element_sets)[word[1]] = ids
    return out
