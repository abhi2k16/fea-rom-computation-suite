# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Own reader for Abaqus, Gmsh and Ansys text files: shapes, node order, named sets, instances, warnings.  Needs no other package."""
import numpy as np
import pytest

from fea_engine.elements import Hex20Solid3D, Quad8PlaneStress
from fea_engine.elements.solids import Tet10Solid3D
from fea_engine.mesh import Mesh, MultiBlockMesh, min_angles, rectangle_mesh
from fea_engine.mesh_files import UnsupportedMeshFile, read_mesh_file
from fea_engine.mesh_io import read_mesh

TET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
BOX = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1.0]])
TET10 = np.vstack([TET, [TET[list(e)].mean(axis=0) for e in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))]])
HEX20 = np.vstack([BOX, [BOX[list(e)].mean(axis=0) for e in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))]])


def write(path, text):
    path.write_text(text)
    return path


def inp(points, first=1):
    return "\n".join(", ".join([str(i)] + [repr(float(t)) for t in x]) for i, x in enumerate(points, first))


PLATE = "*NODE, NSET=ALL\n" + inp([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]]) + """
*Element, type=CPS4, elset=Left
 1, 1,2,3,4
** a comment
*ELEMENT, TYPE=CPS4R, ELSET=RIGHT
2, 2,5,6,3
*NSET, NSET=ROOT, GENERATE
1, 4, 3
*NSET, NSET=FROM_ELEMENTS, ELSET=RIGHT
*ELSET, ELSET=BOTH
LEFT, 2
*ELSET, ELSET=GROWS
1
*ELSET, ELSET=GROWS
2
"""


def test_abaqus_sets(tmp_path):
    m = read_mesh(write(tmp_path / "a.inp", PLATE), 2)
    assert m.elements.tolist() == [[0, 1, 2, 3], [1, 4, 5, 2]] and m.nodes[5].tolist() == [2, 1]
    assert {k: v.tolist() for k, v in m.node_sets.items()} == {"ALL": list(range(6)), "ROOT": [0, 3], "FROM_ELEMENTS": [1, 2, 4, 5]}
    assert {k: v.tolist() for k, v in m.element_sets.items()} == {"Left": [0], "RIGHT": [1], "BOTH": [0, 1], "GROWS": [0, 1]}
    assert m.element_phase(["RIGHT", "Left"]).tolist() == [1, 0]
    with pytest.raises(ValueError, match="in none of the sets"):
        m.element_phase(["RIGHT"])


def test_abaqus_parts_moved_and_turned(tmp_path):
    part = "*PART, NAME=P\n" + PLATE.replace("*NODE, NSET=ALL", "*NODE") + "*END PART\n*ASSEMBLY, NAME=A\n"
    one = part + "*INSTANCE, NAME=P-1, PART=P\n10., 0., 0.\n10., 0., 0., 10., 0., 1., 90.\n*END INSTANCE\n*NSET, NSET=TIP, INSTANCE=P-1\n5, 6\n*END ASSEMBLY\n"
    m = read_mesh_file(write(tmp_path / "one.inp", one), 2)
    assert m.nodes[1] == pytest.approx([10, 1]) and m.nodes[3] == pytest.approx([9, 0])       # x -> y after a quarter turn
    assert m.node_sets["TIP"].tolist() == [4, 5] and m.node_sets["ROOT"].tolist() == [0, 3]
    two = part + "*INSTANCE, NAME=A1, PART=P\n*END INSTANCE\n*INSTANCE, NAME=B1, PART=P\n0., 5., 0.\n*END INSTANCE\n" \
        "*NSET, NSET=ENDS, INSTANCE=A1\n5, 6\n*NSET, NSET=ENDS, INSTANCE=B1\nROOT\n*END ASSEMBLY\n"
    m = read_mesh_file(write(tmp_path / "two.inp", two), 2)
    assert len(m.elements) == 4 and m.element_sets["B1.Left"].tolist() == [2] and m.element_sets["B1"].tolist() == [2, 3]
    assert m.nodes[m.node_sets["ENDS"]].tolist() == [[2, 0], [2, 1], [0, 5], [0, 6]]


def test_abaqus_quadratic_elements_include_and_edges(tmp_path):
    write(tmp_path / "nodes.txt", "*NODE\n" + inp(HEX20) + "\n" + inp(TET10 + [3, 0, 0], 101))
    text = "*INCLUDE, INPUT=nodes.txt\n*ELEMENT, TYPE=C3D20R, ELSET=BRICK\n1, " + ", ".join(map(str, range(1, 16))) + ",\n 16, 17, 18, 19, 20\n" \
        "*ELEMENT, TYPE=C3D10, ELSET=TET\n2, " + ", ".join(map(str, range(101, 111))) + "\n*ELEMENT, TYPE=S4, ELSET=BOTTOM\n3, 1, 2, 3, 4\n"
    m = read_mesh_file(write(tmp_path / "q.inp", text), 3)
    assert isinstance(m, MultiBlockMesh) and m.check_quality({"hex20": Hex20Solid3D(), "tet10": Tet10Solid3D()}, verbose=False)
    assert m.nodes[m.blocks["hex20"][0]] == pytest.approx(HEX20) and m.nodes[m.blocks["tet10"][0]] == pytest.approx(TET10 + [3, 0, 0])
    assert m.node_sets["BOTTOM"].tolist() == [0, 1, 2, 3]                               # shell on a face: a node set for loads
    phase = m.element_phase(["BRICK", "TET"])
    assert phase["hex20"].tolist() == [0] and phase["tet10"].tolist() == [1]


def test_abaqus_problems_are_reported(tmp_path):
    wedge = "*NODE\n" + inp(np.vstack([BOX, BOX[:6] + [5, 0, 0]])) + "\n*ELEMENT, TYPE=C3D8\n1, 1,2,3,4,5,6,7,8\n*ELEMENT, TYPE=C3D6, ELSET=W\n2, 9,10,11,12,13,14\n"
    with pytest.warns(UserWarning) as seen:
        m = read_mesh_file(write(tmp_path / "w.inp", wedge), 3)
    assert "1 x C3D6" in str(seen[0].message) and "W" in str(seen[1].message) and len(m.nodes) == 8
    with pytest.raises(UnsupportedMeshFile, match="NGEN"):
        read_mesh_file(write(tmp_path / "g.inp", "*NODE\n1, 0., 0.\n11, 1., 0.\n*NGEN\n1, 11, 1\n"), 1)
    with pytest.raises(UnsupportedMeshFile, match="NGEN"):                    # also when another reader is installed
        read_mesh(write(tmp_path / "n.inp", PLATE.replace("*Element", "*NGEN\n1, 2, 1\n*Element", 1)), 2)
    with pytest.raises(RuntimeError, match="no element of dimension 3"):
        read_mesh_file(write(tmp_path / "p.inp", PLATE), 3)
    with pytest.raises(ValueError, match="does not have 4 nodes"):
        read_mesh_file(write(tmp_path / "b.inp", PLATE.replace("2, 2,5,6,3", "2, 2,5,6")), 2)


def gmsh2(kind, points):
    return ("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n" % len(points) + "\n".join("%d %r %r %r" % (i, *map(float, x)) for i, x in enumerate(points, 1))
            + "\n$EndNodes\n$Elements\n1\n1 %d 2 4 1 " % kind + " ".join(map(str, range(1, len(points) + 1))) + "\n$EndElements\n")


def test_gmsh_node_order_of_quadratic_elements(tmp_path):
    """Gmsh: edges of the brick 01 03 04 12 15 23 26 37 45 47 56 67; of the tetrahedron 01 12 20 30 23 13 (its manual)."""
    edges = {17: (BOX, "01 03 04 12 15 23 26 37 45 47 56 67", HEX20), 11: (TET, "01 12 20 30 23 13", TET10)}
    for kind, (corners, pairs, wanted) in edges.items():
        x = np.vstack([corners, [corners[[int(a), int(b)]].mean(axis=0) for a, b in pairs.split()]])
        m = read_mesh_file(write(tmp_path / "e.msh", gmsh2(kind, x)), 3)
        assert m.nodes[m.elements[0]] == pytest.approx(wanted) and m.element_sets["volume_4"].tolist() == [0]


def test_gmsh_41_groups(tmp_path):
    text = """$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
0 5 "corner"
1 1 "left side"
2 2 "steel"
$EndPhysicalNames
$Entities
1 1 2 0
1 0 0 0 1 5
1 0 0 0 0 1 0 1 1 2 1 -1
1 0 0 0 1 1 0 1 2 1 1
2 1 0 0 2 1 0 1 7 1 1
$EndEntities
$Nodes
2 6 1 6
0 1 0 1
1
0 0 0
2 1 0 5
2
3
4
5
6
1 0 0
1 1 0
0 1 0
2 0 0
2 1 0
$EndNodes
$Elements
4 5 1 5
0 1 15 1
1 1
1 1 1 1
2 4 1
2 1 3 1
3 1 2 3 4
2 2 2 2
4 2 5 6
5 2 6 3
$EndElements
"""
    m = read_mesh(write(tmp_path / "g.msh", text), 2)
    assert m.blocks["quad4"].tolist() == [[0, 1, 2, 3]] and m.blocks["tri3"].tolist() == [[1, 4, 5], [1, 5, 2]]
    assert m.node_sets["corner"].tolist() == [0] and m.node_sets["left side"].tolist() == [0, 3]
    phase = m.element_phase(["steel", "surface_7"])
    assert phase["quad4"].tolist() == [0] and phase["tri3"].tolist() == [1, 1]
    with pytest.raises(UnsupportedMeshFile, match="binary"):
        read_mesh_file(write(tmp_path / "b.msh", "$MeshFormat\n4.1 1 8\n"), 2)


def cdb(points, kind, elements, components=""):
    nodes = "".join("%9d%9d%9d" % (i, 0, 0) + "".join("%21.13E" % t for t in x) .rstrip() + "\n" for i, x in enumerate(points, 1))
    rows = ""
    for e, (mat, n) in enumerate(elements, 1):
        v = [mat, 1, 1, 1, 0, 0, 0, 0, len(n), 0, e] + n
        rows += "".join("%9d" % t for t in v[:19]) + "\n" + ("".join("%9d" % t for t in v[19:]) + "\n" if len(v) > 19 else "")
    return (f"/PREP7\nET,        1,{kind}\nNBLOCK,6,SOLID,{len(points)},{len(points)}\n(3i9,6e21.13e3)\n{nodes}N,R5.3,LOC,       -1,\n"
            f"EBLOCK,19,SOLID,{len(elements)},{len(elements)}\n(19i9)\n{rows}{-1:9d}\n{components}FINISH\n")


def test_ansys_bricks_materials_and_components(tmp_path):
    x = np.vstack([HEX20, HEX20 + [0, 0, 3]])
    parts = "CMBLOCK,BASE    ,NODE,       3  ! a range\n(8i10)\n         1        -4        12\nCMBLOCK,TOP,ELEM,1\n(8i10)\n         2\n"
    m = read_mesh(write(tmp_path / "a.cdb", cdb(x, 186, [(1, list(range(1, 21))), (3, list(range(21, 41)))], parts)), 3)
    assert m.nodes[m.elements[1]] == pytest.approx(HEX20 + [0, 0, 3]) and m.check_quality(Hex20Solid3D(), verbose=False)
    assert m.node_sets["BASE"].tolist() == [0, 1, 2, 3, 11] and m.element_sets["TOP"].tolist() == [1]
    assert m.element_phase(["material_1", "material_3"]).tolist() == [0, 1]


def test_ansys_bricks_that_are_tetrahedra(tmp_path):
    """SOLID186 as a tetrahedron: K=L=S, M=N=O=P=U=V=W=X, A=B."""
    i, j, k, m, q, r, t, y, z, a = range(1, 11)
    n = [i, j, k, k, m, m, m, m, q, r, k, t, m, m, m, m, y, z, a, a]
    mesh = read_mesh_file(write(tmp_path / "t.cdb", cdb(TET10, 186, [(1, n)])), 3)
    assert mesh.nodes[mesh.elements[0]] == pytest.approx(TET10)
    with pytest.warns(UserWarning, match="6 different nodes"), pytest.raises(RuntimeError):
        read_mesh_file(write(tmp_path / "w.cdb", cdb(BOX, 185, [(1, [1, 2, 3, 3, 5, 6, 7, 7])])), 3)


def test_ansys_plane_elements(tmp_path):
    x = np.vstack([BOX[:4], [BOX[[a, b]].mean(axis=0) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]])
    m = read_mesh_file(write(tmp_path / "p.cdb", cdb(x, 183, [(1, list(range(1, 9)))])), 2)
    assert m.elements.shape == (1, 8) and m.check_quality(Quad8PlaneStress(), verbose=False)
    tri = np.vstack([BOX[:3], [BOX[[a, b]].mean(axis=0) for a, b in ((0, 1), (1, 2), (2, 0))]])
    m = read_mesh_file(write(tmp_path / "t.cdb", cdb(tri, 183, [(1, [1, 2, 3, 3, 4, 5, 3, 6])])), 2)
    assert m.nodes[m.elements[0]] == pytest.approx(tri[:, :2])


def test_unknown_file(tmp_path):
    with pytest.raises(UnsupportedMeshFile):
        read_mesh_file(write(tmp_path / "x.dat", "hello\n"), 2)


def test_element_sets_and_angles():
    m = rectangle_mesh(2, 1, 2, 1).add_element_set("a", [1])
    assert m.element_phase(["a"], default=5).tolist() == [5, 0] and m.check_angles(verbose=False) == pytest.approx(90)
    with pytest.raises(ValueError):
        m.add_element_set("b", [2])
    s = np.sqrt(3)
    t = np.array([[0, 0], [2, 0], [1, s], [2, 2 * s / 3 * 0]])[:3]
    assert min_angles(t, [[0, 1, 2]]) == pytest.approx([60]) and min_angles(t, [[2, 1, 0]]) == pytest.approx([60])
    flat = Mesh(np.array([[0, 0], [1, 0], [0.5, 0.05]]), np.array([[0, 1, 2]]), 2)
    assert flat.check_angles() == pytest.approx(np.degrees(np.arctan(0.1)))
    bent = np.array([[0, 0], [2, 0], [0.5, 0.5], [0, 2]])                                # reflex corner
    assert min_angles(bent, [[0, 1, 2, 3]])[0] < 0
