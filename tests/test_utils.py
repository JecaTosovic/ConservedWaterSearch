import inspect
import os
import subprocess
import sys
import tempfile
import threading
import typing

import numpy as np
import numpy.testing as npt
import pytest

from ConservedWaterSearch import hydrogen_orientation, utils, water_clustering
from ConservedWaterSearch.utils import (
    _append_new_result,
    _check_mpl_installation,
    _initialize_pymol,
    _make_water_objects,
    get_orientations_from_positions,
    read_results,
    visualise_nglview,
    visualise_pymol,
    visualise_pymol_from_pdb,
)
from ConservedWaterSearch.water_clustering import WaterClustering

ONE_FCW = (["FCW"], [[0.0, 0.0, 8.0]], [[1.0, 0.0, 8.0]], [[0.0, 1.0, 8.0]])

# 2x2x2 OpenDX density grid
DX_MAP = """object 1 class gridpositions counts 2 2 2
origin 0 0 0
delta 1 0 0
delta 0 1 0
delta 0 0 1
object 2 class gridconnections counts 2 2 2
object 3 class array type double rank 0 items 8 data follows
0 1 0 1 0 1 0 1
object "density" class field
"""


@pytest.fixture
def cmd():
    return pytest.importorskip("pymol").cmd


@pytest.fixture
def nglview():
    return pytest.importorskip("nglview")


def _bonds(cmd, selection):
    """Pairs of names of the bonded atoms in selection."""
    model = cmd.get_model(selection)
    names = [atom.name for atom in model.atom]
    return sorted(sorted(names[i] for i in bond.index) for bond in model.bond)


# each hydrogen bonded to its water's oxygen, and nothing else
WATER_BONDS = [["H1", "O"], ["H2", "O"]]


@pytest.fixture
def structures(cmd, tmp_path):
    """Protein with ligand LIG in a dotted folder, and a crystal structure.

    The crystal structure is the same protein without LIG, moved 30 A along
    x, with one water next to LIG and one 40 A away from it.
    """
    (tmp_path / "run.1").mkdir()
    protein = str(tmp_path / "run.1" / "prot.pdb")
    crystal = str(tmp_path / "crystal.pdb")
    cmd.reinitialize()
    cmd.fab("AAAAA", "prot", ss=1)
    cmd.pseudoatom("prot", pos=[0.0, 0.0, 0.0], name="C1", resn="LIG", elem="C")
    cmd.save(protein, "prot")
    cmd.copy("crystal", "prot")
    cmd.remove("crystal and resn LIG")
    for resi, pos in ((101, [1.0, 2.0, 0.5]), (102, [40.0, 0.0, 0.0])):
        cmd.pseudoatom("crystal", pos=pos, name="O", resn="HOH", resi=resi, elem="O")
    cmd.translate([30.0, 0.0, 0.0], "crystal", camera=0)
    cmd.save(crystal, "crystal")
    return protein, crystal


def _write_sample_results_file(path, with_hydrogens=True):
    wc = WaterClustering(
        10, water_types_to_find=["FCW"] if with_hydrogens else ["onlyO"]
    )
    wc._water_type = ["FCW", "HCW"] if with_hydrogens else ["O_clust", "O_clust"]
    wc._waterO = [
        np.asarray([0.0, 0.0, 0.0]),
        np.asarray([1.0, 1.0, 1.0]),
    ]
    if with_hydrogens:
        wc._waterH1 = [
            np.asarray([1.0, 0.0, 0.0]),
            np.asarray([1.0, 1.1, 1.0]),
        ]
        wc._waterH2 = [
            np.asarray([0.0, 1.0, 0.0]),
            np.asarray([1.0, 1.0, 1.1]),
        ]
    wc.save_results(path)


@pytest.mark.parametrize(
    ("water_type", "waterO", "waterH1", "waterH2", "expected"),
    [
        ("FCW", [1, 2, 3], [4, 5, 6], [7, 8, 9], "FCW 1 2 3 4 5 6 7 8 9\n"),
        ("HCW", [10, 11, 12], None, None, "HCW 10 11 12\n"),
    ],
)
def test_append_new_result(water_type, waterO, waterH1, waterH2, expected):
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        _append_new_result(water_type, waterO, waterH1, waterH2, f.name)

        # Ensure file pointer is at the beginning
        f.seek(0)
        contents = f.read()

        assert contents == expected


def test_append_multiple_results():
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        # First append
        _append_new_result("FCW", [1, 2, 3], [4, 5, 6], [7, 8, 9], f.name)
        # Second append
        _append_new_result("HCW", [10, 11, 12], None, None, f.name)

        # Ensure file pointer is at the beginning
        f.seek(0)
        contents = f.read()
        expected = "FCW 1 2 3 4 5 6 7 8 9\nHCW 10 11 12\n"
        assert contents == expected


# Fixture for reading results from different files
@pytest.fixture(params=[True, False])
def water_results(request):
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as f:
        _write_sample_results_file(f.name, with_hydrogens=request.param)
        water_type, waterO, waterH1, waterH2 = read_results(f.name)
    return water_type, waterO, waterH1, waterH2, request.param


# Parametrized test to handle both scenarios
def test_read_results(water_results):
    water_type, waterO, waterH1, waterH2, has_hydrogens = water_results
    assert len(water_type) == 2
    assert len(waterO) == 2
    assert len(waterH1) == 2
    assert len(waterH2) == 2

    # Expected first type based on whether the dataset includes hydrogens
    expected_first_type = "FCW" if has_hydrogens else "O_clust"
    assert water_type[0] == expected_first_type

    # Expected coordinates of waterO
    expected_waterO = np.array([0.0, 0.0, 0.0])
    npt.assert_allclose(waterO[0], expected_waterO, atol=1e-6)

    if has_hydrogens:
        # Expected coordinates for waterH1 and waterH2 if hydrogens are present
        expected_waterH1 = np.array([1.0, 0.0, 0.0])
        expected_waterH2 = np.array([0.0, 1.0, 0.0])
        npt.assert_allclose(waterH1[0], expected_waterH1, atol=1e-6)
        npt.assert_allclose(waterH2[0], expected_waterH2, atol=1e-6)
    else:
        # Ensure waterH1 and waterH2 are empty if hydrogens are not present
        assert waterH1[0] == []
        assert waterH2[0] == []


def test_visualise_pymol(cmd):
    # Create a temporary file using with for writing and reading
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".pse", delete=True) as f:
        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as res_file:
            _write_sample_results_file(res_file.name, with_hydrogens=True)
            tip_res, resO, resH1, resH2 = read_results(res_file.name)
        tip_res[0] = "WCW"
        tip_res[1] = "HCW"
        visualise_pymol(
            tip_res,
            resO,
            resH1,
            resH2,
            aligned_protein=None,
            output_file=f.name,
            lunch_pymol=False,
        )
    assert cmd.get_names() == ["WCW1", "HCW1"]
    assert _bonds(cmd, "WCW1") == _bonds(cmd, "HCW1") == WATER_BONDS


def test_visualise_pymol2(cmd):
    # Create a temporary file using with for writing and reading
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".pdb", delete=True) as f:
        with tempfile.NamedTemporaryFile(mode="w+", delete=True) as res_file:
            _write_sample_results_file(res_file.name, with_hydrogens=True)
            visualise_pymol(
                *read_results(res_file.name),
                aligned_protein=None,
                output_file=f.name,
                lunch_pymol=False,
            )
        assert cmd.get_names() == ["FCW1", "HCW1"]
        assert _bonds(cmd, "FCW1") == _bonds(cmd, "HCW1") == WATER_BONDS
        # the saved file keeps the bonds, with the water type as residue name
        cmd.load(f.name, "saved", format="pdb")
    for tip in ("FCW", "HCW"):
        assert _bonds(cmd, f"saved and resn {tip}") == WATER_BONDS


def test_visualise_pymol_with_align_protein(cmd, structures):
    protein, _ = structures
    visualise_pymol(*ONE_FCW, aligned_protein=protein, lunch_pymol=False)
    # the protein is loaded, shown as a surface, with the water next to it
    assert cmd.count_atoms("prot and polymer") == cmd.count_atoms("prot") - 1
    [surface] = [n for n in cmd.get_names() if n.startswith("protein_surface_")]
    assert cmd.count_atoms(f"{surface} and rep surface") > 0
    assert cmd.count_atoms(f"{surface} and not polymer") == 0
    # licorice is drawn as sticks
    assert cmd.count_atoms("prot and resn LIG and rep sticks") == 1
    npt.assert_allclose(cmd.get_coords("FCW1 and name O"), [ONE_FCW[1][0]])
    assert _bonds(cmd, "FCW1") == WATER_BONDS


@pytest.mark.parametrize("from_pdb", [False, True])
def test_visualise_pymol_active_site_names(cmd, structures, monkeypatch, from_pdb):
    protein, _ = structures
    seen = {}
    monkeypatch.setattr(
        utils, "_add_polar_contacts", lambda waters, aa: seen.update(aa=aa)
    )
    monkeypatch.setattr(
        utils, "_fix_pymol_camera", lambda centre, waters: seen.update(centre=centre)
    )
    kwargs = {"active_site_ids": [2], "polar_contacts": True, "lunch_pymol": False}
    if from_pdb:
        visualise_pymol_from_pdb(protein, **kwargs)
    else:
        visualise_pymol(*ONE_FCW, aligned_protein=protein, **kwargs)
    # polar contacts get the active-site residues, the camera the centre pseudoatom
    assert cmd.get_type(seen["aa"]) == "selection"
    assert cmd.count_atoms(seen["aa"]) > 0
    assert cmd.count_atoms(f"{seen['aa']} and not resi 2") == 0
    assert cmd.get_type(seen["centre"]) == "object:molecule"
    assert cmd.count_atoms(seen["centre"]) == 1
    if not from_pdb:
        assert _bonds(cmd, "FCW1") == WATER_BONDS


@pytest.mark.parametrize("from_pdb", [False, True])
@pytest.mark.parametrize("site", [{"ligand_resname": "LIG"}, {"active_site_ids": [2]}])
def test_visualise_pymol_crystal_waters(cmd, structures, monkeypatch, from_pdb, site):
    protein, crystal = structures
    monkeypatch.setattr(cmd, "fetch", lambda code: cmd.load(crystal, code))
    kwargs = {"crystal_waters": "1abc", "lunch_pymol": False, **site}
    if from_pdb:
        visualise_pymol_from_pdb(protein, **kwargs)
    else:
        visualise_pymol(*ONE_FCW, aligned_protein=protein, **kwargs)
    # aligned onto the protein, only the water next to the site is selected
    assert cmd.count_atoms("crystal_waters") == 1
    npt.assert_allclose(cmd.get_coords("crystal_waters"), [[1.0, 2.0, 0.5]], atol=1e-3)
    if not from_pdb:
        assert _bonds(cmd, "FCW1") == WATER_BONDS


def test_visualise_pymol_from_pdb(cmd, structures, tmp_path):
    protein, _ = structures
    pdb = str(tmp_path / "results.pdb")
    oxygens = [[0.0, 0.0, 8.0], [5.0, 0.0, 8.0], [10.0, 0.0, 8.0]]
    visualise_pymol(
        ["FCW", "HCW", "WCW"],
        oxygens,
        [[x + 1, y, z] for x, y, z in oxygens],
        [[x, y + 1, z] for x, y, z in oxygens],
        aligned_protein=protein,
        output_file=pdb,
        lunch_pymol=False,
    )
    visualise_pymol_from_pdb(pdb, lunch_pymol=False)
    assert cmd.count_atoms("polymer and rep surface") > 0
    # each water type in its colour, as sticks with each hydrogen on its oxygen
    for tip, colour in (("FCW", "firebrick"), ("HCW", "skyblue"), ("WCW", "limegreen")):
        colours = []
        cmd.iterate(f"resn {tip}", "colours.append(color)", space={"colours": colours})
        assert colours == [cmd.get_color_index(colour)] * 3
        assert cmd.count_atoms(f"resn {tip} and rep sticks") == 3
        assert _bonds(cmd, f"resn {tip}") == WATER_BONDS


@pytest.mark.parametrize("dx_path", ["./waters.dx", "run.1/x.dx"])
def test_visualise_pymol_density_map(cmd, tmp_path, monkeypatch, dx_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.1").mkdir()
    (tmp_path / dx_path).write_text(DX_MAP)
    visualise_pymol(*ONE_FCW, density_map=dx_path, lunch_pymol=False)
    assert cmd.get_type("water_density") == "object:volume"
    assert _bonds(cmd, "FCW1") == WATER_BONDS


def test_make_water_objects_wcw_hydrogens_once(cmd):
    ox = [0.0, 0.0, 0.0]
    a, b, c = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]
    d, e, f = [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]
    _initialize_pymol(reinitialize=True, finish=False)
    # orientations (a, b), (c, d), (e, a), (c, f) of one site: later ones bring new
    # H1s and H2s and repeat a hydrogen of the first entry (a) and of one two back (c)
    _make_water_objects(["WCW"] * 4, [ox] * 4, [a, c, e, c], [b, d, a, f], None)
    assert cmd.get_names() == ["WCW1"]
    atoms = [(atom.name, atom.coord) for atom in cmd.get_model("WCW1").atom]
    names = ["O", "H1", "H2", "H3", "H4", "H5", "H6"]
    assert sorted(atoms) == sorted(zip(names, [ox, a, b, c, d, e, f], strict=True))
    assert _bonds(cmd, "WCW1") == [[h, "O"] for h in names[1:]]


def test_make_water_objects_one_hydrogen_for_a_free_second_hydrogen(cmd):
    # an HCW whose second hydrogen equals the first (it moves freely around it)
    ox, h = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    _initialize_pymol(reinitialize=True, finish=False)
    _make_water_objects(["HCW"], [ox], [h], [h], None)
    assert cmd.count_atoms("HCW1") == 2
    assert _bonds(cmd, "HCW1") == [["H1", "O"]]


def test_make_water_objects_identical_wcw_terminates(cmd):
    ox, h1, h2 = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    _initialize_pymol(reinitialize=True, finish=False)
    # in a thread so that an endless loop fails the test instead of hanging it
    worker = threading.Thread(
        target=_make_water_objects,
        args=(["WCW"] * 3, [ox] * 3, [h1] * 3, [h2] * 3, None),
        daemon=True,
    )
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "_make_water_objects did not finish"
    assert cmd.get_names() == ["WCW1"]
    assert cmd.count_atoms("WCW1") == 3
    assert _bonds(cmd, "WCW1") == WATER_BONDS


def _ngl_messages(view, method):
    """Messages the widget queued for its frontend with this method name."""
    return [m for m in view._ngl_msg_archive if m["methodName"] == method]


def _pdb_atoms(text):
    return [
        (line[12:16].strip(), [float(line[i : i + 8]) for i in (30, 38, 46)])
        for line in text.splitlines()
    ]


def _representations(view):
    """(structure index, type, selection, colour) of each representation added."""
    messages = _ngl_messages(view, "addRepresentation")
    # every representation is added to a structure (component)
    assert {m["target"] for m in messages} <= {"compList"}
    return [
        (
            m["component_index"],
            *m["args"],
            m["kwargs"]["sele"],
            m["kwargs"].get("color"),
        )
        for m in messages
    ]


def test_visualise_nglview(nglview):
    with tempfile.NamedTemporaryFile(mode="w+", delete=True) as res_file:
        _write_sample_results_file(res_file.name, with_hydrogens=True)
        vv = visualise_nglview(
            *read_results(res_file.name),
            aligned_protein=None,
        )
        assert isinstance(vv, nglview.NGLWidget)
    # waters are sent as local structures, nothing is fetched from a URL
    messages = _ngl_messages(vv, "loadFile")
    assert [m["args"][0]["type"] for m in messages] == ["blob", "blob"]
    assert [_pdb_atoms(m["args"][0]["data"]) for m in messages] == [
        [("O", [0.0, 0.0, 0.0]), ("H1", [1.0, 0.0, 0.0]), ("H2", [0.0, 1.0, 0.0])],
        [("O", [1.0, 1.0, 1.0]), ("H1", [1.0, 1.1, 1.0]), ("H2", [1.0, 1.0, 1.1])],
    ]
    # only the representation added below, no default one on top
    assert [m["kwargs"]["defaultRepresentation"] for m in messages] == [False, False]
    # each water's own structure, all of it, as licorice in its type's colour
    assert _representations(vv) == [
        (0, "licorice", "all", "red"),
        (1, "licorice", "all", "green"),
    ]


def test_visualise_nglview_one_hydrogen_for_a_free_second_hydrogen(nglview):
    # an HCW whose second hydrogen equals the first (it moves freely around it)
    vv = visualise_nglview(
        ["HCW"], [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]
    )
    [message] = _ngl_messages(vv, "loadFile")
    assert _pdb_atoms(message["args"][0]["data"]) == [
        ("O", [0.0, 0.0, 0.0]),
        ("H1", [1.0, 0.0, 0.0]),
    ]


def test_visualise_nglview_colours(nglview):
    types = ["FCW", "HCW", "WCW", "O_clust"]
    oxygens = [[float(i), 0.0, 0.0] for i in range(4)]
    hydrogens = [[float(i), 1.0, 0.0] for i in range(3)] + [[]]
    vv = visualise_nglview(types, oxygens, hydrogens, hydrogens)
    assert _representations(vv) == [
        (i, "licorice", "all", colour)
        for i, colour in enumerate(["red", "green", "blue", "orange"])
    ]


def test_visualise_nglview_active_site_selection(nglview, tmp_path):
    protein = tmp_path / "prot.pdb"
    protein.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000"
        "  1.00  0.00           C\n"
    )
    vv = visualise_nglview([], [], [], [], str(protein), active_site_ids=[1, 5, 77])
    # all on the protein, the only structure
    assert _representations(vv) == [
        (0, "surface", "protein", None),
        (0, "ball+stick", "water", "red"),
        (0, "ball+stick", "1 or 5 or 77", "pink"),
    ]


# empty hydrogen lists as WaterClustering keeps them, lists of [] as read_results
@pytest.mark.parametrize("hydrogens", [[], [[]]])
def test_visualise_nglview_oxygen_only(nglview, hydrogens):
    vv = visualise_nglview(["O_clust"], [[0.0, 0.0, 0.0]], hydrogens, hydrogens)
    assert isinstance(vv, nglview.NGLWidget)
    loads = [m["args"][0]["data"] for m in _ngl_messages(vv, "loadFile")]
    assert [_pdb_atoms(text) for text in loads] == [[("O", [0.0, 0.0, 0.0])]]
    assert _representations(vv) == [(0, "licorice", "all", "orange")]


def test_get_orientations_from_positions_wrong_length():
    coordsO = np.zeros((2, 3))
    coordsH = np.zeros((3, 3))
    with pytest.raises(ValueError, match="Hydrogen array of wrong length"):
        get_orientations_from_positions(coordsO, coordsH)


def test_get_orientations_from_positions_accepts_lists():
    Odata, H1, H2 = get_orientations_from_positions(
        [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )
    npt.assert_allclose(Odata, [[0.0, 0.0, 0.0]])
    npt.assert_allclose(H1, [[1.0, 0.0, 0.0]])
    npt.assert_allclose(H2, [[0.0, 1.0, 0.0]])


def test_get_orientations_from_positions_known_geometry():
    # two waters away from the origin: O-H 0.9572 A, H-O-H 104.52 deg, in the
    # xy plane and rotated into the yz plane
    half = np.deg2rad(104.52) / 2
    h1 = 0.9572 * np.array([np.cos(half), np.sin(half), 0.0])
    h2 = 0.9572 * np.array([np.cos(half), -np.sin(half), 0.0])
    oxygens = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, 0.5]])
    hydrogens = np.array(
        [
            oxygens[0] + h1,
            oxygens[0] + h2,
            oxygens[1] + h1[[2, 0, 1]],
            oxygens[1] + h2[[2, 0, 1]],
        ]
    )
    Odata, H1, H2 = get_orientations_from_positions(oxygens, hydrogens)
    npt.assert_array_equal(Odata, oxygens)
    # the O-H bond vectors of each water, in order, not normalised
    npt.assert_allclose(H1, [h1, h1[[2, 0, 1]]])
    npt.assert_allclose(H2, [h2, h2[[2, 0, 1]]])
    npt.assert_allclose(np.linalg.norm(np.r_[H1, H2], axis=1), 0.9572)
    angles = np.degrees(np.arccos(np.sum(H1 * H2, axis=1) / 0.9572**2))
    npt.assert_allclose(angles, 104.52)


def test_get_orientations_from_positions_zero_length_bond():
    coordsO = np.zeros((1, 3))
    coordsH = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="zero-length HO bond"):
        get_orientations_from_positions(coordsO, coordsH)


@pytest.mark.parametrize("text", ["10\nOPTICS\n", "\n" * 26])
def test_read_results_short_file(tmp_path, text):
    path = tmp_path / "short.dat"
    path.write_text(text)
    with pytest.raises(ValueError, match=r"short\.dat is not a results file"):
        read_results(str(path))


@pytest.mark.parametrize(
    ("module_attr", "call"),
    [
        ("plt", _check_mpl_installation),
        ("pymol", lambda: visualise_pymol([], [], [], [], lunch_pymol=False)),
        ("ngl", lambda: visualise_nglview([], [], [], [])),
    ],
)
def test_missing_optional_dependency(monkeypatch, module_attr, call):
    monkeypatch.setattr(f"ConservedWaterSearch.utils.{module_attr}", None)
    with pytest.raises(ImportError, match="install"):
        call()


def _functions_of(module):
    """Every function and method ``module`` defines."""
    functions = []
    for value in vars(module).values():
        if getattr(value, "__module__", None) != module.__name__:
            continue
        members = vars(value).values() if inspect.isclass(value) else [value]
        # methods, then the functions of classmethods and properties
        for member in members:
            function = getattr(member, "__func__", getattr(member, "fget", member))
            if inspect.isfunction(function):
                functions.append(function)
    return functions


@pytest.mark.parametrize(
    "module", [utils, hydrogen_orientation, water_clustering], ids=lambda m: m.__name__
)
def test_annotations_resolve(module, nglview):
    pytest.importorskip("matplotlib")
    functions = _functions_of(module)
    assert functions
    for function in functions:
        typing.get_type_hints(function)


def test_import_without_matplotlib_and_nglview():
    # the annotations resolve too, the optional classes to typing.Any
    code = (
        "import importlib, sys, typing\n"
        "sys.modules.update(dict.fromkeys(['matplotlib', 'nglview'], None))\n"
        "from tests.test_utils import _functions_of\n"
        "for name, classes in (\n"
        "    ('hydrogen_orientation', ['Figure']),\n"
        "    ('utils', ['NGLWidget']),\n"
        "    ('water_clustering', ['Axes', 'Figure', 'NGLWidget']),\n"
        "):\n"
        "    module = importlib.import_module(f'ConservedWaterSearch.{name}')\n"
        "    for function in _functions_of(module):\n"
        "        typing.get_type_hints(function)\n"
        "    for cls in classes:\n"
        "        assert getattr(module, cls) is typing.Any, (name, cls)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root)
