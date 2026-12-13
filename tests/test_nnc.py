import numpy as np
import pytest

from nnc import codegen, ir, memplan, models, passes, tune
from nnc.ir import Graph

TOL = 1e-4


def close(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max() <= TOL * max(1.0, np.abs(b).max())


def small():
    g = models.resnet(1, widths=(4, 8), size=8, seed=3)
    return g, np.random.default_rng(0).random((8, 8, 3))


def test_shape_inference():
    g = Graph()
    x = g.input((9, 9, 3))
    c = g.add("conv", [x, g.const(np.zeros((3, 3, 3, 5))), g.const(np.zeros(5))], stride=2, pad=1, act=None)
    p = g.add("maxpool", [c])
    q = g.add("gap", [p])
    s = g.shapes()
    assert s[c] == (5, 5, 5) and s[p] == (2, 2, 5) and s[q] == (5,)


def test_reference_conv_against_a_direct_loop():
    rng = np.random.default_rng(1)
    x, w, b = rng.standard_normal((5, 6, 2)), rng.standard_normal((3, 3, 2, 4)), rng.standard_normal(4)
    y = ir.conv_ref(x, w, b, 2, 1)
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    for oy in range(y.shape[0]):
        for ox in range(y.shape[1]):
            patch = xp[oy * 2:oy * 2 + 3, ox * 2:ox * 2 + 3]
            assert np.allclose(y[oy, ox], np.einsum("ijc,ijco->o", patch, w) + b)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_every_level_keeps_the_output(level):
    g, x = small()
    assert close(ir.interpret(passes.optimize(g, level), x)[0], ir.interpret(g, x)[0])


def test_levels_shrink_the_graph_and_remove_what_they_should():
    g, _ = small()
    counts = [passes.optimize(g, lv).count() for lv in range(4)]
    assert counts == sorted(counts, reverse=True) and counts[3] < counts[0] / 2
    ops = passes.optimize(g, 3).op_counts()
    assert "batchnorm" not in ops and "identity" not in ops and "mul" not in ops
    assert ops["dense"] == 1 and ops["gap"] == 1  # the unused head is gone
    assert ops.get("conv+relu", 0) >= 1 and ops.get("add+relu", 0) >= 1


def test_duplicate_nodes_are_merged():
    g = Graph()
    x = g.input((4, 4, 2))
    a, b = g.add("relu", [x]), g.add("relu", [x])
    g.outputs = [g.add("add", [a, b], act=None)]
    o = passes.eliminate_common_subexpressions(g)
    assert o.op_counts() == {"relu": 1, "add": 1}
    v = np.random.default_rng(0).standard_normal((4, 4, 2))
    assert close(ir.interpret(o, v)[0], ir.interpret(g, v)[0])


def _affine_conv(pad, shift):
    rng, g = np.random.default_rng(2), Graph()
    x = g.input((6, 6, 3))
    a = g.add("affine", [x, g.const(rng.uniform(0.5, 2, 3)), g.const(shift)], act=None)
    g.outputs = [g.add("conv", [a, g.const(rng.standard_normal((3, 3, 3, 4))), g.const(rng.standard_normal(4))],
                       stride=1, pad=pad, act=None)]
    return g, rng.standard_normal((6, 6, 3))


def test_affine_before_conv_folds_when_exact():
    for pad, shift in ((0, [0.3, -0.2, 0.1]), (1, [0.0, 0.0, 0.0])):
        g, x = _affine_conv(pad, shift)
        o = passes.fold_affine(g)
        assert "affine" not in o.op_counts()
        assert close(ir.interpret(o, x)[0], ir.interpret(g, x)[0])


def test_affine_with_shift_is_not_folded_into_a_padded_conv():
    """Zero padding would see 0 where the original network sees `shift`."""
    g, x = _affine_conv(1, [0.3, -0.2, 0.1])
    o = passes.fold_affine(g)
    assert o.op_counts().get("affine") == 1
    assert close(ir.interpret(o, x)[0], ir.interpret(g, x)[0])


def test_fusion_needs_a_single_consumer():
    rng, g = np.random.default_rng(0), Graph()
    x = g.input((4, 4, 2))
    c = g.add("conv", [x, g.const(rng.standard_normal((1, 1, 2, 2))), g.const(np.zeros(2))], stride=1, pad=0, act=None)
    r = g.add("relu", [c])
    g.outputs = [g.add("add", [r, c], act=None)]  # c is read before and after the relu
    assert passes.fuse_activations(g).op_counts() == {"conv": 1, "relu": 1, "add": 1}


@pytest.mark.parametrize("strategy", ["naive", "first_fit", "greedy_size"])
@pytest.mark.parametrize("inplace", [False, True])
def test_plans_never_overlap_live_tensors(strategy, inplace):
    for seed in range(25):
        o = passes.optimize(models.random_graph(seed), 3)
        p = memplan.plan(o, strategy, inplace)
        assert memplan.check(o, p, inplace)
        assert p["total"] >= p["bound"]


def test_planner_beats_naive_and_reaches_the_bound_on_resnet():
    o = passes.optimize(models.resnet(2), 3)
    naive = memplan.plan(o, "naive", False)
    best = memplan.plan(o, "greedy_size", True)
    assert best["total"] == best["bound"] and best["total"] < naive["total"] / 4


def test_check_catches_a_bad_plan():
    o = passes.optimize(models.resnet(1), 3)
    p = memplan.plan(o, "greedy_size", False)
    p["offsets"] = {k: 0 for k in p["offsets"]}
    assert not memplan.check(o, p, False)


@pytest.mark.parametrize("kw", [{"schedule": "dot"}, {"unroll": 1}, {"unroll": 3}, {"unroll": 8},
                                {"unroll": 4, "strategy": "first_fit", "inplace": False}])
def test_generated_code_matches_the_interpreter(kw):
    g, x = small()
    ref = ir.interpret(g, x)[0]
    for level in (0, 3):
        assert close(codegen.Compiled(passes.optimize(g, level), **kw)(x), ref)


def test_generated_code_on_random_graphs():
    rng = np.random.default_rng(0)
    for seed in range(12):
        g = models.random_graph(seed)
        x = rng.random((8, 8, 4))
        assert close(codegen.Compiled(passes.optimize(g, 3), unroll=4)(x), ir.interpret(g, x)[0])


def test_passes_on_random_graphs():
    rng = np.random.default_rng(1)
    for seed in range(60):
        g = models.random_graph(seed)
        x = rng.random((8, 8, 4))
        ref = ir.interpret(g, x)[0]
        for level in range(4):
            assert close(ir.interpret(passes.optimize(g, level), x)[0], ref)


def test_tuner_returns_a_choice_for_every_conv():
    g, x = small()
    o = passes.optimize(g, 3)
    choice, table = tune.tune(o, budget=0.002)
    assert set(choice) == {n.name for n in o.nodes if n.op == "conv"}
    assert all(u in tune.CANDIDATES for u in choice.values()) and len(table) >= 1
    assert close(codegen.Compiled(o, unroll=choice)(x), ir.interpret(g, x)[0])


def test_pytorch_agrees_with_the_interpreter():
    torch = pytest.importorskip("torch")
    from nnc import torch_ref
    g, x = small()
    with torch.no_grad():
        y = torch_ref.build(g)(torch_ref.to_tensor(x)).numpy()
    assert close(y, ir.interpret(g, x)[0])
