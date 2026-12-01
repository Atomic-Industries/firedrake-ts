"""Fieldsplit preconditioning must work on mixed DAE problems."""

import numpy as np
import pytest
from conftest import ARKIMEX_2C, scalar_problem
from firedrake import *

import firedrake_ts

FIELDSPLIT = {
    **ARKIMEX_2C,
    "ts_adapt_type": "none",
    "ts_time_step": 0.05,
    "ts_exact_final_time": "stepover",
    "snes_type": "newtonls",
    "ksp_type": "gmres",
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "additive",
    "fieldsplit_0_ksp_type": "preonly",
    "fieldsplit_0_pc_type": "lu",
    "fieldsplit_1_ksp_type": "preonly",
    "fieldsplit_1_pc_type": "lu",
}


def _exchange(a, b, va, vb):
    """An exchange between the two fields, with a term in each."""
    return -inner(a - b, va) * dx + inner(a - b, vb) * dx


def _source_of_a(a, b, va, vb):
    """A source of the first field, with no term in the second."""
    return -inner(a - b, va) * dx


def _coupled(G=None):
    """Two diffusing fields on a mixed space, IMEX-split if ``G`` builds the
    explicit part from the fields and their test functions."""
    mesh = UnitIntervalMesh(8)
    V = FunctionSpace(mesh, "P", 1)
    W = V * V
    w = Function(W)
    wdot = Function(W)
    a, b = split(w)
    adot, bdot = split(wdot)
    va, vb = TestFunctions(W)
    w.sub(0).assign(1.0)

    F = (
        inner(adot, va) * dx
        + inner(grad(a), grad(va)) * dx
        + inner(bdot, vb) * dx
        + inner(grad(b), grad(vb)) * dx
    )
    G = G(a, b, va, vb) if G else None
    problem = firedrake_ts.DAEProblem(F, w, wdot, (0.0, 0.2), G=G)
    return firedrake_ts.DAESolver(
        problem, solver_parameters=FIELDSPLIT, options_prefix=""
    ), w


@pytest.mark.parametrize("G", [None, _exchange, _source_of_a])
def test_fieldsplit_solve_runs(G):
    """A full solve under pc_type: fieldsplit must complete and advance.

    Also covers "split() must not die on DAEProblem's attribute names", which
    had its own test: the real PC-fieldsplit setup below drives
    ``_TSContext.split`` through ``DMCreateFieldDecomposition``, so a raising
    ``split()`` fails this test too. Only its ``len(splits) == 2`` assertion
    was not implied, so it is kept here.
    """
    solver, w = _coupled(G)
    assert len(solver._ctx.split([[0], [1]])) == 2
    solver.solve()
    assert solver.ts.getStepNumber() > 0
    assert norm(w.sub(0)) > 0.0


def test_supplied_jacobian_is_not_doubled():
    r"""A ``DAEProblem`` given an explicit ``J`` must use it as-is."""
    u, udot, v = scalar_problem(cells=8)
    du = TrialFunction(u.function_space())

    F = inner(udot, v) * dx + inner(grad(u), grad(v)) * dx
    mass = inner(du, v) * dx
    stiffness = inner(grad(du), grad(v)) * dx

    # Built through the documented callable-of-sigma route, which is the only
    # way a caller can express the shift dependency at all: the shift Constant
    # is created inside DAEProblem.__init__. This test used to have to borrow
    # `reference.J` from a second DAEProblem to get a J with a live shift in
    # it, which was the API telling us it had no front door.
    supplied = firedrake_ts.DAEProblem(
        F, u, udot, (0.0, 1.0), J=lambda sigma: sigma * mass + stiffness
    )
    supplied.shift.assign(3.0)

    expected = assemble(3.0 * mass + stiffness).petscmat
    actual = assemble(supplied.J).petscmat

    # THE assertion: a supplied J must survive unmodified.
    assert (actual - expected).norm() < 1e-10


def test_supplied_jacobian_of_the_shift_solves_a_pure_ode():
    """A caller-supplied J must be usable on a problem where dF/du is zero."""
    u, udot, v = scalar_problem()
    du = TrialFunction(u.function_space())

    problem = firedrake_ts.DAEProblem(
        inner(udot, v) * dx,
        u,
        udot,
        (0.0, 1.0),
        G=-inner(u, v) * dx,
        J=lambda sigma: sigma * inner(du, v) * dx,
    )
    firedrake_ts.DAESolver(
        problem,
        solver_parameters=dict(
            ARKIMEX_2C,
            ts_adapt_type="none",
            ts_time_step=1e-2,
            ts_exact_final_time="matchstep",
        ),
        options_prefix="",
    ).solve()

    assert float(u.dat.data_ro[0]) == pytest.approx(np.exp(-1.0), abs=1e-4)


def test_sub_mat_type_reaches_blocks():
    """``sub_mat_type`` sets the type of the blocks of a nest Jacobian.

    The first block is vector valued, since Firedrake stores a scalar block
    as AIJ whatever the type requested, and BAIJ is the default."""
    mesh = UnitSquareMesh(4, 4)
    V = FunctionSpace(mesh, "P", 1)
    W = VectorFunctionSpace(mesh, "P", 1) * V
    w, wdot = Function(W), Function(W)
    (a, _), (adot, bdot) = split(w), split(wdot)
    va, vb = TestFunctions(W)
    F = inner(adot, va) * dx + inner(a, va) * dx + inner(bdot, vb) * dx
    problem = firedrake_ts.DAEProblem(F, w, wdot, (0.0, 0.1))
    solver = firedrake_ts.DAESolver(
        problem,
        solver_parameters={
            "ts_type": "beuler",
            "ts_time_step": 0.1,
            "mat_type": "nest",
            "sub_mat_type": "aij",
        },
    )
    solver.solve()
    block = solver._ctx._jac.petscmat.getNestSubMatrix(0, 0)
    assert block.getType() in ("seqaij", "mpiaij")


def test_equation_bc_survives_a_field_split():
    """A field split carries an EquationBC into the block of its field.

    The EquationBC fixes the first field at the left end; the split solve
    must match the monolithic one."""

    def solve(parameters):
        mesh = UnitIntervalMesh(8)
        V = FunctionSpace(mesh, "P", 1)
        W = V * V
        w, wdot = Function(W), Function(W)
        (a, b), (adot, bdot) = split(w), split(wdot)
        va, vb = TestFunctions(W)
        w.sub(0).assign(1.0)
        F = (
            inner(adot, va) * dx
            + inner(grad(a), grad(va)) * dx
            + inner(bdot, vb) * dx
            + inner(grad(b), grad(vb)) * dx
            - inner(a - b, vb) * dx
        )
        bc = EquationBC(inner(a - 0.5, va) * ds(1) == 0, w, 1, V=W.sub(0))
        problem = firedrake_ts.DAEProblem(F, w, wdot, (0.0, 0.2), bcs=bc)
        firedrake_ts.DAESolver(
            problem,
            solver_parameters={
                "ts_type": "beuler",
                "ts_time_step": 0.05,
                "ts_exact_final_time": "stepover",
                "snes_rtol": 1e-12,
                **parameters,
            },
            options_prefix="",
        ).solve()
        return w

    monolithic = solve({"ksp_type": "preonly", "pc_type": "lu"})
    split_solve = solve(
        {
            "ksp_type": "gmres",
            "ksp_rtol": 1e-12,
            "pc_type": "fieldsplit",
            "pc_fieldsplit_type": "additive",
            "fieldsplit_0_ksp_type": "preonly",
            "fieldsplit_0_pc_type": "lu",
            "fieldsplit_1_ksp_type": "preonly",
            "fieldsplit_1_pc_type": "lu",
        }
    )
    assert monolithic.sub(0).dat.data_ro[0] == pytest.approx(0.5, abs=1e-12)
    for expected, got in zip(
        monolithic.subfunctions, split_solve.subfunctions, strict=True
    ):
        assert np.allclose(got.dat.data_ro, expected.dat.data_ro, rtol=0, atol=1e-10)
