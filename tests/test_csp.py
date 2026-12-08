import numpy as np

from ddsim.csp import amplitudes, calculate_timescales, eigen, pointer


def test_basis_is_biorthonormal_real_and_complex():
    rng = np.random.default_rng(1)
    for _ in range(20):
        J = rng.standard_normal((5, 5))
        _, A, B, eRI = eigen(J)
        assert np.allclose(B @ A, np.eye(5), atol=1e-8)
        # pointer: real modes and the real part of complex pairs sum to one,
        # the imaginary part of a complex pair sums to zero
        Po = pointer(eRI, A, B)
        i = 0
        while i < 5:
            if eRI[i, 1] != 0 and i < 4:
                assert np.isclose(Po[i].sum(), 1.0) and np.isclose(Po[i + 1].sum(), 0.0, atol=1e-8)
                i += 2
            else:
                assert np.isclose(Po[i].sum(), 1.0)
                i += 1


def test_linear_2d_fast_variable_and_timescales():
    J = np.array([[-1.0, 0.5], [-0.1, -20.0]])
    _, A, B, eRI = eigen(J)
    tau, _ = calculate_timescales(eRI)
    assert tau[0] < tau[1]
    assert abs(tau[1] - 1 / 1.0025) < 1e-3
    Fi, A, B = amplitudes(J @ np.array([1.0, 1.0]), A, B)
    assert np.all(Fi >= 0)
    Po = pointer(eRI, A, B)
    assert np.argmax(Po[0]) == 1  # mode 1 points at y
