"""Keep the usage examples in docstrings executable and correct."""

import doctest

import pytest

import pilot_wave
import pilot_wave.bitops
import pilot_wave.circuit
import pilot_wave.gates
import pilot_wave.matrix
import pilot_wave.noise
import pilot_wave.qaoa
import pilot_wave.reference
import pilot_wave.sampler
import pilot_wave.tn

MODULES = (
    pilot_wave,
    pilot_wave.bitops,
    pilot_wave.circuit,
    pilot_wave.gates,
    pilot_wave.matrix,
    pilot_wave.noise,
    pilot_wave.qaoa,
    pilot_wave.reference,
    pilot_wave.sampler,
    pilot_wave.tn,
)


@pytest.mark.parametrize("module", MODULES, ids=lambda module: module.__name__)
def test_module_doctests(module):
    result = doctest.testmod(module, verbose=False)
    assert result.failed == 0, f"{result.failed} doctest example(s) failed in {module.__name__}"
