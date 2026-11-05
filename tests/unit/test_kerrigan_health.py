import pytest

from sc2shop.native.kerrigan_power import health_power


@pytest.mark.parametrize('health,ordinary,queen', [
    (1, 1, 15001.5), (5000, 5000, 22500), (6000, 5500, 23500),
    (30000, 17500, 39500),
])
def test_health_by_form(health, ordinary, queen):
    settings = dict(soft_cap=20000, excess_coefficient=.2)
    assert health_power(health, **settings) == ordinary
    assert health_power(health, queen=True, **settings) == queen
