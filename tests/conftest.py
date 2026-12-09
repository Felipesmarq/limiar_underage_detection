import pytest

from limiar.data.synthetic import make_synthetic


@pytest.fixture(scope="session")
def small_data():
    return make_synthetic(n=1500, seed=7, n_external=150)


@pytest.fixture(scope="session")
def data():
    return make_synthetic(n=6000, seed=0, n_external=1000)
