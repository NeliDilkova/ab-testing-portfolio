"""Prüft, dass der Simulator tut, was er verspricht.

Wir nutzen große Stichproben, damit Zufallsschwankungen klein sind und die
Toleranzen eng sein können. Feste Seeds machen die Tests deterministisch.
"""

import numpy as np
import pytest

from abtest.simulation import simulate_experiment

N_LARGE = 400_000


def test_struktur_und_spalten():
    df = simulate_experiment(n_users=1_000, seed=1)
    assert list(df.columns) == ["user_id", "group", "pre_sessions", "converted", "revenue"]
    assert len(df) == 1_000
    assert set(df["group"]) == {"control", "treatment"}
    assert df["user_id"].is_unique


def test_reproduzierbar_mit_seed():
    a = simulate_experiment(n_users=5_000, lift=0.1, seed=42)
    b = simulate_experiment(n_users=5_000, lift=0.1, seed=42)
    c = simulate_experiment(n_users=5_000, lift=0.1, seed=43)
    assert a.equals(b)
    assert not a.equals(c)


def test_konversionsraten_entsprechen_wahrheit():
    df = simulate_experiment(n_users=N_LARGE, p_control=0.10, lift=0.05, seed=7)
    rates = df.groupby("group")["converted"].mean()
    assert rates["control"] == pytest.approx(0.10, abs=0.002)
    assert rates["treatment"] == pytest.approx(0.105, abs=0.002)  # relativer Lift


def test_aa_ohne_effekt_gleiche_raten():
    df = simulate_experiment(n_users=N_LARGE, lift=0.0, seed=8)
    rates = df.groupby("group")["converted"].mean()
    assert rates["treatment"] - rates["control"] == pytest.approx(0.0, abs=0.003)


def test_umsatz_nur_bei_kauf():
    df = simulate_experiment(n_users=50_000, seed=9)
    assert (df.loc[df["converted"] == 0, "revenue"] == 0).all()
    assert (df.loc[df["converted"] == 1, "revenue"] > 0).all()


def test_umsatz_pro_kauf_mittelwert_und_lift():
    df = simulate_experiment(n_users=N_LARGE, revenue_mean=50, revenue_sigma=0.8,
                             revenue_lift=0.10, seed=10)
    buyers = df[df["converted"] == 1]
    means = buyers.groupby("group")["revenue"].mean()
    assert means["control"] == pytest.approx(50, rel=0.03)
    assert means["treatment"] == pytest.approx(55, rel=0.03)


def test_allocation_wird_eingehalten():
    df = simulate_experiment(n_users=N_LARGE, allocation=0.3, seed=11)
    assert (df["group"] == "treatment").mean() == pytest.approx(0.3, abs=0.003)


def test_pre_sessions_korreliert_mit_ergebnis_aber_nicht_mit_gruppe():
    df = simulate_experiment(n_users=N_LARGE, lift=0.2, seed=12)
    corr_outcome = np.corrcoef(df["pre_sessions"], df["converted"])[0, 1]
    assert corr_outcome > 0.05  # nützlich für CUPED
    pre_means = df.groupby("group")["pre_sessions"].mean()
    # vor der Zuteilung gemessen -> in beiden Gruppen gleich verteilt
    assert pre_means["treatment"] == pytest.approx(pre_means["control"], rel=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"p_control": 0},
        {"p_control": 1.2},
        {"lift": -1},
        {"p_control": 0.6, "lift": 1.0},
        {"allocation": 1.0},
        {"revenue_sigma": 0},
        {"n_users": 1},
    ],
)
def test_ungueltige_eingaben(kwargs):
    with pytest.raises(ValueError):
        simulate_experiment(**kwargs)
