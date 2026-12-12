"""Simulator für A/B-Tests mit bekanntem wahren Effekt.

Idee: Bei echten Daten kennen wir den wahren Effekt nie. Im Simulator legen wir
ihn selbst fest und können so prüfen, ob eine Analysemethode ihn korrekt findet
(bzw. bei Effekt 0 nicht fälschlich "findet").

Datengenerierender Prozess pro Nutzer i:

1. Neigung p_i ~ Beta(Mittelwert = p_control)
   Nutzer sind unterschiedlich kauffreudig (Heterogenität).
2. Gruppe: Zufallszuteilung mit Wahrscheinlichkeit `allocation` -> "treatment".
3. Vorperiode: pre_sessions ~ Poisson(sessions_mean * p_i / p_control)
   Kauffreudige Nutzer waren schon vorher aktiver -> Korrelation mit dem
   Ergebnis, aber unabhängig vom Treatment (vor der Zuteilung gemessen).
4. Konversion: converted ~ Bernoulli(p_i * (1 + lift))  [lift nur im Treatment]
5. Umsatz: 0 ohne Kauf, sonst Lognormal mit Mittelwert
   revenue_mean * (1 + revenue_lift)  [revenue_lift nur im Treatment]
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_experiment(
    n_users: int = 10_000,
    p_control: float = 0.10,
    lift: float = 0.0,
    allocation: float = 0.5,
    revenue_mean: float = 50.0,
    revenue_sigma: float = 1.0,
    revenue_lift: float = 0.0,
    sessions_mean: float = 5.0,
    heterogeneity: float = 20.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Erzeugt Nutzerdaten eines A/B-Tests mit bekanntem wahren Effekt.

    Parameter
    ---------
    n_users : Anzahl Nutzer im Experiment.
    p_control : Erwartete Konversionsrate der Kontrollgruppe.
    lift : RELATIVER Effekt auf die Konversionsrate.
        0.05 bedeutet 10 % -> 10,5 % (nicht 15 %).
    allocation : Wahrscheinlichkeit, dem Treatment zugeteilt zu werden.
        Abweichungen vom geplanten Wert simulieren später einen SRM.
    revenue_mean : Erwarteter Umsatz pro Kauf (Kontrollgruppe).
    revenue_sigma : Schiefe der Umsatzverteilung (sigma der Lognormalverteilung).
        Größer = mehr extreme Großkäufe.
    revenue_lift : RELATIVER Effekt auf den Umsatz pro Kauf.
    sessions_mean : Mittlere Anzahl Sessions in der Vorperiode.
    heterogeneity : Konzentration der Beta-Verteilung. Kleiner = Nutzer
        unterscheiden sich stärker = stärkere Korrelation pre_sessions/Ergebnis.
    seed : Zufallsstartwert für reproduzierbare Ergebnisse.

    Rückgabe
    --------
    DataFrame mit Spalten user_id, group, pre_sessions, converted, revenue.
    Die wahren Parameter stehen in ``df.attrs["truth"]``.
    """
    _validate(n_users, p_control, lift, allocation, revenue_mean,
              revenue_sigma, revenue_lift, sessions_mean, heterogeneity)

    rng = np.random.default_rng(seed)

    # 1. Individuelle Kaufneigung (Mittelwert = p_control)
    a = p_control * heterogeneity
    b = (1 - p_control) * heterogeneity
    propensity = rng.beta(a, b, size=n_users)

    # 2. Zufallszuteilung (wie in der Praxis: pro Nutzer, keine exakte 50/50-Teilung)
    is_treatment = rng.random(n_users) < allocation

    # 3. Vorperiode: hängt von der Neigung ab, nicht vom Treatment
    pre_sessions = rng.poisson(sessions_mean * propensity / p_control)

    # 4. Konversion mit relativem Lift im Treatment
    p_effective = propensity * np.where(is_treatment, 1 + lift, 1.0)
    p_effective = np.clip(p_effective, 0.0, 1.0)
    converted = rng.random(n_users) < p_effective

    # 5. Umsatz: Lognormal, parametrisiert über den gewünschten Mittelwert.
    #    E[X] = exp(mu + sigma^2 / 2)  =>  mu = ln(Mittelwert) - sigma^2 / 2
    target_mean = revenue_mean * np.where(is_treatment, 1 + revenue_lift, 1.0)
    mu = np.log(target_mean) - revenue_sigma**2 / 2
    order_value = rng.lognormal(mean=mu, sigma=revenue_sigma)
    revenue = np.where(converted, order_value, 0.0)

    df = pd.DataFrame(
        {
            "user_id": np.arange(n_users),
            "group": np.where(is_treatment, "treatment", "control"),
            "pre_sessions": pre_sessions,
            "converted": converted.astype(int),
            "revenue": revenue.round(2),
        }
    )
    df.attrs["truth"] = {
        "p_control": p_control,
        "p_treatment": p_control * (1 + lift),
        "lift": lift,
        "revenue_per_order_control": revenue_mean,
        "revenue_per_order_treatment": revenue_mean * (1 + revenue_lift),
        "allocation": allocation,
        "seed": seed,
    }
    return df


def _validate(n_users, p_control, lift, allocation, revenue_mean,
              revenue_sigma, revenue_lift, sessions_mean, heterogeneity) -> None:
    """Fängt unsinnige Eingaben früh ab, statt stillschweigend Müll zu erzeugen."""
    if n_users < 2:
        raise ValueError("n_users muss mindestens 2 sein.")
    if not 0 < p_control < 1:
        raise ValueError("p_control muss zwischen 0 und 1 liegen.")
    if lift <= -1:
        raise ValueError("lift muss größer als -1 sein (relativer Effekt).")
    if p_control * (1 + lift) >= 1:
        raise ValueError("p_control * (1 + lift) muss kleiner als 1 sein.")
    if not 0 < allocation < 1:
        raise ValueError("allocation muss zwischen 0 und 1 liegen.")
    if revenue_mean <= 0 or revenue_sigma <= 0:
        raise ValueError("revenue_mean und revenue_sigma müssen positiv sein.")
    if revenue_lift <= -1:
        raise ValueError("revenue_lift muss größer als -1 sein.")
    if sessions_mean <= 0 or heterogeneity <= 0:
        raise ValueError("sessions_mean und heterogeneity müssen positiv sein.")
