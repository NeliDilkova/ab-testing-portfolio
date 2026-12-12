# A/B Testing Portfolio

Hands-on-Fallstudien zu A/B-Tests: Methoden werden zuerst an **simulierten Daten mit bekanntem wahren Effekt** validiert und dann auf **öffentliche, echte Experimentdaten** angewendet.

## Struktur

```
src/abtest/   wiederverwendbare Funktionen (Simulator, Tests, Checks)
notebooks/    ein Notebook pro Modul
reports/      einseitige Experimentberichte
data/         Rohdaten (nicht im Repo, siehe data/README.md)
tests/        automatische Prüfungen des eigenen Codes
```

## Module

| # | Thema | Daten |
|---|---|---|
| 0 | A/A-Test: funktioniert der Test überhaupt? | Simulation |
| 1 | Design: Power, MDE, Stichprobengröße | Simulation |
| 2 | Grundauswertung: Bereinigung, z-Test, Konfidenzintervalle | Udacity `ab_data` |
| 3 | Retention & schiefe Metriken: Bootstrap, Guardrails | Cookie Cats |
| 4 | Fallstricke: SRM, Peeking, Mehrfachvergleiche | ASOS, Upworthy |
| 5 | (optional) CUPED & heterogene Effekte | Simulation, Criteo |
| ★ | Abschlussfall mit Experimentbericht | tbd |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # macht `import abtest` überall verfügbar
pytest                           # prüft den eigenen Code
```
