"""Offline preparation of real-data inputs (WRDS, EDGAR, TAQ) into the Drive layout.

These steps run once, before `newsalpha run`, and write to <data.root>/raw and
<data.root>/interim. The pipeline itself never talks to WRDS.

    newsalpha prep-events --config configs/wrds_earnings.yaml   # IBES + 8-K -> earnings events
    newsalpha pull-taq    --config configs/wrds_earnings.yaml   # TAQ NBBO + trades around events
"""
