# Temporal checkpoint selection

[Results](reports/temporal-confirm/RESULTS.md) · [Data sources](reports/temporal-confirm/DATA.md) · [Frozen protocol](reports/temporal-confirm/PROTOCOL.md) · [Reproduction](reports/temporal-confirm/REPRODUCE.md)

The study chooses checkpoints on 35 development subjects and checks the decisions on 29 SituatedQA and 48 TempLAMA subjects. The stored scores support CPU replay of paired intervals, layout controls and selection decisions.

Run `.venv/bin/python replay.py` from the repository root, or activate that environment and run the individual commands from this directory. The [new date-label experiment](../verification/replay/README.md) uses 80 additional TempLAMA subjects and reports the previously studied SituatedQA panel separately.
