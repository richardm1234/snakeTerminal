# Decisions

Collected from the git history and the write-ups.

- 2025-09-16: redraw with `erase()` instead of `clear()`, which flickered.
- 2026-11-22: game rules moved into `game.c` without ncurses, so players and trainers run headless.
- 2026-11-22: Q-table, DQN and CNN written from scratch in C, without ML libraries, each with a tutorial.
- 2026-11-24: starve penalty and hunger input added as experiments; later removed (below).
- 2026-11-29: the look-ahead plays and undoes moves on one board instead of copying the game.
- 2026-12-04: planner (tree search guided by the DQN), [PLANNER.md](PLANNER.md).
- 2026-12-05: training the network on the planner's games did not pay off; code kept at tag `alphazero`.
- 2026-12-05: default stays 128 hidden neurons; 256 measured worse ([DQN_UPGRADES.md](DQN_UPGRADES.md)).
- 2026-12-05: features that did not help (tail, hunger, starve and doom penalties) removed; their
  feature numbers stay reserved so old model files are rejected, not misread.
- 2026-12-05: the look-ahead never uses future food when playing.
- 2026-12-05: the planner remembers positions since the last meal, to stop it circling.
- 2026-12-15: sources in `src/`, docs in `docs/`, tests in `tests/`; `main` protected, and pull
  requests auto-merge unless they touch an important path (see `AGENTS.md`).
- 2026-12-19: `scripts/check` is the local gate. CI runs it beside the existing jobs, which stay
  independent of it.
