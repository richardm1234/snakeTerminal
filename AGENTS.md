# SnakeTerminal

Terminal Snake in C plus a reinforcement-learning ladder: Q-table, DQN, CNN, look-ahead, tree-search planner. The owner is learning RL, so keep explanations basic and tutorial-style.

## Check before every PR

`scripts/check`: trailing whitespace, a `-Werror` build, `make check`, `make sanitize`, `make lint`. It must be green; CI runs it plus valgrind and a gcc/clang `-Werror` build. Long training runs and benchmarks are not part of it.

Add a test in `tests/test_<area>.c` for every behaviour change. A new test file needs a `run_<area>_tests` declaration in `tests/check.h` and a call in `tests/test_main.c`.

## Merging

`main` is protected. Open a PR; it squash-auto-merges when green.

- A PR touching an *important path* (`.github/`, `Makefile`, `tests/`, `src/game.[ch]`, `src/dqn.[ch]`) fails "Human review gate" on purpose. Leave it open and tell the owner. The owner merges it with the ruleset bypass; use no admin bypass yourself.
- Keep `.github/CODEOWNERS`, the regex in `ci.yml`, and the regex in `auto-merge.yml` identical.
- Set workflow `permissions:` per job. A top-level `write` block made runs fail at startup with no message.
- A PR marked "behind" needs `gh pr update-branch <n>`; auto-merge will not do it.

## Experiments and results

- Finished experiments live at git tags (`git tag`), not branches: `alphazero`, `bigger-net`, `tail-reach`, `dqn-*`. Read the tag and `docs/DQN_UPGRADES.md` before re-adding a removed feature (tail, hunger, doom).
- Games replay exactly from their seed. Best setup: `reach_dqn.bin` plus `--plan 300`, seed `15298355970843094676` gives 333 points (recipe in README and `docs/PLANNER.md`). Any change to game rules or features moves every number in `docs/`; rerun and update them.
- Model files (`*.bin`, `*.dat`) are untracked. A fresh clone must train `reach_dqn.bin` first.
- Run at most 4 training jobs at once.

## Docs

- `docs/PLAN.md`: goal and next steps. Read before starting a feature.
- `docs/ARCHITECTURE.md`: parts, data flow and the rules the code relies on. Read before changing structure.
- `docs/DECISIONS.md`: past choices and why. Read before reversing one, and add an entry when you make one.
- `docs/DESIGN.md`: how the terminal screen looks. Read before changing what is drawn.

Secrets and personal data stay out of the repo.

Read `docs/PLANNER.md` before touching `planner.c` or `lookahead.c`, `docs/DQN_UPGRADES.md` before `dqn.c` or `train_dqn.c`, `docs/CNN_TUTORIAL.md` before `cnn.c`. Update the doc in the same PR.

## Local quirks

`omp.h` is missing for clang here; `cnn.c` falls back to one thread without OpenMP, so build clang with CC=clang CFLAGS without `-fopenmp`.
