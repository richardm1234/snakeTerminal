# Architecture

Plain C, built by the `Makefile`. The only libraries are ncurses (the game screen), libm and,
optionally, OpenMP (CNN training).

## Parts

All in `src/`:

| Files | Holds |
| --- | --- |
| `game.[ch]` | The rules and the game's random generator. No screen, no sleeping |
| `snake.c` | The `snake` program: menu, drawing, keys, leaderboard, watching a player |
| `qlearn.[ch]` | Q-table player: 14-bit state, update, save and load |
| `nn.[ch]` | Fully connected network, Adam, optional dueling head, save and load |
| `dqn.[ch]` | Network inputs (features), replay buffer, DQN training step |
| `cnn.[ch]` | Convolutional network and its training step |
| `lookahead.[ch]` | Search over move sequences: is a position doomed? |
| `planner.[ch]` | Monte Carlo Tree Search guided by a DQN |
| `train.c`, `train_dqn.c`, `train_cnn.c` | Headless trainers, one program each |
| `deaths.c` | Plays many games with DQN models and reports how they die |

`tests/` has one file per area, all linked into one `test` program (`tests/check.h`).

## Data flow

1. A trainer plays games through `game.c`, learns from them and writes a model file
   (`snake_q.bin`, `snake_dqn.bin`, `snake_cnn.bin`) into the current folder.
2. `snake` or `deaths` loads a model, turns each position into inputs, picks a move and passes it
   back to `game.c`. A DQN move can go through the look-ahead veto or the planner first.
3. After a human game, `snake` appends name and score to `leaderboard.txt` (or the file given).

## Rules the code relies on

- `game.c` stays free of ncurses, sleeping and global game state, so trainers and tests run it
  headless.
- Randomness in a game comes from `Game.rng` (`game_rand`), so the same seed and player replay the
  same game.
- Actions of an agent are relative: straight, left, right.
- Feature numbers are stored in model files and never change; 2 and 3 are retired.
- `FEAT_MAX <= NN_MAX` (checked at compile time): network inputs count as a layer.
- Model files start with a magic string that the loader checks.
- Starving (`100 * length` steps without food) ends an episode but is not learned as a death.
- While playing, neither the look-ahead nor the planner knows where future food appears. Only the
  after-game analysis in `deaths.c` sets `look_knows_future`.
