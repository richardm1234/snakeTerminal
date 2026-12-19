# snakeTerminal

This is a simple snake game which is played in the terminal written in C.

You need a C compiler, `make` and the ncurses headers (`libncurses-dev` on Ubuntu).

To run it in your terminal:

``` Bash
make
./snake (creates leaderboard.txt and appends to it)
./snake name.txt (creates name.txt)
```

# AI player (Q-learning)

The game includes a reinforcement learning agent written in plain C.

``` Bash
make            # builds snake, train, train_dqn, train_cnn and test
./test          # sanity tests: game rules, Q-learning, DQN and CNN
./train         # trains in well under a second, writes snake_q.bin
./snake         # pick "Watch AI(5)" in the menu
```

New to reinforcement learning? Read [RL_TUTORIAL.md](docs/RL_TUTORIAL.md), which explains
everything step by step using this code.

# AI player (Deep Q-Network)

A second agent replaces the Q-table with a small neural network, written from scratch in C
(no libraries).

``` Bash
./train_dqn --features view   # about 4 minutes on one core, writes snake_dqn.bin
./snake                       # pick "Watch DQN(6)" in the menu
```

`--features small` gives the network the same 14 inputs as the Q-table; `--features view`
gives it a 9×9 window around the head. [DQN_TUTORIAL.md](docs/DQN_TUTORIAL.md) explains how it
works and compares the two. `--features space` and `--features reach` add a few inputs
about the room each move leaves ([DQN_UPGRADES.md](docs/DQN_UPGRADES.md)).

# AI player (convolutional network)

A third agent swaps the DQN's fully connected network for a small convolutional one
(also from scratch, in `cnn.c`). Because a convolution reuses the same 3×3 filters
everywhere, it can look at a much bigger window around the head.

``` Bash
./train_cnn               # 9x9 window, the same inputs as --features view
./train_cnn --radius 9    # 19x19 window
./snake                   # pick "Watch CNN(7)" in the menu
```

[CNN_TUTORIAL.md](docs/CNN_TUTORIAL.md) explains convolutions, their backprop, and compares the
results with the DQN.

# AI player (planner: tree search + DQN)

The search half of AlphaZero: before each move, a Monte Carlo Tree Search tries a few hundred
possible futures, using a trained DQN to judge positions. No extra training.

``` Bash
./train_dqn --features reach --steps 1500000 --seed 4 --out reach_dqn.bin  # about 4 minutes
./snake --dqn reach_dqn.bin --plan 300 --look-depth 60 --look-budget 200000
                          # pick "Watch DQN(6)"; --seed N replays a game
```

This is the best setup so far: about 194 on average.

[PLANNER.md](docs/PLANNER.md) explains how it works, step by step, and how much it helps. Its
last section tries AlphaZero's other half, training the network on the planner's games
(`./alphazero`, kept at the git tag `alphazero`), and why that did not pay off here.

## Check

``` Bash
scripts/check   # formatting, -Werror build, tests, sanitizers and cppcheck (needs cppcheck)
```

CI runs the same script, plus a clang build, valgrind and actionlint.

## Layout

```
src/     all C sources and headers (game, Q-learning, DQN, CNN, look-ahead, planner, tools)
docs/    tutorials and write-ups (RL, DQN, DQN upgrades, CNN, planner), plan, architecture, decisions, design
tests/   unit tests, one file per area, run by `make check` (`make sanitize` and `make lint` add ASan/UBSan and cppcheck)
scripts/ check, the gate run before every commit
.github/ CI workflows, CODEOWNERS and the pull request template
Makefile builds the programs (snake, train, train_dqn, train_cnn, test, deaths) into the repo root
```

Models (`*.bin`) and the leaderboard are created in the folder you run from, so every command above works unchanged.

