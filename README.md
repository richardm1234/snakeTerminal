# SnakeTerminal

Snake in the terminal, and a series of AI players that learn to play it. The game, the neural
networks, the training and the tree search are all written from scratch in C, without any machine
learning libraries.

![The best AI player growing from an empty board to a score of 333](docs/images/planner.gif)

*The best player (a neural network plus tree search) scoring 333. Time-lapse: it starts move by move,
then speeds up to fit about 19 500 moves into 20 seconds.*

You can:

- **play Snake yourself**, at three speeds or in a colour-changing "funky" mode, with a leaderboard,
- **train an AI player** on your own computer, in under a second for the simplest one,
- **watch it play** in the terminal,
- **learn how it works**: every player has a [tutorial or write-up](#learn-how-it-works) that explains
  the code step by step.

## Quick start

You need Linux, `gcc`, `make` and the ncurses headers (`libncurses-dev` on Ubuntu).

```bash
make        # builds everything
./train     # trains the simplest AI player, takes under a second
./snake     # 1-4 to play yourself, 5 to watch the AI
```

<img src="docs/images/menu.png" alt="The start menu, with four difficulties and three AI players to watch" width="376">

| | Keys |
|---|---|
| Playing | WASD or arrow keys to move, `q` to quit |
| Watching an AI | `+` faster, `-` slower, `q` to quit |

Your scores go to `leaderboard.txt`; `./snake name.txt` uses another file. `./snake --seed N` puts the
food in the same places every time. Games with a chosen seed don't count for the leaderboard.

## The AI players

This is **reinforcement learning**: nobody tells the snake which move is right. It plays thousands of
games, gets a reward for eating and a penalty for dying, and works out which moves pay off. Each
player below fixes a weakness of an earlier one. The score is the number of times the snake ate.

| Player | How it decides | Average score |
|---|---|---:|
| Q-table | looks up the situation in a table of learned values | 40 |
| DQN | a neural network that sees the 9×9 cells around the head | 57 |
| CNN | a convolutional network on the same 9×9 cells | 54 |
| DQN + free space | also knows how much room each move leaves, and trains longer | 80 |
| ... + look-ahead | also skips moves that a search proves to be deadly | 114 |
| **DQN + planner** | **tries hundreds of possible futures before each move** | **194** |

The planner's network also knows whether each move still lets the snake reach its own tail. Its best
game scored 636, on a board with 684 cells.

These are averages over at least 100 games, and over several training runs except for the planner,
which uses one chosen network. The test games differ between rows, so read small gaps with care: DQN and
CNN are about equal. The write-ups have the details, including what did *not* help.

### Q-table

![The Q-table player scoring 37](docs/images/q-table.gif)

*A typical Q-table game, every move shown: 37 points. It only sees the cells touching its head and the
direction of the food, so it ends up trapped by its own body.*

```bash
./train --episodes 20000    # writes snake_q.bin
./snake                     # press 5
```

### DQN (Deep Q-Network)

A small neural network replaces the table, so the snake can take in far more of the board.

```bash
./train_dqn --features view    # about 4 minutes, writes snake_dqn.bin
./snake                        # press 6
```

`--features` chooses what the network sees. Each option from `view` on adds to the one before:

| Option | Inputs |
|---|---|
| `small` (default) | the same as the Q-table |
| `view` | the 9×9 cells around the head |
| `space` | plus the free space after each move |
| `reach` | plus whether the snake can still reach its tail after each move |

Add `--lookahead` to `./snake` to skip moves that a search proves to be deadly.

### CNN (convolutional network)

This network slides small 3×3 filters over the board, as image recognition does. That lets it handle
a larger window.

```bash
./train_cnn               # 9×9 window, about 3 minutes on 4 cores, writes snake_cnn.bin
./train_cnn --radius 9    # 19×19 window, about 28 minutes
./snake                   # press 7
```

### Planner: the best player

Before each move, a Monte Carlo Tree Search (the search used by AlphaZero) tries 300 possible futures
and asks a trained DQN how good each one looks.

```bash
# train the network once, about 5 minutes
./train_dqn --features reach --steps 1500000 --seed 4 --out reach_dqn.bin

# then press 6
./snake --dqn reach_dqn.bin --plan 300 --look-depth 60 --look-budget 200000 --delay 20
```

Add `--seed 15298355970843094676` to replay the game at the top of this page. `--delay` is the time
per move in milliseconds.

## Learn how it works

The tutorials assume no knowledge of reinforcement learning. Start with the first one.

1. [Reinforcement learning](docs/RL_TUTORIAL.md): the basics, using the Q-table
2. [Deep Q-Networks](docs/DQN_TUTORIAL.md): neural networks and backpropagation from scratch
3. [Convolutional networks](docs/CNN_TUTORIAL.md): convolutions, and why they didn't win here
4. [DQN upgrades](docs/DQN_UPGRADES.md): what helped, what didn't, and the look-ahead
5. [The planner](docs/PLANNER.md): tree search, and an attempt at AlphaZero-style training

## Development

```bash
make check       # tests only
scripts/check    # everything: strict build, tests, sanitizers and cppcheck (needs cppcheck)
```

CI runs `scripts/check` plus a clang build, valgrind and actionlint.

```
src/      the game, the AI players and the training programs
docs/     tutorials, write-ups and project notes; images/ holds the pictures above
tests/    unit tests, one file per area
scripts/  check, the script to run before every pull request
.github/  CI workflows, code owners and the pull request template
```

`make` puts the programs in the main folder: `snake`, `train`, `train_dqn`, `train_cnn`, `test` and
`deaths` (plays many games and reports how the snake died). Trained models (`*.bin`) and the
leaderboard are written to the folder you run from and are not part of the repository, so train a
player before you watch it.

[Architecture](docs/ARCHITECTURE.md) describes how the parts fit together, and
[Decisions](docs/DECISIONS.md) explains why.
