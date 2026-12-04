# The planner: tree search with a trained network

So far, every agent in this project decides by looking at the board *once*:
the network outputs a score for each move, and the best score wins. This
tutorial adds **thinking ahead**. Before each move, the planner tries a few
hundred possible futures and uses the network to judge where they lead.

This is the search half of AlphaZero, called Monte Carlo Tree Search (MCTS).
The network stays exactly as it is: the planner uses `long_dqn.bin`, trained
in [DQN_UPGRADES.md](DQN_UPGRADES.md), with no extra training. The other half
of AlphaZero (training the network from the planner's games) is a separate
step; see the end.

```sh
make
./snake --dqn long_dqn.bin --plan 300 --look-depth 60 --look-budget 200000
# pick "Watch DQN(6)" in the menu; + and - change the speed, q quits
```

All the code is in `planner.c` (under 300 lines).

---

## 1. Where we start: a veto

The best setup so far was the network plus the look-ahead from
[DQN_UPGRADES.md](DQN_UPGRADES.md): the network proposes its favourite move,
and an exhaustive search *vetoes* it if no sequence of moves survives
afterwards ("doomed"). That took `long_dqn.bin` from 86 to about 118.

But a veto only answers one yes/no question: *does this move kill me for
sure?* When two moves both survive, the network alone picks between them,
and the network only looks at the board as it is now. It cannot see that one
move leaves a tidy board and the other leaves a messy one that traps the
snake 100 moves later.

The planner asks a better question: *which move leads to the best future?*

## 2. The idea in one picture

```
                    now
          /          |          \
     straight       left        right        <- try each move ...
     /  |  \       /  |  \       (dead)
   ...  ...  ...  ...  ...  ...               <- ... and the moves after that
```

A full tree is far too big: 3 moves per step, 20 steps ahead is 3^20 ≈ 3.5
billion positions. MCTS grows only the interesting parts of it, one position
per simulation, and stops each path early by asking the network "how good
is this position?" instead of playing the game to the end.

## 3. One simulation

Each position in the tree (a `Node`) remembers, for each of its three moves:

- `q[a]`: what the network said about the move when the position was added,
- `n[a]`: how many simulations took that move,
- `w[a]`: the sum of the returns those simulations brought back.

A simulation starts at the root (the real board) and repeats:

**1. Select a move.** Pick the move with the highest

```
value(a) + c · prior(a) · sqrt(total visits) / (1 + n[a])
```

`value(a)` is the average return so far: `(q[a] + w[a]) / (1 + n[a])`, so
the network's guess counts as one extra visit. Before any simulation, it is
just the network's opinion. The second part is a bonus for moves that the
network likes (`prior`) but the search has tried rarely (small `n[a]`). It
shrinks each time the move is tried, so a move that keeps disappointing gets
abandoned, and a move nobody tried gets a chance.

This balance is called **exploration vs exploitation**. The formula is
AlphaZero's (PUCT). `c` sets the balance. (In the code, `value(a)` is first
rescaled to 0..1; section 6 explains why that was needed.)

**2. Step forward.** Play the move on a copy of the game. Three things can
happen:

- the snake dies: the return is `-10` (the death reward from training);
- it is a position the tree already has: go back to step 1 from there;
- it is a new position: add it to the tree and go to step 3.

**3. Evaluate.** Ask the network about the new position. Its best Q-value
says roughly how much food it expects from there on, discounted. That is
the return of this path: no need to play further.

**4. Back up.** Walk back up the path. At each step, the return becomes
`reward of that move + 0.95 × return below` (the same discount, γ = 0.95,
that the network was trained with), and the move's `n` and `w` are updated.

In C, the whole thing is one recursive function (`simulate` in `planner.c`,
shortened):

```c
static float simulate(int i) {
    Node *nd = &pool[i];
    int a = select_move(nd);                  // 1. select
    float G;
    if (nd->kind[a] == E_MOVE)                // known position: go deeper
        G = gamma * simulate(nd->child[a][0]);
    else {                                    // 2. a new position
        Game next = nd->g;
        game_step_rel(&next, a);
        int o = new_node(&next);              // 3. the network judges it
        G = gamma * pool[o].v;
    }
    nd->n[a]++;                               // 4. back up
    nd->w[a] += G;
    return G;
}
```

The real code adds meals (`+10`, see section 5) and deaths (`-10`).

**Choosing the move.** After all simulations, the planner plays the move
that was *visited* most, not the one with the best average. Visits are the
more reliable signal: a move with a lucky high average from 3 visits would
never have been visited 200 times unless it kept looking good.

The look-ahead veto stays as a safety net: if the most visited move is
provably doomed, the next one is played. So the planner never plays a move
the veto would forbid; it only chooses differently among the allowed ones.

## 4. A real decision

This position is from the game with seed `16564874474903843613`, the
worst of 100 games for the veto alone (score 60). With the planner, the same
game scores 181. Move 2965, length 106, heading left (`H` head, `T` tail,
`*` food):

```
########################################
#..................*...................#
#...ooooooooooooooooT..................#
#...o..................................#
#...o..................................#
#...o..................................#
#...o..................................#
#...oooooo.............................#
#........o.............................#
#....oo..oooooooooooooooooo............#
#..ooooooooooooooooooooo..o............#
#.oo..................oo..o............#
#.o..................Hooooo............#
#.oo..................oo...............#
#..oooooooooooooooooooo................#
#......................................#
```

The head is inside a box made of its own body. It has to wait in there until
the body moves out of the way.

| move | network's Q | visits (of 300) | average return |
|---|---|---|---|
| straight (left, along the box) | **−0.32** | 106 | −0.37 |
| left (down) | −0.46 | 66 | −0.39 |
| right (up) | −0.95 | **128** | **−0.34** |

All values are below zero: both the network and the search see trouble.
The network prefers straight, by a clear margin over right. The search tried
all three and found right slightly better on average, so it played right.

Was that a real difference or noise? To check, the game was replayed from
here twice: once with the planner's move and once with the network's, the
planner playing every move after that in both cases. With the network's
move, the snake was dead within 150 moves. With the planner's, it survived.

Most overrules are not this dramatic. The planner disagreed with the
network on 38% of all moves in this game. Of the 57 clearest overrules
(the network preferred its move by more than 0.3), the same replay check found
this one and one other where the network's move would have lost the game.
Most of the time either move is fine. The gain comes from many small
choices, plus the few that matter a lot, as here.

## 5. Food it cannot know

When the snake eats, the game puts new food on a random free cell. The game
decides that cell with its own random number generator, so a planner that
just copied the game and stepped forward would "know" where future food
appears. A real player cannot know that, so neither may the planner.

So in the tree, eating leads to a **chance node**: the planner throws away
the real next food and tries up to 4 *guessed* spots, each a random free
cell (with its own random numbers, not the game's). The value of eating is
the average over those guesses. This is how search handles dice in general
(Stochastic MuZero does the same idea, with learned chance outcomes).

Does the code really not peek? `test.c` checks it: it runs the planner on a
position where the snake is about to eat, then changes the game's hidden
random state and runs it again. The search must come out identical, visit
for visit. To check that this test can fail, a deliberately cheating version
of the planner (keeping the game's real next food) was run against it: it
fails, as it should. The veto runs in its fair mode (`--fair` in
[DQN_UPGRADES.md](DQN_UPGRADES.md)) for the same reason.

## 6. What went wrong

The first version scored *worse* on a few games than the network alone. What
went wrong, and the fixes, are the most instructive part of this tutorial.

**Snakes that circle forever.** 5 of the 30 tuning games ended at a score of 2:
the snake circled in a 2 × 2 square until it starved. The food was 31 moves
away, and from that far the network rates all three moves at about 2.0, with
differences of 0.05. The exploration bonus (`c = 3` at the time, worth about
0.9 after 100 simulations) was far larger than those differences, so the
search tried all moves about equally often. The near-ties went to "turn
left" every time, and four lefts make a square.

**Fix 1: rescale the values.** Before adding the bonus, the values of the
moves at each position are rescaled to 0..1 (worst 0, best 1), as MuZero
does. Now `c` means the same whether the moves differ by 0.05 or by 20.

That helped, but some games still circled. Now the opposite happened:
rescaling *inflated* differences of 0.01, which are pure noise, into "best
vs worst", and the noise decided.

**Fix 2: a prior, and a minimum range.** Two changes:

- The bonus is multiplied by a **prior**, as in AlphaZero: how much the
  network prefers the move (a softmax over its Q-values). When the search finds no real
  difference, the bonus follows the network, and the network (with the
  veto) never starved in 100 games.
- Value differences below 1.0 (a tenth of a meal) are not stretched: the
  range used for rescaling is at least 1.0. Small noise then stays small.

After both, 0 of the 100 test games starved at 300 simulations (section 7
has the one exception at 100). The lesson generalises: search amplifies
whatever signal it gets. Where the network's signal is weak (far
from food), the search must not pretend it is strong.

## 7. Results

All numbers are for `long_dqn.bin`, with the look-ahead veto at depth 60,
budget 200 000, and the same 100 games (the same food) for every row:

| | mean | median | worst | best | starved | think time per move |
|---|---|---|---|---|---|---|
| network alone (no search) | 85.6 | | | | | |
| veto alone | 118.5 | 116 | 60 | 203 | 0 | |
| **planner, 300 simulations** | **149.5** | 146 | 69 | 232 | 0 | 3.6 ms (max 28) |
| planner, 100 simulations | 152.8 | 148 | 2 | 252 | 1 | 1.2 ms (max 33) |

(The network-alone number is from the 500 evaluation games of
`train_dqn --eval 500`; the others are the same 100 games. The maximum think time comes from the veto,
not the tree.)

Because every row plays the same 100 games, they can be compared game by
game, which is much more precise than comparing two averages:

- **300 simulations vs the veto alone: +31.0 ± 4.4** points per game. The
  planner did better in 79 games, worse in 20.
- 100 vs 300 simulations: +3.3 ± 5.6, i.e. no measurable difference.
- 1000 simulations, tried on 10 of the games only (it is slow): 127.0, against
  140.2 for 300 simulations and 107.3 for the veto alone on the same 10.
  No sign that more simulations help.

So the gain comes from searching at all, not from searching a lot. That is
a sign of where the limit now is: the search can only be as good as the
network's judgement at the bottom of the tree, and more simulations just
average more of the same judgements. A better network (section 8) is the way
to make deeper search pay off.

The default is 300 rather than 100 for one reason: the one starved game.
At 100 simulations, game 34 still circled at score 2 (the problem from
section 6, not completely gone); 200, 300 and 500 simulations all get
through it. Far from food, the network's Q-values are weak, and with too
few simulations the search can still wobble into a loop. A network trained
on real values (section 8) should fix that at the root.

`c` was tuned on 30 *other* games (games 100–129), so the 100 games above
were never used to choose a setting. That matters: picking the best of
several settings on the same games you report would flatter the result.

| `c` (tuning games 100–129, 100 sims) | mean |
|---|---|
| 0.5 | 143.5 |
| 1 | 141.4 |
| 2 | 147.5 |
| veto alone, same games | 115.7 |

(Measured with the prior, before the minimum range of fix 2.) The
differences are within noise for 30 games, so `c = 1`, the middle, became
the default.

One honest caveat: the looping bug of section 6 was still showing up in the
test games, and fix 2 came from studying those games. No setting was chosen
by its score on them, but they did point at the bug.

Reproduce:

```sh
./deaths --games 100 --plan 300 --depth 60 --budget 200000 long_dqn.bin 2> games.txt
./deaths --games 100 --fair --depth 60 --budget 200000 long_dqn.bin   # veto alone
```

`games.txt` lists each game's score and seed; `./snake --dqn long_dqn.bin
--plan 300 --look-depth 60 --look-budget 200000 --seed S` replays it.
`--plan N` sets the simulations, `--c C` (`--plan-c C` in `./snake`) the
exploration, `--outcomes K` the food guesses per meal, `--no-veto` turns the
safety net off. `--skip N` starts at game N, to split a run over several
cores.

## 8. Next: the other half of AlphaZero

The planner is now a better player than the network it uses. AlphaZero's
second idea is to **train the network to imitate the planner**:

1. play games with the planner;
2. for every position, store which moves the search visited (a better
   policy than the network's) and how the game ended (a real value, not a
   guess);
3. train the network on that, so it predicts the planner's choices;
4. a better network makes a better planner: go to 1.

Each loop, the network learns what the search found, and the search starts
from a better guess. That is real training time, so it is worth doing only
now that we know the search helps.
