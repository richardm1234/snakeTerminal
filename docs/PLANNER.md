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
fails, as it should. The veto's look-ahead does not know future food either.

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
./deaths --games 100 --safe --depth 60 --budget 200000 long_dqn.bin   # veto alone
```

`games.txt` lists each game's score and seed; `./snake --dqn long_dqn.bin
--plan 300 --look-depth 60 --look-budget 200000 --seed S` replays it.
`--plan N` sets the simulations, `--c C` (`--plan-c C` in `./snake`) the
exploration, `--outcomes K` the food guesses per meal, `--no-veto` turns the
safety net off. `--skip N` starts at game N, to split a run over several
cores.

## 8. The other half of AlphaZero: learning from the planner

The planner is a better player than the network it uses (149.5 against
85.6). AlphaZero's second idea is to **train the network on the planner's
games**: if the network learns what the search found, the search starts from
a better guess next time, and so on. We tried it. It did not pay off here,
and why is worth knowing.

### What we built (`alphazero.c`)

One round:

1. **Play.** The planner (100 simulations, with the veto) plays 60 games
   with the current network. These are different games from the 100 used
   for evaluation (their own random seeds).
2. **Record** every position (about 300 000 per round) with a training
   target for each move the network can learn from:
   - the move the planner played: the real rewards of the next 10 moves,
     then the search's estimate from there ("10-step return", as in MuZero);
   - a move that dies at once: −10, exactly;
   - another move the search tried at least 10 times: the played move's
     target plus the search's estimate of how much better or worse it is;
   - a move the veto forbade, or one the search barely tried: nothing (we
     have no good value for it).
3. **Train.** Fit the network's three Q-outputs to these targets (Huber
   loss, Adam, learning rate 3·10⁻⁴, 2 passes), starting from the current
   network, on this round's and the previous round's positions.

The network keeps its shape (3 Q-values), so the planner, `./snake` and
`./deaths` work with it unchanged.

This code is no longer on `main` (it did not help); it is kept at the git
tag `alphazero`. `git checkout alphazero` gets that version, `git switch main`
comes back.

```sh
git checkout alphazero && make alphazero
for k in 0 1 2 3; do                       # 60 games, 4 processes in parallel
  ./alphazero play long_dqn.bin r1_$k.dat --games 15 --first $((k * 15)) &
done; wait
./alphazero train long_dqn.bin az_r1.bin r1_*.dat
./deaths --quick --games 100 az_r1.bin    # the network alone
./deaths --quick --games 100 --plan 100 --depth 60 --budget 200000 az_r1.bin
```

Round 2 plays with `az_r1.bin`, uses `--first 100` to `145` (new games),
and trains on `r1_*.dat r2_*.dat`. A round takes about 5 minutes on 4 cores,
plus the evaluation.

### Two mistakes on the way

**Targets on different scales.** The first version used the search's own
estimate as the target for the moves *not* played, and the real return for
the move played. But the search's estimate turned out to be about 2 points
*lower* than what really happened (the old network expects less than the
planner achieves). So every position taught the network "the move the
planner played is 2 points better than the others", whatever the search
said. The network learned to copy the planner (agreement went from 65% to
86%) and dropped to 67.9 alone. The fix is the "played move's target plus
the search's difference" rule above: all three targets get the same real
anchor.

**Noisy targets.** Using the whole real return to the end of the game made
the targets noisy: where food appears is luck, and every meal adds its own
luck. The 10-step return cut the training error a lot (held-out loss 3.3 →
2.4), but changed the scores by less than the noise. So noise was not what
held it back.

### Results

The same 100 games as in section 7, each round compared with the start,
game by game:

| | network alone | planner (100 sims) | search's error |
|---|---|---|---|
| `long_dqn.bin` (start) | 83.2 | 152.8 | −1.8 |
| round 1 | 76.7 (−6.5 ± 3.2) | 141.7 (−11.1 ± 5.6) | −1.8 |
| round 2 | 69.2 (−14.1 ± 3.1) | 154.3 (+1.5 ± 5.2) | −1.2 |
| round 3 | 64.3 (−18.9 ± 3.0) | 151.8 (−1.0 ± 6.1) | −0.9 |

"Search's error" is the search's estimate for the move it played minus the
real return that followed, averaged over the self-play positions.

Three rounds, and:

- **The network alone gets worse every round.** It agrees with the planner
  more and more (65% → 86%) but plays worse on its own.
- **The planner does not get better.** After a dip in round 1 it is back to
  where it started, within noise.
- **The network does get more accurate** at predicting what the planner will
  achieve: the search's error shrank from −1.8 to −0.9.

### Why, as far as we can tell

These are explanations that fit the numbers, not proven causes.

**It learns the values of a player with a safety net.** The targets are what
the *planner* achieves from a position, and the planner has the search and
the veto to get it out of trouble. A risky move is worth more to a player
that will be rescued. The network alone has no rescue, so values learned
from the planner make it bolder than it can afford. It also only ever sees
the positions the planner gets into, which are the good ones. The bad
positions it reaches when playing alone are no longer in its training data,
so it forgets about them.

**More accurate values are not better decisions.** The planner chooses by
comparing moves. The network got better at the overall level of a position
(the search's error halved) but not, it seems, at the *differences between
moves*, which is what the search needs. The level is easy: it is roughly
"how far is the food". The differences are about traps far ahead, and a
network that sees a 9 × 9 window plus three free-space numbers may simply
not have the information to judge them.

**It is small and short.** AlphaZero trained on millions of games, with a
large network and a separate policy output. Here: 180 games, two small
hidden layers, and 3 Q-values doing both jobs. It might work at a much
larger scale. But nothing in three rounds pointed upwards for the network
alone, so we stopped there rather than spend hours on hope.

### What this means

The search is the strong part: it turns an 83-point network into a
150-point player without any training. Training the network on the search's
games, as done here, did not make either one better. The trained models are
`az_r1.bin` to `az_r3.bin` (`az_r1_unanchored.bin` and `az_r1_mc.bin` are
the two first attempts); the best setup is still `long_dqn.bin` with the
planner.

## 9. A better judge: the `reach` inputs

Section 8 ended with a guess: the network may lack the *information* to judge
traps far ahead, and more neurons don't help with that (256 neurons were
worse, see [DQN_UPGRADES.md](DQN_UPGRADES.md)). So instead of a bigger
network, we gave it more information: for each move, can the head still
follow its own tail afterwards? (`--features reach`, details in
DQN_UPGRADES.md.)

Alone, the new network is no better (78.6 vs 80.3 over 6 seeds). With the
planner, it is much better. Each of the 6 `reach` seeds against `long_dqn.bin`
(the best `space` model, 152.8), on the same 100 games:

| planner, 100 sims, games 0–99 | mean | vs `long_dqn.bin` |
|---|---:|---:|
| reach seed 1 | 171.1 | +18.3 ± 6.4 |
| reach seed 2 | 191.1 | +38.2 ± 7.3 |
| reach seed 3 | 167.6 | +14.8 ± 6.4 |
| reach seed 4 | 198.4 | +45.5 ± 8.2 |
| reach seed 5 | 177.5 | +24.7 ± 7.4 |
| reach seed 6 | 156.4 | +3.5 ± 6.2 |

Five of six seeds help clearly, by very different amounts; seed 6 not at
all. (`space` seeds 4 and 6 with the planner score 153.9 and 155.9, about
the same as `long_dqn.bin`, so it is the inputs, not the seed.)

Why would an input that doesn't change the network's own play help the
search so much? The search looks at hundreds of positions per move, many of
them in situations the snake would never walk into on its own, and the
network's value is all it knows about each of them. "Can I still reach my
tail from here?" is the most useful single fact about such a position, and
now the network sees it.

Because the seeds differ this much, the model was picked fairly: by the training's own 500-game evaluation
(seed 4 scored best, 89.5), not by the planner games. Then it was checked on
**100 fresh games** (200–299) that neither model had been chosen on, at the
default 300 simulations:

| planner, 300 sims, games 200–299 | mean | median | worst | best |
|---|---:|---:|---:|---:|
| `long_dqn.bin` (space) | 157.1 | 154.5 | 72 | 250 |
| **`reach_dqn.bin`** (reach, seed 4) | **194.3** | 188 | 86 | **636** |

**+37.2 ± 7.5** points per game; better in 66 games, worse in 33. The best
game filled 636 of the board's 684 cells before it starved: near a full
board the food is often walled in by the snake's own body.

(An earlier version of this section said 191.2, best 333, and that 2–3
games in 100 starved. Wrong: `./deaths` stopped every game at 20 000 moves,
and the best `reach` games are still alive by then. Those games were cut
off, not starving. `./deaths` now plays every game to its real end.)

The cost: the three extra inputs mean three tail checks per position, so the
planner thinks about twice as long (about 7 ms per move at 300 simulations).

```sh
./snake --dqn reach_dqn.bin --plan 300 --look-depth 60 --look-budget 200000 --delay 20 \
        --seed 15298355970843094676     # the 333 game; about 19 500 moves
```

This is the best setup so far: 194 on average, from 83 for the network
alone. The search did most of the work, and the right input made the search
much better.

## 10. Going in circles, again: a memory

Played to their real end, the 600 games of the six seeds above still had 4
that starved early, at a score of 0 to 3 (seeds 1 and 3), and so did one
`long_dqn.bin` game. 300 simulations fixed only one of the four. Here is
seed 3's game, move by move (`value` is the search's average per move:
straight, left, right):

```
head 29,18  food 6,16 | visits   0 150 150 | value -10.00  1.56  1.55
head 30,18            | visits 144 156   0 | value   1.56  1.56 -10.00
head 30,17            | visits  99 110  91 | value   1.59  1.60  1.59
head 29,17            | visits 103 108  89 | value   1.61  1.62  1.60
head 29,18  (the same position as 4 moves ago, and so on until it starves)
```

The food is 23 cells away, much further than the search looks. Every safe
move is worth about 1.6, the search can't tell them apart, and the snake
circles a 2 × 2 square in the corner. This is the loop of section 6, in
a form the fixes there don't catch.

The fix uses one fact about the game: between two meals nothing is random.
The same body, heading and food always lead to the same future. So if the
snake comes back to a position it already had since its last meal, it is
going in circles, and circling ends in starving. The planner now keeps a
memory of the positions since the last meal (a hash set, emptied at every
meal) and does not choose a move that leads back into one, unless every safe
move does. Chess programs treat a repeated position specially for the same
reason.

It only ever changes a move that would repeat a position, which normal play
almost never does. Measured, paired on the same games:

| | without memory | with memory |
|---|---:|---:|
| reach seed 1, 100 sims, games 0–99 | 171.1, 3 starved | 176.5, 0 starved |
| reach seed 4, 300 sims, games 200–299 | 194.3 | 194.3 (all 100 games identical) |

On seed 1, exactly the 3 looping games changed (they now score 156–208), and
the other 97 are identical, move for move. The looping seed 3 game scores 262,
and `long_dqn.bin`'s looping game 125. The 333 game replays unchanged.

What is left: near a full board (600+ of 684 cells), a few games starve
because the food is walled in. That is a different problem (endgame play,
see the `hamilton` branch for a player that fills the board).

`--no-memory` (in `./snake` and `./deaths`) switches the memory off.
