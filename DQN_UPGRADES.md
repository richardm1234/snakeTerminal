# DQN upgrades

Four standard improvements to the DQN from [DQN_TUTORIAL.md](DQN_TUTORIAL.md),
each made on its own branch so it can be tried alone (the branches are now
git tags, see below). Each one is a command-line
flag that is off by default: without the flag, every branch trains exactly
like `main` (same seed, same log, digit for digit).

| Tag | Flag | What changes | Files |
|---|---|---|---|
| `dqn-double` | `--double` | how the target is computed | `dqn.c` |
| `dqn-nstep` | `--nstep N`, `--gamma G` | what goes into the replay buffer | `dqn.c`, `train_dqn.c` |
| `dqn-dueling` | `--dueling` | the network's output layer | `nn.c` |
| `dqn-per` | `--per` | which transitions get replayed | `dqn.c` |
| `dqn-combined` | all of the above | merges the four branches; adds `--eval GAMES` | |
| `dqn-starve` | `--starve-penalty P`, `--features hunger` | the reward and one input; see the end | `train_dqn.c`, `dqn.c`, `snake.c` |
| `dqn-doom` | `--doom-penalty P`; `./snake --lookahead` | the reward; a search at play time | `lookahead.c`, `train_dqn.c`, `snake.c` |
| `main` | `--features space` | three inputs: the room each move leads into | `dqn.c` |

All of them are merged into `main`, so the flags work there, except the
ones that did not help: `--starve-penalty`, `--doom-penalty` and
`--features hunger` were removed from `main` later (and `--features tail`
from [DQN_TUTORIAL.md](DQN_TUTORIAL.md)). Each finished branch was turned into
a git tag of the same name: a fixed bookmark on its last commit. To see or
run that version:

```sh
git checkout dqn-double && make && ./train_dqn --features view --double --seed 1
git switch main     # back to the current version
```

The motivation is the plateau at the end of [CNN_TUTORIAL.md](CNN_TUTORIAL.md):
a bigger, better network and a bigger window did not raise the score, so the
limit is more likely in how DQN learns than in what the network can see.

---

## 1. Double DQN (`dqn-double`)

**Problem.** The target is `r + γ · max_a Q_target(s', a)`. Every Q-value has
some error, and the `max` picks the action whose error happens to be the most
positive. So the target is biased upwards, and that bias feeds into the next
targets. This is the "inflated max Q" seen with the 19×19 CNN.

**Fix.** Use two different networks for the two jobs in the `max`: the
online network *chooses* the next action, the target network *values* it.

```
a* = argmax_a Q_online(s', a)
y  = r + γ · Q_target(s', a*)
```

An action whose online value is too high by chance usually isn't also too
high in the target network, so the errors stop adding up. The cost is one
extra forward pass per sample. Code: `dqn_target_double` in `dqn.c`.

## 2. n-step returns (`dqn-nstep`)

**Problem.** A 1-step target moves information back one step per update. A
death 30 steps after the fatal turn has to be passed back through 30
"generations" of targets before the turn's Q-value hears about it. On top of
that, γ = 0.95 shrinks a reward 30 steps away to 0.95³⁰ ≈ 0.21 of its size.

**Fix.** Store the sum of the next n rewards instead of one, and bootstrap
n steps later:

```
y = r_t + γ r_{t+1} + ... + γ^(n-1) r_{t+n-1} + γ^n · max_a Q_target(s_{t+n}, a)
```

The trainer keeps the last n (state, action, reward) triples in a small queue
and only pushes a transition once its n rewards are known. If the snake dies
first, the waiting transitions get the rewards up to the death and no
bootstrap. If it starves (a time limit, not a real ending) they are dropped.
`--gamma` lets the horizon grow too: 0.99 keeps 0.99³⁰ ≈ 0.74 of a reward 30
steps away.

The catch: the n rewards come from the policy that was playing *then*,
including its random ε moves, so long n-step returns are slightly off for
the current policy. Small n (3–5) is the usual compromise.

## 3. Dueling head (`dqn-dueling`)

**Idea.** In most Snake states all three moves are about equally good: what
matters is how good the *state* is. A plain network has to learn that value
three times, once in each output. A dueling network splits it:

```
Q(s, a) = V(s) + A(s, a) − mean_b A(s, b)
```

V(s) is one number shared by all actions, and A(s, a) is how much better
action a is than average. Every training sample updates V, even though it
only has a target for one action. Subtracting the mean makes the split
unique (otherwise V + c and A − c would give the same Q).

Here the head is the cheap version: the last layer simply gets a 4th output
for V, and both share the hidden layers (the paper gives V and A separate
hidden layers). Backprop through the combination is two lines:
`dQ(a)/dV = 1` and `dQ(a)/dA(b) = [b = a] − 1/3`. A gradient check in `test.c`
covers it. Dueling nets are saved with their own file magic (`SNAKEND`), so
"Watch DQN" in the game loads them like any other.

## 4. Prioritized replay (`dqn-per`)

**Problem.** Uniform sampling spends most updates on transitions the network
already predicts well (moving through empty space), and rarely sees the
interesting ones (deaths, eating).

**Fix.** Sample transition i with probability proportional to
`(|TD error_i| + 0.01)^α`, with α = 0.6. New transitions get the largest
priority seen so far, so each is replayed at least once soon. Each sampled
priority is refreshed with its new TD error.

This changes the data distribution, which would bias the learned Q-values, so
each sample's gradient is scaled by an importance weight
`(N · P(i))^(−β)`, normalised so the largest in the batch is 1. β grows
from 0.4 to 1 over training, with full correction by the end.

Sampling in proportion to 50 000 changing priorities needs a **sum tree**: a
binary tree whose leaves are the priorities and whose every parent holds the
sum of its two children. The root is the total. To sample, pick
`u · total` and walk down: go left if it falls inside the left child's sum,
otherwise subtract that sum and go right. Both sampling and updating are
O(log N). Code: `replay_sample` and `tree_set` in `dqn.c`.

---

## Results

`--features view`, 600 000 steps, all other settings as in `train_dqn.c`.
"Score" is the greedy average over 100 games after training; "max Q" is the
logged average of max_a Q(s, a) at the end of training.

| Config | Score (seeds 1 / 2 / 3) | Mean | Max Q at end |
|---|---|---:|---:|
| baseline (`main`) | 59.8 / 52.1 / 58.5 | **56.8** | ~4 |
| `--nstep 3` | 55.0 / 56.5 / 49.5 | 53.7 | 4.3 |
| `--per` | 49.0 / 56.9 / 54.0 | 53.3 | 4.2 |
| `--dueling` | 51.7 / 56.1 / 49.9 | 52.6 | 4.0 |
| `--double` | 51.5 / 53.1 / 51.2 | 51.9 | 3.9 |
| `--nstep 3 --gamma 0.99` | 50.3 / 33.7 / 50.5 | 44.8 | 17 |
| `--gamma 0.99` | 47.8 / 0.0 / 0.0 | 15.9 | 13 / 37 / 44 |

**No upgrade beats the baseline on its own.** Be careful reading more into it
than that. With only 3 seeds, the spread between seeds (the baseline alone
ranges from 52 to 60) is as large as the gaps between rows, so "slightly
worse" is not proven either. Five more seeds per row were started and
stopped before finishing; the table needs them before ranking the rows.

**γ = 0.99 breaks plain DQN.** In two of three runs the snake never learned to
eat (score 0), yet max Q kept climbing, peaking near 96 at 340k steps:

```
   steps episodes  avg(100)    max    eps     loss    max Q
  220000     5715      0.05      3  0.274   2.1866    61.38
  280000     6863      0.01      3  0.076   2.6798    86.55
  340000     7537      0.00      3  0.010   2.1052    96.49
```

No real return in this game is anywhere near 96. This is the overestimation
spiral from section 1: with γ = 0.99 a value can grow up to 1 / (1 − γ) = 100
times the reward before the discount stops it. Each `max` adds a little
upward error, and the bootstrap feeds it back in. The agent learns to loop
safely, which never gets corrected, because starving ends the episode
without a penalty.

**n-step partly rescues it.** With `--nstep 3`, real rewards reach the
Q-values three times faster and anchor them: max Q settles around 17 instead
of 40, and two of three seeds play normally.

**What this suggests for combining.** The longer horizon the plateau seems to
need (section 2) only works if the targets don't run away. That is exactly
what Double DQN is for, and what n-step helps with. So the first combination
to try is **`--double --nstep 3 --gamma 0.99`**. On its own, Double changed
little at γ = 0.95, where max Q stayed small anyway.

Open questions:
- **More seeds:** 5 more per row before ranking the single upgrades. The
  combination below uses 5 seeds.
- **Longer training:** does training much longer (3M steps) help the
  baseline? That run was stopped at 1.1M steps, still exploring
  heavily (ε = 0.27), so it says nothing yet.
- **Starvation penalty:** would a penalty for starving (or treating it as a
  death) stop the "loop forever" policy that γ = 0.99 found?

## Combining: `--double --nstep 3 --gamma 0.99`

Branch `dqn-combined` merges all four branches; the flags can be used
together. It also adds `--eval GAMES`. 500 evaluation games instead of 100
make each score about 2× less noisy. With no flags it still trains exactly
like `main`, so the baseline below was re-run with the same binary: 5 seeds,
500 games each.

| Config | Score (seeds 1–5) | Mean | Max Q at end |
|---|---|---:|---:|
| baseline | 56.6 / 50.7 / 58.8 / 50.6 / 57.3 | **54.8** | ~4 |
| `--double --nstep 3 --gamma 0.99` | 57.4 / 51.1 / 44.9 / 50.1 / 47.9 | 50.3 | ~17 |

**Double DQN fixes the γ = 0.99 blow-up.** All 5 seeds learn normally. With
γ = 0.99 alone, 2 of 3 collapsed, and with n-step alone 1 of 3 fell to 34.
Max Q stays at about 17 throughout. That is plausible for γ = 0.99 rather
than inflated: eating every ~25 steps, forever, is worth
10 · 0.99²⁵ / (1 − 0.99²⁵) ≈ 35, and real games end. The same sum with
γ = 0.95 gives ≈ 4, which is exactly the baseline's max Q.

**The longer horizon does not raise the plateau.** The combination is
4.5 points below the baseline. With a seed-to-seed spread of about ±4 that is
suggestive (about 1.7 standard errors) but not proven. Either way, it is
clearly not the jump that "the agent can't see far enough ahead in time"
predicted. The learning curves rise to about 40 per game during training
(ε = 0.01) by 400k steps, then go flat, like the baseline.

So the main hypothesis from CNN_TUTORIAL.md is now weakened. The plateau did
not move with a better network, a bigger window, or a longer horizon with
stable targets. What's left is mostly outside DQN itself: the reward
(starving costs nothing), the information in the input (the view shows where the body is but not
which parts will move away first, and the 19×19 CNN that saw the whole board
did no better), or a real limit of a greedy one-step policy, which search would
address.

## Starving: a penalty and a hunger input (`dqn-starve`)

Tag `dqn-starve` builds on `dqn-combined` and adds (the two flags are no
longer on `main`; `git checkout dqn-starve` has them):

- **`--starve-penalty P`:** starving (no food for 100 × length steps) ends the
  episode like a death, with reward −P. Without the flag it stays a time
  limit, with no penalty.
- **`--features hunger`:** the view plus one input, steps since food ÷ the
  starvation limit. Without it the network cannot see the limit coming.
- **In the game:** Watch modes show the same counter ("Hunger: 4 / 300").
  `./snake --dqn FILE` (or `--cnn FILE`) plays any model without copying it
  over `snake_dqn.bin`.

5 seeds, 500 evaluation games each, P = 10 (the same as a death):

| Config | Score (seeds 1–5) | Mean |
|---|---|---:|
| baseline (from above) | 56.6 / 50.7 / 58.8 / 50.6 / 57.3 | **54.8** |
| `--starve-penalty 10` | 49.6 / 50.3 / 45.2 / 49.1 / 51.8 | 49.2 |
| `--features hunger --starve-penalty 10` | 51.3 / 50.2 / 49.3 / 55.7 / 50.4 | 51.4 |
| hunger + penalty + `--double --nstep 3 --gamma 0.99` | 52.1 / 43.1 / 54.1 / 52.0 / 57.1 | 51.7 |
| `--gamma 0.99 --starve-penalty 10` | 1.1 / 0.0 / 0.0 / 35.9 / 0.0 | 7.4 |

How the games end, measured over 200 greedy games per model:

| Model | Avg steps | Died | Starved |
|---|---:|---:|---:|
| baseline, seed 1 | 1264 | 200 | 0 |
| `--starve-penalty 10`, seed 1 | 1051 | 200 | 0 |
| `--gamma 0.99`, seeds 2 and 3 | 101 | 0 | 200 |
| `--gamma 0.99 --starve-penalty 10`, seeds 2 and 3 | 101 | 0 | 200 |

**A trained snake never starves.** Every game of the good models ends in a
death, so starving was never what held the score down. The penalty only
helps where the policy has collapsed into circling, and there it is too
weak.

**The penalty costs about 5 points.** Starving ends at a moment the view
can't predict, so those −10 endings add noise to the values. The hunger
input wins back about 2 of the 5 points. This matches what you'd expect:
the input makes the ending predictable again, but it doesn't remove the
cost.

**The penalty does not stop the γ = 0.99 collapse.** The collapsed models
still circle until they starve, at 101 steps with length 1, and max Q
reached 165 in one run. These snakes eat nothing, so their true value is
at most 0, and below 0 once starving costs −10. Even a snake eating every
25 steps would only be worth about 35. A −10 penalty can't compete with a
value that is wrong by 150+. The fix is Double DQN, not the reward.

**Conclusion.** The plateau is about dying, not starving. The next questions
are *how* the snake dies (walls or its own body, and how long before that
the game was already lost), and whether looking a few moves ahead (search)
avoids those deaths.

## How the snake dies (`deaths.c`)

`./deaths model.bin` plays greedy games and inspects every death. The key
idea is a **doomed** state: one where *no* sequence of moves survives the
next `len` steps (by then the whole body has moved on, so a survivor would
be out of the trap). A depth-first search over all move sequences decides
it, on copies of the game. Walking back from each death to the last state
that was not doomed shows *when* the game was really lost.

1000 deaths of the 5 baseline models (200 each), and 946 of the 5
`--double --nstep 3 --gamma 0.99` models:

| | baseline | combined |
|---|---:|---:|
| hit its own body | 98.8 % | 97.6 % |
| hit a wall | 1.2 % | 2.4 % |
| lost on the fatal move itself (doomed 0 moves) | 13 % | 28 % |
| lost 1 move before | 5 % | 10 % |
| lost 2–9 moves before | 52 % | 44 % |
| lost 10–19 moves before | 28 % | 17 % |
| lost 20+ moves before | 3 % | 1 % |

When it first becomes doomed, the free area the head can still reach is
only about **¼ of the snake's length** (0.21–0.28). That's a pocket closed off
by its own body.

**Reading it.**
- **The snake essentially never misjudges walls.** It traps itself.
- **Most games are lost several moves before the crash.** Only 18 % of
  baseline deaths could have been avoided at the last moment, so a sharper
  Q-value for "the next cell is deadly" would not help much. The mistake is
  walking into a pocket that closes behind it, and the network can't see
  that coming.
- **The longer horizon trades one kind of death for another.** The combined
  models fall into fewer deep traps (18 % vs 31 % at 10+ moves), but make
  twice as many last-moment mistakes (38 % vs 18 %). With γ = 0.99, every
  value is larger (max Q ≈ 17 vs 4), so the −10 for dying is relatively
  smaller. That would explain both effects, but it is a guess.

### Does looking ahead help? (`./deaths --safe`)

The same baseline networks, unchanged, with one rule added at play time:
take the network's best move, unless the search says it leads to a doomed
state. In that case take the next best, so the network still steers. The
search is capped at 30 moves and 20 000 nodes per check. 100 games per
model:

| Model | Plain | With look-ahead | Best game |
|---|---:|---:|---:|
| baseline seed 1 | 57.1 | 85.5 | 140 |
| baseline seed 2 | 50.9 | 88.4 | 123 |
| baseline seed 3 | 58.5 | 92.5 | 125 |
| baseline seed 4 | 49.5 | 78.1 | 118 |
| baseline seed 5 | 57.8 | 91.9 | 135 |
| **mean** | **54.8** | **87.3** | |

**+59 %, with no training.** Every earlier change moved the score by a few
points; this moves it by 30. With look-ahead, no death happens within 1
move of being doomed, and almost all remaining deaths come from traps that
close more than 10 moves out (beyond what the capped search sees) or from
searches that ran out of budget.

Caveat: this first search used the game's random generator, so it knew
where the next food would appear. A fair version only knows the food on the
board now. It turned out not to matter for this filter: the 300 depth-30
games of the three `space` models were identical move for move. Still, the
look-ahead is now always fair when playing; only the after-the-game death
analysis in `./deaths` uses the real future.

These numbers are from the first version of the search. The current one
(next section but one) settles more positions and scores higher; see the
table at the end.

**Conclusion.** The ceiling around 55 is not about how DQN learns. It's that
a one-step greedy policy can't foresee traps that close several moves later.
Search is the next step: first this kind of filter as a proper
feature, then a planner that uses the network's values to judge the leaves
of a look-ahead tree (the AlphaZero idea).

### Training on doom (`--doom-penalty P`)

(Removed from `main` later; `git checkout dqn-doom` has it.)

If the search knows when a trap closes, why not tell the network during
training? `--doom-penalty 10` ends the episode with reward −10 at the first
move into a doomed state, instead of 10 moves later at the crash.

It makes things worse. Seed 1, 200 games each:

| | plain | doom penalty |
|---|---:|---:|
| mean score | 57.1 | 44.4 |
| deaths lost 10+ moves before | 78 | 35 |
| deaths lost 2–9 moves before | 82 | 110 |
| deaths lost 0–1 moves before | 34 | 55 |
| free area / length when doomed | 0.25 | 0.16 |

It learned to avoid the deep traps, but dies sooner in small ones. Two
likely reasons: the network still cannot *see* whether a state is doomed
(the inputs don't say how big a region is), so the penalty arrives at states
that look like safe ones; and cutting episodes at doom means less practice
in tight spaces. Only one seed, so treat it as a hint.

### A faster look-ahead (`lookahead.c`)

Deeper search scores more (`best_dqn.bin`, 100 games: depth 30 → 88,
depth 60 with a 200 000-node budget → 106), but in the game the snake
stuttered in tight spots. Each position the search looked at was a full
copy of the game (5.5 KB), and in a pocket it looks at hundreds of
thousands. Three changes. Whenever the old and the new search both reach an answer, it
is the same one (checked below); the new one also answers some positions
the old one gave up on.

- **Undo instead of copy.** The search plays a move on one shared board and
  takes it back afterwards. The body is a ring buffer, so a move is O(1).
- **Tail chase: a proof of safety.** If the head can reach a body cell (not
  eating on the way) no earlier than that cell frees up, it can follow its
  own body around forever. Such a state is safe without any search. Checked
  once per question.
- **Flood fill: is there room?** Surviving `d` more steps means entering `d`
  different cells. If fewer are connected to the head (counting body cells
  that free up in time), the branch is skipped. Checked every 8th level.

Every version timed on exactly the same positions (games played by
`best_dqn.bin`; 54 695 moves at depth 30, 14 406 at depth 60 / 200k), one
version at a time:

| Version | depth 30 | depth 60 | slowest move | moves > 50 ms |
|---|---:|---:|---:|---:|
| original (copies the game) | 2.04 s | 26.8 s | 123 ms | 304 |
| undo only | 0.15 s | 1.6 s | 12 ms | 0 |
| undo + tail chase + strict flood fill at *every* position | 0.22 s | 14.5 s | 300 ms | 140 |
| **undo + tail chase + flood fill every 8th level** | **0.16 s** | **2.1 s** | **24 ms** | **0** |

**About 13× faster, and undo did nearly all of it.** The third row is what
was first committed. A flood fill costs far more than making a move, so
running one at every position gave most of the gain back. Every 8th level
keeps most of its benefit: the search gives up on 250 of 38 816 positions
instead of 418 with a flood fill at the root only. The answers agree with
the every-position version in all 38 566 checks at depth 60.

The game also subtracts the thinking time from its frame delay (75 ms), so
moves this fast don't show.

## Giving the network the room (`--features space`)

The deaths say the network walks into pockets it can't recognise, and the
doom penalty didn't help because it still couldn't see them. So hand it
the number: `--features space` is the 9×9 view plus three inputs, one per
action (straight, left, right). Each is the number of free cells the head
could reach after that move, divided by the snake's length and capped
at 1. It is 0 for a deadly move, and 1 means "room for the whole body".

It is a one-step flood fill, much cheaper than the search, and it is only a
hint: a region can be big enough and still be a trap, because the tail
frees cells in a particular order.

3 seeds, 500 evaluation games each, same seeds as the baseline:

| Seed | view (baseline) | space |
|---|---:|---:|
| 1 | 56.6 | 73.5 |
| 2 | 50.7 | 76.5 |
| 3 | 58.8 | 73.0 |
| **mean** | **55.4** | **74.3** |

**+34 % from three numbers.** All the learning-algorithm upgrades were
within a few points of the baseline; this is the first change to training
that clearly breaks the plateau. It fits the diagnosis that the limit was
what the network could see.

### Training longer

`--steps 1500000` instead of 600 000, same seeds, 500 evaluation games:

| Seed | 600k steps | 1.5M steps |
|---|---:|---:|
| 1 | 73.5 | 81.9 |
| 2 | 76.5 | 85.6 |
| 3 | 73.0 | 78.7 |
| **mean** | **74.3** | **82.1** |

Better on every seed, so 600k was not enough for these inputs. (Longer
training of the plain view was not measured here.)

### How they die now

`./deaths`, 600 deaths each (3 seeds, 200 games):

| | view | space | space, 1.5M |
|---|---:|---:|---:|
| lost 0–1 moves before | 19 % | 7 % | 5 % |
| lost 2–9 moves before | 50 % | 26 % | 16 % |
| lost 10+ moves before | 28 % | 51 % | 55 % |
| search gave up (unknown) | 2 % | 16 % | 24 % |
| free area / length when doomed | 0.24 | 0.30 | 0.34 |

The unknown deaths could belong to any row, so compare with care: even if
*all* of them were short traps, 0–9 moves would be at most 49 % for `space`
and 45 % for 1.5M, against at least 69 % for the view. Small pockets catch
it less often. What is left are traps that close far ahead, which a
one-step flood fill can't see.

### Everything with the look-ahead

3 seeds. Network alone: 200 games each; look-ahead: 100 games each, with the
current search. The best game is out of 300 look-ahead games.

| Model | alone | depth 30 | depth 60 / 200k | best (d30 / d60) |
|---|---:|---:|---:|---:|
| view | 55.5 | 93.8 | 104.7 | 140 / 177 |
| space | 75.1 | 103.0 | 113.8 | 181 / 185 |
| space, 1.5M | 80.5 | 104.0 | 114.4 | 188 / 214 |

- **Both help, but they overlap.** `space` is worth +20 alone and +9 under
  the look-ahead, which already avoids many of the same traps.
- **Longer training adds 5 points alone but about nothing under the
  look-ahead** (+1.0 and +0.6, less than the spread between seeds).
- **The filter only vetoes.** It never steers towards a good position, so
  it leaves the network free to walk into a trap beyond its horizon. A
  planner that also judges the positions it reaches is the next idea:
  [PLANNER.md](PLANNER.md) does that, and reaches 149.5 on the same model.

```sh
./train_dqn --features space --steps 1500000 --seed 2 --eval 500 --out long_dqn.bin
./snake --dqn long_dqn.bin --look-depth 60 --look-budget 200000
```

### Can the head still reach its tail? (`--features reach`, branch `tail-reach`)

The deaths that are left are traps that close far ahead. The free-area
numbers of `space` can miss them: a region can be big enough and still close
up before the body has moved out of it. A snake that can *follow its own
tail* is safe for good, though, and the look-ahead already has a quick,
sound check for that (`can_chase_tail` in `lookahead.c`). `reach` adds three
inputs to `space`: for each move, 1 if the head can still follow its tail
afterwards, 0 if not. (After a meal, the next food is treated as unknown, as
in the planner.)

Alone, the network does not get better. 6 seeds each, 1.5M steps, 500
evaluation games:

| Seed | space | reach |
|---|---:|---:|
| 1 | 81.9 | 84.1 |
| 2 | 85.6 | 83.6 |
| 3 | 78.7 | 63.6 |
| 4 | 72.7 | 89.5 |
| 5 | 78.0 | 85.0 |
| 6 | 84.7 | 66.0 |
| **mean** | **80.3** | **78.6** |

`reach` is better on 4 of 6 seeds, but two of its seeds train badly (64 and
66), and the means are within noise.

**With the planner, it is a different story** (100 simulations, the same 100
games, game by game):

| | space | reach | difference |
|---|---:|---:|---:|
| seed 2 | 152.8 | 187.5 | +34.7 ± 6.2 |
| seed 4 | 153.9 | 195.3 | +41.4 ± 7.0 |
| seed 6 (a weak `reach` seed) | 155.9 | 156.4 | +0.5 ± 5.6 |

The new inputs don't make the network play better on its own, but they
seem to make it a much better judge of the positions *deep in the search tree*,
which is where the planner needs a warning that a line of moves has closed
the way out. See [PLANNER.md](PLANNER.md), section 9.

```sh
make
./train_dqn --features reach --steps 1500000 --seed 4 --eval 500 --out reach_dqn.bin
```

Each run takes about 4 minutes (3 at once).

### A bigger network (`--hidden 256`, branch `bigger-net`)

After the planner ([PLANNER.md](PLANNER.md)), the next question was whether a
network with twice the neurons per hidden layer (256 instead of 128) judges
positions better. Same `space` features, 1.5M steps, 500 evaluation games:

| Seed | 128 neurons | 256 neurons |
|---|---:|---:|
| 1 | 81.9 | 77.8 |
| 2 | 85.6 | 78.7 |
| 3 | 78.7 | 67.8 |
| **mean** | **82.1** | **74.8** |

Seed 2 on the same 100 games as the planner tables, compared game by game:

| | 128 neurons | 256 neurons |
|---|---:|---:|
| network alone | 83.2 | 75.5 (−7.7 ± 3.2) |
| planner, 100 simulations | 152.8 | 148.1 (−4.8 ± 6.7), 6 games starved |

Worse on every seed, alone and with the planner. A bigger network has more
weights to fit from the same 1.5M steps. More steps might close the gap (not
measured), but nothing here suggests it would go beyond 128. This fits
the earlier result with the 19×19 CNN ([CNN_TUTORIAL.md](CNN_TUTORIAL.md)):
under DQN, more capacity has not helped. What limits it seems to be what the
network is shown and how it learns, not how many neurons it has.

```sh
make train_dqn
./train_dqn --features space --steps 1500000 --seed 2 --eval 500 --hidden 256 --out h256.bin
```

Each run takes about 14 minutes (3 at once).

To reproduce one row, check out its tag and run, for example:

```sh
git checkout dqn-nstep && make train_dqn
./train_dqn --features view --nstep 3 --gamma 0.99 --seed 2
```

Each run takes about 2 minutes on one core (4–5 when the machine is busy). Run a few at a time, not one
per core: dozens at once saturate the machine.
