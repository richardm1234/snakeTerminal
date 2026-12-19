# Design

What the terminal screen looks like today (`src/snake.c`).

**Product:** Snake in the terminal, to play or to watch a trained player.

## Screens

- **Menu:** block-letter title, then numbered choices: speed (1 light, 2 medium, 3 hard, 4 funky) or
  a player to watch (5 Q-table, 6 DQN, 7 CNN). Other keys start on light; `q` quits.
- **Game:** the 40 x 20 board on the left, each cell two characters wide so it looks square. A text
  panel to its right shows score and keys.
- **Watching:** the same, plus who is playing, hunger against the starvation limit, speed and seed.
- **End:** one line with score and length. A human then types a name for the leaderboard.

## Tokens

Colour pairs are set once, in `initColors()`.

| Thing | Look |
| --- | --- |
| Snake | green cells; the head has `::` as eyes |
| Food | red cell |
| Border | white cells |
| Text | the terminal's default colours |
| Funky mode | body and food change colour randomly every frame |

## Controls

WASD or arrow keys to move, `q` to quit. While watching: `+` faster, `-` slower.

## Known gap

Food and body differ by colour only.
