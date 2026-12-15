#ifndef LOOKAHEAD_H
#define LOOKAHEAD_H

#include "game.h"

/*
 * A small exhaustive search over move sequences, on copies of the game.
 *
 * A state is "doomed" when no sequence of moves survives the next
 * min(len, max_depth) steps: by then the whole body has moved on, so a
 * snake that survives that long has got out of whatever pocket it was in.
 *
 * The search only knows the food on the board now, and expects none after
 * the snake eats it: nobody can know where the next food will appear. With
 * look_knows_future set, it uses the game's random number generator instead
 * and knows exactly where future food appears. Only the after-the-game death
 * analysis in deaths.c uses that (it asks "was this state really lost?").
 * Measured: for playing, the two give the same results.
 */
extern int look_knows_future;

#define LOOK_DEPTH 30      // default search depth
#define LOOK_BUDGET 20000L // default node limit per question

// 1 doomed, 0 not doomed, -1 the search ran out of budget (unknown).
int look_doomed(const Game *g, int max_depth, long budget);

// Can the head follow its own tail from here (without eating)? 1 means the
// snake is safe for good. A quick, sound check; 0 does not mean doomed.
int look_can_reach_tail(const Game *g);

// Of the three actions, the highest-rated one (by q) whose next state is
// alive and not known to be doomed. Falls back to the highest-rated action.
int look_safe_action(const Game *g, const float *q, int max_depth, long budget);

#endif
