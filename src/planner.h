#ifndef PLANNER_H
#define PLANNER_H

#include "game.h"
#include "nn.h"
#include "dqn.h"

/*
 * A planner: Monte Carlo Tree Search (MCTS) guided by a trained DQN.
 * This is the search half of AlphaZero; see docs/PLANNER.md for a walk-through.
 *
 * Before each move it runs `sims` simulations. Each one walks down a tree of
 * future positions, picks moves by "looks good so far + not tried much",
 * adds one new position at the bottom, asks the network what that position
 * is worth and sends the result back up the path. The move that was
 * explored most is played.
 *
 * The planner does not know where food will appear after eating: in the
 * tree, each meal leads to a "chance" step that tries up to `outcomes`
 * random food spots (with its own random numbers, not the game's).
 *
 * Optionally it remembers the positions since the last meal (PlanMemory) and
 * does not walk back into one. Between meals the game is deterministic, so
 * coming back to the same position means going in circles, which ends in
 * starving. Far from food the search can't see the food and every move looks
 * the same, and without this memory the snake can circle forever.
 */

typedef struct {
    int sims;       // simulations per move
    float c;        // exploration: how strongly untried moves are favoured
    float gamma;    // discount, the same as in training (0.95)
    int outcomes;   // random food spots tried after each meal in the tree
    int veto;       // 1: never play a move the look-ahead says is doomed
    int veto_depth; // look-ahead limits for the veto
    long veto_budget;
} PlanCfg;

void plan_default(PlanCfg *cfg);

#define PLAN_MEMORY 16384 // a hash set; when half full it forgets everything
typedef struct {
    int len;  // the snake's length when these positions were recorded
    int n;    // positions stored
    uint64_t seen[PLAN_MEMORY]; // position hashes, 0 = empty slot
} PlanMemory;

// Forget everything (call at the start of each game).
void plan_memory_reset(PlanMemory *m);

// What the search found at the root, for showing and explaining.
typedef struct {
    int visits[3];  // how often each move was explored
    float value[3]; // its average return (network guess + simulations)
    float net_q[3]; // what the network alone said
    int vetoed[3];  // 1: the look-ahead said this move is doomed
    int deadly[3];  // 1: this move dies at once (wall or body)
    int repeat[3];  // 1: this move leads back to a position seen since the last meal
    int nodes;      // positions in the tree
} PlanInfo;

// Choose a move for g. mem (may be NULL: no memory) records g and is used to
// avoid repeats. info may be NULL.
Action plan_action(const Net *net, FeatType feat, const Game *g,
                   const PlanCfg *cfg, PlanMemory *mem, PlanInfo *info);

#endif
