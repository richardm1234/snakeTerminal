#ifndef PLANNER_H
#define PLANNER_H

#include "game.h"
#include "nn.h"
#include "dqn.h"

/*
 * A planner: Monte Carlo Tree Search (MCTS) guided by a trained DQN.
 * This is the search half of AlphaZero; see PLANNER.md for a walk-through.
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

// What the search found at the root, for showing and explaining.
typedef struct {
    int visits[3];  // how often each move was explored
    float value[3]; // its average return (network guess + simulations)
    float net_q[3]; // what the network alone said
    int vetoed[3];  // 1: the look-ahead said this move is doomed
    int deadly[3];  // 1: this move dies at once (wall or body)
    int nodes;      // positions in the tree
} PlanInfo;

// Choose a move for g. info may be NULL.
Action plan_action(const Net *net, FeatType feat, const Game *g,
                   const PlanCfg *cfg, PlanInfo *info);

#endif
