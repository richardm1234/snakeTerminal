/*
 * Tiny test harness shared by every tests/test_*.c file.
 *
 * CHECK(cond) records a failure (file, line, expression) and carries on, so one run
 * lists every broken check. test_main.c prints the totals and sets the exit code.
 */
#ifndef CHECK_H
#define CHECK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cnn.h"
#include "dqn.h"
#include "game.h"
#include "lookahead.h"
#include "nn.h"
#include "planner.h"
#include "qlearn.h"

extern int test_checks;   // CHECKs evaluated so far
extern int test_failures; // CHECKs that failed

#define CHECK(cond) do { \
    test_checks++; \
    if (!(cond)) { \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        test_failures++; \
    } \
} while (0)

// Build a game from a list of body points (head first), heading and food.
static inline void setup(Game *g, const Point *body, int len, Dir dir, Point food) {
    game_reset(g, 42);
    memcpy(g->body, body, sizeof(Point) * len);
    g->len = len;
    g->dir = dir;
    g->food = food;
}

// One runner per test file.
void run_game_tests(void);
void run_qlearn_tests(void);
void run_dqn_tests(void);
void run_planner_tests(void);
void run_features_tests(void);
void run_cnn_tests(void);

#endif
