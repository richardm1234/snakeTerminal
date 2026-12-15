/*
 * Tests for the look-ahead doomed check and the tree-search planner.
 */
#include "check.h"

static void test_doomed(void) {
    // A length-5 snake whose head is in a 1-cell dead end: wall above and
    // left, its own body to the right and below. Every move dies.
    Game g;
    game_reset(&g, 5);
    g.len = 5;
    g.dir = DIR_LEFT;
    Point body[5] = {{1, 1}, {2, 1}, {2, 2}, {1, 2}, {1, 3}};
    memcpy(g.body, body, sizeof(body));
    g.food = (Point){20, 10};
    CHECK(look_doomed(&g, LOOK_DEPTH, LOOK_BUDGET) == 1);

    // Shorter by one, the cell below the head is its tail, which moves away
    // in time: it can follow its own tail around the 2x2 square forever.
    g.len = 4;
    CHECK(look_doomed(&g, LOOK_DEPTH, LOOK_BUDGET) == 0);
    g.len = 5;

    // It must not crash on, or look past, food it eats on the way: after the
    // meal it does not know where the next food is.
    g.len = 4;
    g.food = (Point){1, 4};
    CHECK(look_doomed(&g, LOOK_DEPTH, LOOK_BUDGET) == 0);
    g.len = 5;
    CHECK(look_doomed(&g, LOOK_DEPTH, LOOK_BUDGET) == 1);
    g.food = (Point){20, 10};

    // The same snake in open space is fine.
    for (int i = 0; i < 5; i++) { g.body[i].x += 10; g.body[i].y += 5; }
    CHECK(look_doomed(&g, LOOK_DEPTH, LOOK_BUDGET) == 0);
}

static void test_planner(void) {
    // An untrained network is enough: these are rules every network obeys.
    Net net;
    uint64_t seed = 7;
    CHECK(nn_init(&net, FEAT_SPACE_N, 32, 3, &seed));
    // The pocket from test_space_feature: left enters a pocket of 8 cells
    // that a length-9 snake cannot fit in (doomed), straight is the wall.
    Game g;
    game_reset(&g, 5);
    Point hook[9] = {{5, 1}, {5, 2}, {5, 3}, {4, 3}, {3, 3},
                     {2, 3}, {1, 3}, {1, 4}, {2, 4}};
    g.len = 9;
    g.dir = DIR_UP;
    memcpy(g.body, hook, sizeof(hook));
    g.food = (Point){6, 1}; // right next to the head: the tree will eat it

    PlanCfg cfg;
    plan_default(&cfg);
    PlanInfo a, b;
    CHECK(plan_action(&net, FEAT_SPACE, &g, &cfg, NULL, &a) == ACT_RIGHT);
    CHECK(a.visits[ACT_STRAIGHT] == 0); // a deadly move is never explored
    CHECK(a.visits[0] + a.visits[1] + a.visits[2] == cfg.sims);
    CHECK(a.vetoed[ACT_LEFT] || a.visits[ACT_RIGHT] >= a.visits[ACT_LEFT]);

    // No peeking: the game's random state decides where the next food will
    // appear. Change it, and the search must not notice anything.
    g.rng = 0x1234567ULL;
    plan_action(&net, FEAT_SPACE, &g, &cfg, NULL, &b);
    for (int k = 0; k < 3; k++) {
        CHECK(a.visits[k] == b.visits[k]);
        CHECK(a.value[k] == b.value[k]);
    }
    nn_free(&net);
}

void run_planner_tests(void) {
    test_doomed();
    test_planner();
}
