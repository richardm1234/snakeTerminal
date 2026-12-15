/*
 * Tests for game rules and the state encoding.
 */
#include "check.h"

static void test_wall_death(void) {
    Game g;
    Point body[] = {{1, 5}};
    setup(&g, body, 1, DIR_LEFT, (Point){20, 10});
    CHECK(game_step_rel(&g, ACT_STRAIGHT) == EV_DIED);
    CHECK(!g.alive);
}

static void test_eat_grows(void) {
    Game g;
    Point body[] = {{5, 5}};
    setup(&g, body, 1, DIR_RIGHT, (Point){6, 5});
    CHECK(game_step_rel(&g, ACT_STRAIGHT) == EV_ATE);
    CHECK(g.len == 2);
    CHECK(g.score == 1);
    CHECK(g.body[0].x == 6 && g.body[0].y == 5);
    CHECK(!(g.food.x == 6 && g.food.y == 5)); // new food somewhere else
}

static void test_self_death(void) {
    Game g;
    // Head at (5,5) moving left, body curls below it.
    Point body[] = {{5, 5}, {6, 5}, {6, 6}, {5, 6}, {4, 6}};
    setup(&g, body, 5, DIR_LEFT, (Point){20, 10});
    // Turning left from LEFT means going DOWN onto (5,6): body.
    CHECK(game_step_rel(&g, ACT_LEFT) == EV_DIED);
}

static void test_tail_is_safe(void) {
    Game g;
    // (5,6) is the tail, which moves away in the same step.
    Point body[] = {{5, 5}, {6, 5}, {6, 6}, {5, 6}};
    setup(&g, body, 4, DIR_LEFT, (Point){20, 10});
    CHECK(game_step_rel(&g, ACT_LEFT) == EV_NONE);
    CHECK(g.alive);
}

static void test_relative_turns(void) {
    CHECK(game_turn(DIR_UP, ACT_LEFT) == DIR_LEFT);
    CHECK(game_turn(DIR_UP, ACT_RIGHT) == DIR_RIGHT);
    CHECK(game_turn(DIR_LEFT, ACT_LEFT) == DIR_DOWN);
    CHECK(game_turn(DIR_DOWN, ACT_STRAIGHT) == DIR_DOWN);
}

static void test_reverse_ignored(void) {
    Game g;
    Point body[] = {{5, 5}, {4, 5}};
    setup(&g, body, 2, DIR_RIGHT, (Point){20, 10});
    CHECK(game_step(&g, DIR_LEFT) == EV_NONE);
    CHECK(g.body[0].x == 6 && g.body[0].y == 5);
}

static void test_state_bits(void) {
    Game g;
    // Head against the left wall, heading up, food up and to the right.
    Point body[] = {{1, 5}};
    setup(&g, body, 1, DIR_UP, (Point){10, 2});
    int s = ql_state(&g);
    CHECK(!(s & (1 << 0)));    // N is free
    CHECK(!(s & (1 << 2)));    // E is free
    CHECK(!(s & (1 << 4)));    // S is free
    CHECK(s & (1 << 5));       // SW is the wall
    CHECK(s & (1 << 6));       // W is the wall
    CHECK(s & (1 << 7));       // NW is the wall
    CHECK(((s >> 8) & 3) == DIR_UP);
    CHECK(!(s & (1 << 10)));   // food not left
    CHECK(s & (1 << 11));      // food right
    CHECK(s & (1 << 12));      // food above
    CHECK(!(s & (1 << 13)));   // food not below

    // Body segments show up in the ring too (tail excluded, it moves away).
    Point snake[] = {{5, 5}, {5, 6}, {4, 6}, {4, 5}};
    setup(&g, snake, 4, DIR_UP, (Point){10, 2});
    s = ql_state(&g);
    CHECK(s & (1 << 4));       // S: neck
    CHECK(s & (1 << 5));       // SW: body
    CHECK(!(s & (1 << 6)));    // W: tail, safe
}

void run_game_tests(void) {
    test_wall_death();
    test_eat_grows();
    test_self_death();
    test_tail_is_safe();
    test_relative_turns();
    test_reverse_ignored();
    test_state_bits();
}
