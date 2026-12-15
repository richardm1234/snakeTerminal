/*
 * Tests for DQN input features (space, reach, egocentric view).
 */
#include "check.h"

static void test_space_feature(void) {
    // The dead end from test_doomed: every move is deadly, so no room.
    Game g;
    float x[FEAT_MAX];
    game_reset(&g, 5);
    g.len = 5;
    g.dir = DIR_LEFT;
    Point body[5] = {{1, 1}, {2, 1}, {2, 2}, {1, 2}, {1, 3}};
    memcpy(g.body, body, sizeof(body));
    g.food = (Point){20, 10};
    CHECK(dqn_features(FEAT_SPACE, &g, x) == FEAT_SPACE_N);
    for (int a = 0; a < 3; a++) CHECK(x[FEAT_VIEW_N + a] == 0.0f);

    // A closed pocket: the body runs along row 3 and up column 5, so the
    // cells x = 1..4, y = 1..2 (8 cells) are walled in. The head is at (5,1)
    // heading up. Left enters the pocket (7 more cells after the move),
    // straight hits the wall, right leads into the open board.
    Point hook[9] = {{5, 1}, {5, 2}, {5, 3}, {4, 3}, {3, 3},
                     {2, 3}, {1, 3}, {1, 4}, {2, 4}};
    g.len = 9;
    g.dir = DIR_UP;
    memcpy(g.body, hook, sizeof(hook));
    CHECK(dqn_free_area(&g, ACT_LEFT, 1000) == 7);
    CHECK(dqn_free_area(&g, ACT_STRAIGHT, 1000) == 0);
    CHECK(dqn_free_area(&g, ACT_RIGHT, 1000) > 500);
    dqn_features(FEAT_SPACE, &g, x);
    CHECK(fabsf(x[FEAT_VIEW_N + ACT_LEFT] - 7.0f / 9.0f) < 1e-6f);
    CHECK(x[FEAT_VIEW_N + ACT_RIGHT] == 1.0f); // capped: room for the body
}

static void test_reach_feature(void) {
    Game g;
    float x[FEAT_MAX];
    game_reset(&g, 5);
    g.food = (Point){20, 10};
    // A dead end: every move dies, so no move can reach the tail.
    Point dead[5] = {{1, 1}, {2, 1}, {2, 2}, {1, 2}, {1, 3}};
    g.len = 5;
    g.dir = DIR_LEFT;
    memcpy(g.body, dead, sizeof(dead));
    CHECK(dqn_features(FEAT_REACH, &g, x) == FEAT_REACH_N);
    for (int a = 0; a < 3; a++) CHECK(x[FEAT_SPACE_N + a] == 0.0f);

    // A short snake in the open: every move keeps a way back to the tail.
    Point line[3] = {{10, 5}, {9, 5}, {8, 5}};
    g.len = 3;
    g.dir = DIR_RIGHT;
    memcpy(g.body, line, sizeof(line));
    dqn_features(FEAT_REACH, &g, x);
    for (int a = 0; a < 3; a++) CHECK(x[FEAT_SPACE_N + a] == 1.0f);

    // The pocket from test_space_feature: straight is the wall (0), right
    // leads into the open board (1).
    Point hook[9] = {{5, 1}, {5, 2}, {5, 3}, {4, 3}, {3, 3},
                     {2, 3}, {1, 3}, {1, 4}, {2, 4}};
    g.len = 9;
    g.dir = DIR_UP;
    memcpy(g.body, hook, sizeof(hook));
    dqn_features(FEAT_REACH, &g, x);
    CHECK(x[FEAT_SPACE_N + ACT_STRAIGHT] == 0.0f);
    CHECK(x[FEAT_SPACE_N + ACT_RIGHT] == 1.0f);
}

// Window cell `fwd` steps ahead and `right` steps to the right of the head.
static int view_cell(int fwd, int right) {
    return (VIEW_R - fwd) * VIEW_W + (VIEW_R + right);
}

static void test_view_is_egocentric(void) {
    Game g;
    float x[FEAT_MAX];
    float *obstacle = x, *food = x + VIEW_W * VIEW_W, *extra = x + 2 * VIEW_W * VIEW_W;

    // Food two cells ahead: same window cell whichever way the snake faces.
    Point body[] = {{10, 10}};
    setup(&g, body, 1, DIR_UP, (Point){10, 8});
    dqn_features(FEAT_VIEW, &g, x);
    CHECK(food[view_cell(2, 0)] == 1.0f);
    CHECK(extra[0] == 1.0f && extra[1] == 0.0f); // food ahead, not behind

    setup(&g, body, 1, DIR_RIGHT, (Point){12, 10});
    dqn_features(FEAT_VIEW, &g, x);
    CHECK(food[view_cell(2, 0)] == 1.0f);

    // Left wall: on the left when heading up, on the right when heading down.
    Point edge[] = {{1, 5}};
    setup(&g, edge, 1, DIR_UP, (Point){20, 10});
    dqn_features(FEAT_VIEW, &g, x);
    CHECK(obstacle[view_cell(0, -1)] == 1.0f);
    CHECK(obstacle[view_cell(0, 1)] == 0.0f);
    setup(&g, edge, 1, DIR_DOWN, (Point){20, 10});
    dqn_features(FEAT_VIEW, &g, x);
    CHECK(obstacle[view_cell(0, 1)] == 1.0f);
    CHECK(obstacle[view_cell(0, -1)] == 0.0f);
    CHECK(extra[2] == 1.0f); // food (to the east) is on the left when heading down
}

void run_features_tests(void) {
    test_space_feature();
    test_reach_feature();
    test_view_is_egocentric();
}
