#include "lookahead.h"

static long nodes, limit;

// Can some sequence of moves survive `depth` more steps? 1 yes, 0 no,
// -1 gave up.
static int survives(const Game *g, int depth) {
    if (depth == 0 || g->len >= MAX_LEN) return 1;
    if (++nodes > limit) return -1;
    int unknown = 0;
    for (int a = 0; a < 3; a++) {
        Dir d = game_turn(g->dir, (Action)a);
        Point p = {g->body[0].x + DIR_DX[d], g->body[0].y + DIR_DY[d]};
        if (game_is_deadly(g, p)) continue; // cheap test before copying
        Game next = *g;
        game_step_rel(&next, (Action)a);
        if (!next.alive) continue; // e.g. it ate, so the tail did not move away
        int r = survives(&next, depth - 1);
        if (r == 1) return 1;
        if (r < 0) unknown = 1;
    }
    return unknown ? -1 : 0;
}

int look_doomed(const Game *g, int max_depth, long budget) {
    if (!g->alive) return 1;
    nodes = 0;
    limit = budget;
    int r = survives(g, g->len < max_depth ? g->len : max_depth);
    return r < 0 ? -1 : !r;
}

int look_safe_action(const Game *g, const float *q, int max_depth, long budget) {
    int order[3] = {0, 1, 2}; // actions sorted by q, best first
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (q[order[j]] > q[order[i]]) {
                int t = order[i]; order[i] = order[j]; order[j] = t;
            }
        }
    }
    for (int i = 0; i < 3; i++) {
        Game next = *g;
        game_step_rel(&next, (Action)order[i]);
        if (next.alive && look_doomed(&next, max_depth, budget) != 1) {
            return order[i];
        }
    }
    return order[0];
}
