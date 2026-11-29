#include "lookahead.h"

#include <string.h>

/*
 * The search plays moves forward and takes them back again ("undo") on one
 * shared board, instead of copying the whole Game (~5.5 KB) for every
 * position it looks at. The rules are the same as game_step's, including
 * where food appears (the same random number generator).
 *
 * The body lives in a ring buffer: moving pushes a new head at the front and
 * drops the tail at the back, so a step costs O(1) instead of O(len). Each
 * board cell keeps a count of body segments on it (the tail is briefly on
 * one cell twice after eating) and the ring slot of its front-most segment.
 */

#define RING 2048 // power of two, more than MAX_LEN + any search depth
#define MASK (RING - 1)

static Point ring[RING];
static int head; // ring slot of the head; body[i] is ring[(head + i) & MASK]
static int len;
static Dir dir;
static Point food;
static uint64_t rng;
static unsigned char occ[HEIGHT][WIDTH];  // segments on each cell
static short slot[HEIGHT][WIDTH];         // ring slot of the front-most one
static unsigned vis[HEIGHT][WIDTH], stamp; // flood fill: visited this round?
static long nodes, limit;

static int is_wall(Point p) {
    return p.x <= 0 || p.x >= WIDTH - 1 || p.y <= 0 || p.y >= HEIGHT - 1;
}

static Point tail(void) { return ring[(head + len - 1) & MASK]; }

static void load(const Game *g) {
    memset(occ, 0, sizeof(occ));
    head = 0;
    len = g->len;
    dir = g->dir;
    food = g->food;
    rng = g->rng;
    for (int i = len - 1; i >= 0; i--) { // back to front: front-most slot wins
        Point p = g->body[i];
        ring[i] = p;
        occ[p.y][p.x]++;
        slot[p.y][p.x] = (short)i;
    }
}

// Same as game_spawn_food: the k-th free cell, row by row.
static int spawn_food(void) {
    int free_cells = MAX_LEN - len;
    if (free_cells <= 0) return 0;
    int k = (int)(game_rand(&rng) % (uint32_t)free_cells);
    for (int y = 1; y < HEIGHT - 1; y++) {
        for (int x = 1; x < WIDTH - 1; x++) {
            if (!occ[y][x] && k-- == 0) {
                food = (Point){x, y};
                return 1;
            }
        }
    }
    return 0;
}

// Everything needed to take a move back.
typedef struct {
    Point old_tail, old_food;
    uint64_t old_rng;
    Dir old_dir;
    int ate;
} Undo;

// Make the move. Returns 0 (and changes nothing) if it is deadly.
static int step(Action a, Undo *u) {
    Dir d = game_turn(dir, a);
    Point p = {ring[head].x + DIR_DX[d], ring[head].y + DIR_DY[d]};
    Point t = tail();
    // Deadly: a wall, or a body segment other than the tail, which moves away
    // in the same step (unless it is on its cell twice, just after eating).
    if (is_wall(p) || occ[p.y][p.x] > (p.x == t.x && p.y == t.y)) return 0;

    u->old_tail = t;
    u->old_food = food;
    u->old_rng = rng;
    u->old_dir = dir;
    u->ate = 0;
    dir = d;

    occ[t.y][t.x]--; // the tail moves away ...
    head = (head - 1) & MASK;
    ring[head] = p; // ... and a new head appears in front
    occ[p.y][p.x]++;
    slot[p.y][p.x] = (short)head;

    if (p.x == food.x && p.y == food.y) {
        // Growing: like game_step, the new last segment doubles the one in
        // front of it (it overwrites the old tail's ring slot).
        Point last = tail();
        ring[(head + len) & MASK] = last;
        occ[last.y][last.x]++;
        len++;
        u->ate = 1;
        if (!spawn_food()) return -1; // board full: game_step ends the game
    }
    return 1;
}

static void undo(const Undo *u) {
    if (u->ate) {
        len--;
        Point last = tail();
        occ[last.y][last.x]--;
    }
    Point p = ring[head];
    occ[p.y][p.x]--;
    head = (head + 1) & MASK;
    Point t = u->old_tail;
    ring[(head + len - 1) & MASK] = t;
    if (occ[t.y][t.x]++ == 0) slot[t.y][t.x] = (short)((head + len - 1) & MASK);
    food = u->old_food;
    rng = u->old_rng;
    dir = u->old_dir;
}

/*
 * Flood fill: is there room for `depth` more moves at all?
 *
 * In the next `depth` steps (depth <= len) the head enters `depth` different
 * cells, all connected to it. A body segment i places from the head leaves
 * its cell after len - i steps (later if the snake eats on the way): call
 * that the cell's free time, 0 for a cell that is already free. The cell
 * entered on step k must have free time <= k, so for every k there must be
 * at least k reachable cells with free time <= k. If not, no sequence of
 * moves survives and the search can skip the whole subtree.
 *
 * Stops as soon as `depth` free cells are found, so in open space this costs
 * about `depth` cells.
 */
static int has_room(int depth) {
    static Point queue[MAX_LEN];
    static int count[MAX_LEN + 1]; // reachable cells by free time
    int qh = 0, qt = 0, free_found = 0;
    if (++stamp == 0) { // counter wrapped: clear the marks
        memset(vis, 0, sizeof(vis));
        stamp = 1;
    }
    memset(count, 0, (size_t)(depth + 1) * sizeof(count[0]));
    queue[qt++] = ring[head];
    vis[ring[head].y][ring[head].x] = stamp;
    while (qh < qt) {
        Point c = queue[qh++];
        for (int d = 0; d < 4; d++) {
            Point n = {c.x + DIR_DX[d], c.y + DIR_DY[d]};
            if (is_wall(n) || vis[n.y][n.x] == stamp) continue;
            int t = 0; // free time
            if (occ[n.y][n.x]) {
                t = len - ((slot[n.y][n.x] - head) & MASK);
                if (t > depth) continue; // still there by then
            } else if (++free_found >= depth) {
                return 1;
            }
            vis[n.y][n.x] = stamp;
            count[t]++;
            queue[qt++] = n;
        }
    }
    int usable = 0;
    for (int k = 0; k <= depth; k++) {
        usable += count[k];
        if (k > 0 && usable < k) return 0; // nowhere to go on step k
    }
    return 1;
}

/*
 * Quick accept: can the snake chase its own tail?
 *
 * Suppose the head can walk, without eating, to the cell of body segment i
 * and arrive on step t >= len - i (the cell's free time, so it is empty by
 * then). From there it can follow its own body forever: segment i-1 next,
 * then i-2, ..., then its own path again, and every one of those cells has
 * just been left by the tail. So the state is safe and needs no search.
 *
 * Breadth-first search by exact arrival time; food cells are avoided
 * (eating makes the tail wait a step, which breaks the chase). It may miss
 * some safe states, but never accepts a doomed one.
 */
static int can_chase_tail(void) {
    static Point queue[MAX_LEN];
    static short dist[MAX_LEN];
    int qh = 0, qt = 0;
    if (++stamp == 0) {
        memset(vis, 0, sizeof(vis));
        stamp = 1;
    }
    queue[qt] = ring[head];
    dist[qt++] = 0;
    vis[ring[head].y][ring[head].x] = stamp;
    while (qh < qt) {
        Point c = queue[qh];
        int t = dist[qh++] + 1; // arrival time at the neighbours
        for (int d = 0; d < 4; d++) {
            Point n = {c.x + DIR_DX[d], c.y + DIR_DY[d]};
            if (is_wall(n) || vis[n.y][n.x] == stamp) continue;
            if (n.x == food.x && n.y == food.y) continue;
            if (occ[n.y][n.x]) {
                int free_time = len - ((slot[n.y][n.x] - head) & MASK);
                if (t >= free_time) return 1; // caught the tail's trail
                continue; // not yet free; may be reached later another way
            }
            vis[n.y][n.x] = stamp;
            queue[qt] = n;
            dist[qt++] = (short)t;
        }
    }
    return 0;
}

// Can some sequence of moves survive `depth` more steps? 1 yes, 0 no,
// -1 gave up.
static int survives(int depth) {
    if (depth == 0 || len >= MAX_LEN) return 1;
    if (++nodes > limit) return -1;
    if (!has_room(depth)) return 0;
    int unknown = 0;
    for (int a = 0; a < 3; a++) {
        Undo u;
        int s = step((Action)a, &u);
        if (s == 0) continue; // deadly
        int r = s < 0 ? 0 : survives(depth - 1);
        undo(&u);
        if (r == 1) return 1;
        if (r < 0) unknown = 1;
    }
    return unknown ? -1 : 0;
}

int look_doomed(const Game *g, int max_depth, long budget) {
    if (!g->alive) return 1;
    load(g);
    if (can_chase_tail()) return 0; // once per question: a BFS per node costs more than it saves
    nodes = 0;
    limit = budget;
    int r = survives(g->len < max_depth ? g->len : max_depth);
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
