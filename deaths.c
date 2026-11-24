/*
 * How does a trained snake die?
 *
 *   ./deaths [--games N] [--safe] model.bin...
 *
 * (DQN models from train_dqn. Set DEATHS_CSV=file to also get one line per
 * death: model, game, score, wall/body, had-an-alternative, moves doomed,
 * steps.)
 *
 * Plays N greedy games per model and records every state. For each death it
 * reports:
 *   - what was hit: the wall or the snake's own body
 *   - whether the final move had a non-fatal alternative ("blunder")
 *   - how many moves before the death the game was already lost: the snake
 *     is "doomed" in a state when no sequence of moves survives the next
 *     `len` steps (by then the whole body has moved on). Found by a
 *     depth-first search over all move sequences, on copies of the game.
 *   - how big the free area around the head was when it became doomed,
 *     compared to the snake's length
 *
 * --safe plays with a look-ahead filter instead: the network's best move,
 * unless a search (30 moves deep at most) says it leads to a doomed state.
 * Note that the search runs on copies of the game, so it knows where future
 * food will appear. A real planner would not, which makes --safe slightly
 * optimistic.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dqn.h"
#include "game.h"
#include "nn.h"

#define MAX_STEPS 20000
#define NODE_BUDGET 2000000L

static long nodes;
static long budget = NODE_BUDGET;
static int max_horizon = 100;

// Can some sequence of moves survive `depth` more steps from g? Returns 1,
// 0, or -1 when the search gave up (budget used up).
static int survives(const Game *g, int depth) {
    if (depth == 0 || g->len >= MAX_LEN) return 1;
    if (++nodes > budget) return -1;
    int unknown = 0;
    for (int a = 0; a < 3; a++) {
        Dir d = game_turn(g->dir, (Action)a);
        Point p = {g->body[0].x + DIR_DX[d], g->body[0].y + DIR_DY[d]};
        if (game_is_deadly(g, p)) continue;
        Game next = *g;
        game_step_rel(&next, (Action)a);
        if (!next.alive) continue; // e.g. ate, so the tail did not move away
        int r = survives(&next, depth - 1);
        if (r == 1) return 1;
        if (r < 0) unknown = 1;
    }
    return unknown ? -1 : 0;
}

static int horizon(const Game *g) {
    return g->len < max_horizon ? g->len : max_horizon;
}

static int doomed(const Game *g) { // 1 doomed, 0 safe, -1 unknown
    nodes = 0;
    int r = survives(g, horizon(g));
    return r < 0 ? -1 : !r;
}

// Cells reachable from the head through free cells (the tail counts as free).
static int free_area(const Game *g) {
    static unsigned char seen[HEIGHT][WIDTH];
    static Point stack[WIDTH * HEIGHT];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < g->len - 1; i++) seen[g->body[i].y][g->body[i].x] = 1;
    for (int x = 0; x < WIDTH; x++) seen[0][x] = seen[HEIGHT - 1][x] = 1;
    for (int y = 0; y < HEIGHT; y++) seen[y][0] = seen[y][WIDTH - 1] = 1;
    int n = 0, top = 0;
    for (int d = 0; d < 4; d++) {
        Point p = {g->body[0].x + DIR_DX[d], g->body[0].y + DIR_DY[d]};
        if (!seen[p.y][p.x]) { seen[p.y][p.x] = 1; stack[top++] = p; }
    }
    while (top) {
        Point p = stack[--top];
        n++;
        for (int d = 0; d < 4; d++) {
            Point q = {p.x + DIR_DX[d], p.y + DIR_DY[d]};
            if (!seen[q.y][q.x]) { seen[q.y][q.x] = 1; stack[top++] = q; }
        }
    }
    return n;
}

static int is_wall(Point p) {
    return p.x <= 0 || p.x >= WIDTH - 1 || p.y <= 0 || p.y >= HEIGHT - 1;
}

static Game hist[MAX_STEPS + 1];
static int safe_mode; // --safe: never pick a move that leads to a doomed state

// The network's choice, or with --safe the best-rated move whose next state
// is not doomed (falling back to the network's choice if every move is).
static Action choose(const Net *net, const Game *g, const float *x) {
    NNCache c;
    nn_forward(net, x, &c);
    const float *q = c.a[NN_LAYERS];
    int order[3] = {0, 1, 2};
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            if (q[order[j]] > q[order[i]]) { int t = order[i]; order[i] = order[j]; order[j] = t; }
    if (!safe_mode) return (Action)order[0];
    // A cheaper search while playing: at most 30 moves deep and 20k nodes.
    long keep_budget = budget;
    int keep_h = max_horizon;
    budget = 20000;
    max_horizon = 30;
    Action pick = (Action)order[0];
    for (int i = 0; i < 3; i++) {
        Game next = *g;
        game_step_rel(&next, (Action)order[i]);
        if (next.alive && doomed(&next) != 1) { pick = (Action)order[i]; break; }
    }
    budget = keep_budget;
    max_horizon = keep_h;
    return pick;
}

int main(int argc, char **argv) {
    int games = 100;
    int first = 1;
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--games") && first + 1 < argc) {
            games = atoi(argv[++first]);
        } else if (!strcmp(argv[first], "--safe")) {
            safe_mode = 1;
        }
    }
    printf("%-18s %6s %6s %5s %5s %7s %8s %8s %8s %7s %7s\n", "model", "score",
           "deaths", "wall", "body", "blunder", "doom<=1", "doom2-9", "doom10+",
           "unknown", "area/len");
    for (int f = first; f < argc; f++) {
        Net net;
        int feat;
        if (!nn_load(&net, &feat, argv[f])) {
            printf("%s: could not load\n", argv[f]);
            continue;
        }
        uint64_t rng = 12345;
        int score = 0, deaths = 0, wall = 0, body = 0, blunder = 0;
        int doom1 = 0, doom9 = 0, doom10 = 0, unknown = 0;
        double area_ratio = 0.0;
        int area_n = 0;
        FILE *out = NULL;
        if (getenv("DEATHS_CSV")) out = fopen(getenv("DEATHS_CSV"), "a");

        for (int e = 0; e < games; e++) {
            Game g;
            game_reset(&g, ((uint64_t)game_rand(&rng) << 32) | game_rand(&rng));
            float x[FEAT_MAX];
            int t = 0;
            hist[0] = g;
            Action last = ACT_STRAIGHT;
            while (g.alive && g.steps_since_food <= QL_STARVE_STEPS(g.len) &&
                   t < MAX_STEPS) {
                dqn_features((FeatType)feat, &g, x);
                last = choose(&net, &g, x);
                game_step_rel(&g, last);
                hist[++t] = g;
            }
            score += g.score;
            if (safe_mode) {
                fprintf(stderr, "game %d: score %d, %s after %d steps\n", e,
                        g.score, g.alive ? "starved" : "died", t);
            }
            if (g.alive) continue; // starved or ran out of steps: not a death
            deaths++;

            const Game *pre = &hist[t - 1]; // the state the fatal move was made in
            Dir d = game_turn(pre->dir, last);
            Point hit = {pre->body[0].x + DIR_DX[d], pre->body[0].y + DIR_DY[d]};
            if (is_wall(hit)) wall++; else body++;

            int alternative = 0;
            for (int a = 0; a < 3; a++) {
                Dir da = game_turn(pre->dir, (Action)a);
                Point p = {pre->body[0].x + DIR_DX[da], pre->body[0].y + DIR_DY[da]};
                if (!game_is_deadly(pre, p)) alternative = 1;
            }
            if (alternative) blunder++;

            // Walk back from the death until a state that was not doomed.
            int k = 1, unsure = 0;
            while (t - k >= 0) {
                int r = doomed(&hist[t - k]);
                if (r < 0) { unsure = 1; break; }
                if (!r) break;
                k++;
            }
            // k = moves before death of the last safe state, so the snake was
            // doomed for k - 1 moves (0: the fatal move itself was the mistake).
            int doomed_for = k - 1;
            if (unsure) unknown++;
            else if (doomed_for <= 1) doom1++;
            else if (doomed_for <= 9) doom9++;
            else doom10++;
            if (!unsure && t - k + 1 <= t - 1) {
                const Game *trap = &hist[t - k + 1]; // first doomed state
                area_ratio += (double)free_area(trap) / trap->len;
                area_n++;
            }
            if (out) {
                fprintf(out, "%s,%d,%d,%s,%d,%d,%d\n", argv[f], e, g.score,
                        is_wall(hit) ? "wall" : "body", alternative,
                        unsure ? -1 : doomed_for, t);
            }
        }
        if (out) fclose(out);
        const char *name = strrchr(argv[f], '/') ? strrchr(argv[f], '/') + 1 : argv[f];
        printf("%-18s %6.1f %6d %5d %5d %7d %8d %8d %8d %7d %7.2f\n", name,
               (double)score / games, deaths, wall, body, blunder, doom1, doom9,
               doom10, unknown, area_n ? area_ratio / area_n : 0.0);
        fflush(stdout);
        nn_free(&net);
    }
    return 0;
}
