/*
 * How does a trained snake die?
 *
 *   ./deaths [--games N] [--skip N] [--safe] [--depth N] [--budget N]
 *            [--plan N] [--c C] [--outcomes K] [--no-veto] [--no-memory]
 *            model.bin...
 *
 * (DQN models from train_dqn. Set DEATHS_CSV=file to also get one line per
 * death: model, game, score, wall/body, had-an-alternative, moves doomed,
 * steps.)
 *
 * Plays N greedy games per model and records every state. Each game's score
 * and seed go to stderr; replay one with ./snake --seed S and the same model
 * and look-ahead settings. For each death it
 * reports:
 *   - what was hit: the wall or the snake's own body
 *   - whether the final move had a non-fatal alternative ("blunder")
 *   - how many moves before the death the game was already lost: the snake
 *     is "doomed" in a state when no sequence of moves survives the next
 *     `len` steps (by then the whole body has moved on). Found by a
 *     depth-first search over all move sequences (lookahead.c).
 *   - how big the free area around the head was when it became doomed,
 *     compared to the snake's length
 *
 * --safe plays with a look-ahead filter instead: the network's best move,
 * unless a search (30 moves deep at most) says it leads to a doomed state.
 * Like the planner, it does not know where future food will appear. --depth
 * and --budget change the search limits.
 *
 * The death analysis is different: it runs after the game, so it may use the
 * real future food spots ("was this state really lost?").
 *
 * --plan N plays with the tree search planner instead (planner.h, docs/PLANNER.md):
 * N simulations per move, exploration --c, --outcomes food guesses per meal,
 * and the look-ahead veto at --depth/--budget unless --no-veto. --no-memory
 * lets it walk back into positions seen since the last meal (planner.h).
 *
 * --quick skips the death analysis (much faster; the death columns stay 0).
 * --skip N starts at game N (the same seeds as a longer run), so a run can be
 * split over several processes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dqn.h"
#include "game.h"
#include "lookahead.h"
#include "nn.h"
#include "planner.h"

// A game ends by itself: dying, winning, or starving (no food for 100 x length
// steps). MAX_STEPS is only a safety net. The death analysis looks back at
// most HIST moves, so only the last HIST states are kept (a ring).
#define MAX_STEPS 5000000
#define HIST 4096
#define NODE_BUDGET 2000000L

static int max_horizon = 100;

static int doomed(const Game *g) { // 1 doomed, 0 safe, -1 unknown
    look_knows_future = 1; // after the game: the real future is known
    int r = look_doomed(g, max_horizon, NODE_BUDGET);
    look_knows_future = 0;
    return r;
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

static Game hist[HIST];
#define H(i) hist[(i) % HIST]
static int safe_mode; // --safe: never pick a move that leads to a doomed state
static int safe_depth = LOOK_DEPTH;
static long safe_budget = LOOK_BUDGET;
static int plan_mode; // --plan N: the tree search planner with N simulations
static PlanCfg plan_cfg;
static PlanMemory plan_mem;
static int use_memory = 1;
static FeatType net_feat;

// The network's choice, or with --safe the best-rated move whose next state
// is not doomed (falling back to the network's choice if every move is).
static Action choose(const Net *net, const Game *g, const float *x) {
    NNCache c;
    nn_forward(net, x, &c);
    const float *q = c.a[NN_LAYERS];
    if (plan_mode) return plan_action(net, net_feat, g, &plan_cfg,
                                     use_memory ? &plan_mem : NULL, NULL);
    if (safe_mode) return (Action)look_safe_action(g, q, safe_depth, safe_budget);
    int best = 0;
    for (int a = 1; a < 3; a++) if (q[a] > q[best]) best = a;
    return (Action)best;
}

int main(int argc, char **argv) {
    int games = 100, skip = 0, quick = 0;
    int first = 1;
    plan_default(&plan_cfg);
    for (; first < argc && argv[first][0] == '-'; first++) {
        if (!strcmp(argv[first], "--games") && first + 1 < argc) {
            games = atoi(argv[++first]);
        } else if (!strcmp(argv[first], "--safe")) {
            safe_mode = 1;
        } else if (!strcmp(argv[first], "--depth") && first + 1 < argc) {
            safe_depth = atoi(argv[++first]);
        } else if (!strcmp(argv[first], "--budget") && first + 1 < argc) {
            safe_budget = atol(argv[++first]);
        } else if (!strcmp(argv[first], "--plan") && first + 1 < argc) {
            plan_mode = 1;
            plan_cfg.sims = atoi(argv[++first]);
        } else if (!strcmp(argv[first], "--c") && first + 1 < argc) {
            plan_cfg.c = (float)atof(argv[++first]);
        } else if (!strcmp(argv[first], "--outcomes") && first + 1 < argc) {
            plan_cfg.outcomes = atoi(argv[++first]);
            if (plan_cfg.outcomes < 1) plan_cfg.outcomes = 1;
            if (plan_cfg.outcomes > 8) plan_cfg.outcomes = 8;
        } else if (!strcmp(argv[first], "--no-memory")) {
            use_memory = 0;
        } else if (!strcmp(argv[first], "--no-veto")) {
            plan_cfg.veto = 0;
        } else if (!strcmp(argv[first], "--quick")) {
            quick = 1; // only play and print the scores: no death analysis
        } else if (!strcmp(argv[first], "--skip") && first + 1 < argc) {
            skip = atoi(argv[++first]); // start at game N (to split a run)
        } else {
            fprintf(stderr, "unknown option %s\n", argv[first]);
            return 1;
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
        net_feat = (FeatType)feat;
        if (net.n[0] != dqn_feature_count(net_feat)) {
            printf("%s: made for other features (retired, or VIEW_R changed) - "
                   "train it again\n", argv[f]);
            continue;
        }
        // The veto uses the same limits as --safe (--depth, --budget).
        plan_cfg.veto_depth = safe_depth;
        plan_cfg.veto_budget = safe_budget;
        uint64_t rng = 12345;
        for (int e = 0; e < skip; e++) { game_rand(&rng); game_rand(&rng); }
        int score = 0, deaths = 0, wall = 0, body = 0, blunder = 0;
        int doom1 = 0, doom9 = 0, doom10 = 0, unknown = 0;
        double area_ratio = 0.0;
        int area_n = 0;
        FILE *out = NULL;
        if (getenv("DEATHS_CSV")) out = fopen(getenv("DEATHS_CSV"), "a");

        for (int e = skip; e < skip + games; e++) {
            Game g;
            uint64_t seed = (uint64_t)game_rand(&rng) << 32;
            seed |= game_rand(&rng);
            game_reset(&g, seed);
            plan_memory_reset(&plan_mem);
            float x[FEAT_MAX];
            int t = 0;
            H(0) = g;
            Action last = ACT_STRAIGHT;
            Event ev = EV_NONE;
            while (g.alive && g.steps_since_food <= QL_STARVE_STEPS(g.len) &&
                   t < MAX_STEPS) {
                dqn_features((FeatType)feat, &g, x);
                last = choose(&net, &g, x);
                ev = game_step_rel(&g, last);
                t++;
                H(t) = g;
            }
            const char *end = ev == EV_WON ? "won"
                              : !g.alive ? "died"
                              : t >= MAX_STEPS ? "stopped" : "starved";
            score += g.score;
            fprintf(stderr, "game %d: score %d, %s after %d steps, seed %llu\n", e,
                    g.score, end, t, (unsigned long long)seed);
            if (g.alive || ev == EV_WON || quick) continue; // not a death
            deaths++;

            const Game *pre = &H(t - 1); // the state the fatal move was made in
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
                if (k >= HIST) { unsure = 1; break; } // older states are gone
                int r = doomed(&H(t - k));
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
                const Game *trap = &H(t - k + 1); // first doomed state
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
