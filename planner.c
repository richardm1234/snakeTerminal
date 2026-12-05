#include "planner.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "lookahead.h"

// The rewards the network was trained with (train_dqn.c), so its Q-values
// and the rewards collected in the tree are in the same units.
#define REWARD_FOOD 10.0f
#define REWARD_DEATH -10.0f

#define MAX_OUT 8 // most random food spots per meal
#define MIN_RANGE 1.0f // see select_move

// What following a move from a position leads to.
enum { E_NEW, E_DEAD, E_WIN, E_MOVE, E_MEAL };

typedef struct {
    Game g;        // the position (after a meal: with a guessed food spot)
    float q[3];    // the network's estimate for each move (deadly: REWARD_DEATH)
    float prior[3]; // how much the network prefers each move (sums to 1)
    float v;       // the network's value of the position: its best q
    int total;     // simulations through this position
    int n[3];      // ... that took each move
    float w[3];    // sum of the returns they brought back
    unsigned char kind[3];
    unsigned char nout[3];       // E_MEAL: food spots tried so far
    int child[3][MAX_OUT];       // E_MOVE: child[a][0]; E_MEAL: one per spot
} Node;

static Node *pool;
static int pool_cap, pool_n;
static const Net *net;
static FeatType feat;
static const PlanCfg *cfg;
static uint64_t rng; // the planner's own random numbers (food guesses)

void plan_default(PlanCfg *c) {
    c->sims = 300;
    c->c = 1.0f;
    c->gamma = 0.95f;
    c->outcomes = 4;
    c->veto = 1;
    c->veto_depth = 60;
    c->veto_budget = 200000L;
}

void plan_memory_reset(PlanMemory *m) {
    memset(m, 0, sizeof(*m));
}

// Everything that decides how the game goes on: body, heading and food.
// (Not steps_since_food: two visits to the same position differ only there.)
static uint64_t hash_full(const Game *g) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int i = 0; i < g->len; i++) {
        h ^= (uint64_t)(g->body[i].y * WIDTH + g->body[i].x);
        h *= 0x100000001B3ULL;
    }
    h ^= (uint64_t)(g->dir + 8 * (g->food.y * WIDTH + g->food.x));
    h *= 0x100000001B3ULL;
    h ^= h >> 29;
    return h ? h : 1;
}

// Is h in the set? With add, insert it if not.
static int memory_has(PlanMemory *m, uint64_t h, int add) {
    unsigned i = (unsigned)(h % PLAN_MEMORY);
    while (m->seen[i]) {
        if (m->seen[i] == h) return 1;
        i = (i + 1) % PLAN_MEMORY;
    }
    if (add) {
        m->seen[i] = h;
        m->n++;
    }
    return 0;
}

// Remember g. After a meal (the length changed) the old positions can never
// come back, so they are dropped.
static void memory_add(PlanMemory *m, const Game *g) {
    if (m->len != g->len || m->n >= PLAN_MEMORY / 2) {
        plan_memory_reset(m);
        m->len = g->len;
    }
    memory_has(m, hash_full(g), 1);
}

// A new tree position: ask the network about it once.
static int new_node(const Game *g) {
    int i = pool_n++;
    Node *nd = &pool[i];
    nd->g = *g;
    float x[FEAT_MAX];
    NNCache c;
    dqn_features(feat, g, x);
    nn_forward(net, x, &c);
    nd->v = REWARD_DEATH;
    for (int a = 0; a < 3; a++) {
        Dir d = game_turn(g->dir, (Action)a);
        Point p = {g->body[0].x + DIR_DX[d], g->body[0].y + DIR_DY[d]};
        int deadly = game_is_deadly(g, p);
        nd->q[a] = deadly ? REWARD_DEATH : c.a[NN_LAYERS][a];
        nd->kind[a] = deadly ? E_DEAD : E_NEW;
        nd->n[a] = 0;
        nd->w[a] = 0.0f;
        nd->nout[a] = 0;
        if (nd->q[a] > nd->v) nd->v = nd->q[a];
    }
    // The prior: a softmax over the q-values of the moves that do not die.
    // AlphaZero's network outputs this directly; ours outputs q-values.
    float sum = 0.0f;
    for (int a = 0; a < 3; a++) {
        nd->prior[a] = nd->kind[a] == E_DEAD ? 0.0f : expf(nd->q[a] - nd->v);
        sum += nd->prior[a];
    }
    for (int a = 0; a < 3; a++) nd->prior[a] = sum > 0.0f ? nd->prior[a] / sum : 0.0f;
    nd->total = 0;
    return i;
}

// Replace the food with a guess: a random free cell, every one equally likely
// (which is how the game picks, but with our own random numbers).
static void guess_food(Game *g) {
    static unsigned char occ[HEIGHT][WIDTH];
    memset(occ, 0, sizeof(occ));
    for (int i = 0; i < g->len; i++) occ[g->body[i].y][g->body[i].x] = 1;
    int k = (int)(game_rand(&rng) % (uint32_t)(MAX_LEN - g->len));
    for (int y = 1; y < HEIGHT - 1; y++) {
        for (int x = 1; x < WIDTH - 1; x++) {
            if (!occ[y][x] && k-- == 0) {
                g->food = (Point){x, y};
                return;
            }
        }
    }
}

// The average return of move a, counting the network's guess as one extra
// "visit": with no simulations yet it is just the network's q.
static float value(const Node *nd, int a) {
    return (nd->q[a] + nd->w[a]) / (float)(1 + nd->n[a]);
}

// Which move to try: good so far, plus a bonus for moves the network likes
// and the search has tried less often ("PUCT", as in AlphaZero). When the
// search finds no real difference, the network's preference decides.
//
// Values are rescaled to 0..1 first (worst move here 0, best 1), so the bonus
// means the same everywhere. Without this, far from food every move is worth
// about 2.0 and the differences (0.05) drown in the bonus: the search then
// tries all moves equally often and the snake circles forever (MuZero
// rescales its values for the same reason).
static int select_move(const Node *nd) {
    float lo = 0.0f, hi = 0.0f;
    int any = 0;
    for (int a = 0; a < 3; a++) {
        if (nd->kind[a] == E_DEAD) continue;
        float v = value(nd, a);
        if (!any || v < lo) lo = v;
        if (!any || v > hi) hi = v;
        any = 1;
    }
    // But do not blow up tiny differences: gaps below MIN_RANGE (a tenth of
    // a meal) are noise, and then the network's preference (the prior) decides.
    if (hi - lo < MIN_RANGE) hi = lo + MIN_RANGE;
    int best = -1;
    float best_score = 0.0f;
    float explore = cfg->c * sqrtf((float)nd->total + 1.0f);
    for (int a = 0; a < 3; a++) {
        if (nd->kind[a] == E_DEAD) continue;
        float v = (value(nd, a) - lo) / (hi - lo);
        float s = v + explore * nd->prior[a] / (float)(1 + nd->n[a]);
        if (best < 0 || s > best_score) { best = a; best_score = s; }
    }
    return best; // -1: every move is deadly
}

// One simulation from position i. Returns the discounted reward collected
// from here on: rewards along the path, then the network's value at the end.
static float simulate(int i) {
    Node *nd = &pool[i];
    int a = select_move(nd);
    if (a < 0) return REWARD_DEATH;
    float G;
    switch (nd->kind[a]) {
        case E_WIN:
            G = REWARD_FOOD;
            break;
        case E_MOVE:
            G = cfg->gamma * simulate(nd->child[a][0]);
            break;
        case E_MEAL:
            if (nd->nout[a] < cfg->outcomes) {
                // Try another food spot: a new position, valued by the network.
                Game next = pool[nd->child[a][0]].g;
                guess_food(&next);
                int o = new_node(&next);
                nd->child[a][nd->nout[a]++] = o;
                G = REWARD_FOOD + cfg->gamma * pool[o].v;
            } else {
                // All spots exist: continue in the least explored one.
                int o = nd->child[a][0];
                for (int k = 1; k < nd->nout[a]; k++) {
                    if (pool[nd->child[a][k]].total < pool[o].total) o = nd->child[a][k];
                }
                G = REWARD_FOOD + cfg->gamma * simulate(o);
            }
            break;
        default: { // E_NEW: the first time this move is tried
            Game next = nd->g;
            Event ev = game_step_rel(&next, (Action)a);
            if (ev == EV_DIED) { // cannot happen (deadly moves are marked)
                nd->kind[a] = E_DEAD;
                G = REWARD_DEATH;
            } else if (ev == EV_WON) {
                nd->kind[a] = E_WIN;
                G = REWARD_FOOD;
            } else if (ev == EV_ATE) {
                // The game already placed the next food with its own random
                // numbers. The planner must not know that spot: guess instead.
                guess_food(&next);
                int o = new_node(&next);
                nd->kind[a] = E_MEAL;
                nd->child[a][0] = o;
                nd->nout[a] = 1;
                G = REWARD_FOOD + cfg->gamma * pool[o].v;
            } else {
                int o = new_node(&next);
                nd->kind[a] = E_MOVE;
                nd->child[a][0] = o;
                G = cfg->gamma * pool[o].v;
            }
        }
    }
    nd->n[a]++;
    nd->w[a] += G;
    nd->total++;
    return G;
}

// Seed the food guesses from the position itself, so the same game always
// gets the same moves (replays with --seed match), without using the game's
// random numbers.
static uint64_t hash_position(const Game *g) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    const int v[] = {g->body[0].x, g->body[0].y, g->body[g->len - 1].x,
                     g->body[g->len - 1].y, g->food.x, g->food.y, g->len,
                     (int)g->dir, g->steps_since_food};
    for (unsigned k = 0; k < sizeof(v) / sizeof(v[0]); k++) {
        h ^= (uint64_t)(unsigned)v[k] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
    }
    return h ? h : 1;
}

Action plan_action(const Net *n, FeatType f, const Game *g, const PlanCfg *c,
                   PlanMemory *mem, PlanInfo *info) {
    net = n;
    feat = f;
    cfg = c;
    rng = hash_position(g);
    if (pool_cap < c->sims + 1) { // each simulation adds at most one position
        free(pool);
        pool_cap = c->sims + 1;
        pool = malloc(sizeof(Node) * (size_t)pool_cap);
        if (!pool) { pool_cap = 0; return ACT_STRAIGHT; }
    }
    pool_n = 0;
    int root = new_node(g);
    for (int s = 0; s < c->sims; s++) simulate(root);

    // Moves ordered by how often the search explored them (ties: value).
    const Node *r = &pool[root];
    int order[3] = {0, 1, 2};
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            int a = order[i], b = order[j];
            if (r->n[b] > r->n[a] || (r->n[b] == r->n[a] && value(r, b) > value(r, a))) {
                order[i] = b;
                order[j] = a;
            }
        }
    }
    // Which moves lead back to a position seen since the last meal.
    int repeat[3] = {0, 0, 0};
    if (mem) {
        memory_add(mem, g);
        for (int a = 0; a < 3; a++) {
            if (r->kind[a] == E_DEAD) continue;
            Game next = *g;
            if (game_step_rel(&next, (Action)a) == EV_NONE) {
                repeat[a] = memory_has(mem, hash_full(&next), 0);
            }
        }
    }
    // The most explored move, except: never one the look-ahead proves is
    // doomed (the safety net; it does not know future food either), and
    // preferably not a repeat. If every safe move repeats, repeat.
    int vetoed[3] = {0, 0, 0}, checked[3] = {0, 0, 0};
    Action choice = (Action)order[0];
    int found = 0;
    for (int pass = 0; pass < 2 && !found; pass++) {
        for (int i = 0; i < 3; i++) {
            int a = order[i];
            if (r->kind[a] == E_DEAD) { vetoed[a] = 1; continue; }
            if (pass == 0 && repeat[a]) continue;
            if (c->veto && !checked[a]) {
                checked[a] = 1;
                Game next = *g;
                Event ev = game_step_rel(&next, (Action)a);
                if (ev == EV_ATE) next.food = (Point){-1, -1};
                vetoed[a] = look_doomed(&next, c->veto_depth, c->veto_budget) == 1;
            }
            if (vetoed[a]) continue;
            choice = (Action)a;
            found = 1;
            break;
        }
    }
    if (info) {
        for (int a = 0; a < 3; a++) {
            info->visits[a] = r->n[a];
            info->value[a] = value(r, a);
            info->net_q[a] = r->q[a];
            info->vetoed[a] = vetoed[a];
            info->deadly[a] = r->kind[a] == E_DEAD;
            info->repeat[a] = repeat[a];
        }
        info->nodes = pool_n;
    }
    return choice;
}
