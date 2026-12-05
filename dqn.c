#include "dqn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "lookahead.h"

int dqn_feature_count(FeatType f) {
    switch (f) {
        case FEAT_VIEW: return FEAT_VIEW_N;
        case FEAT_TAIL: return FEAT_TAIL_N;
        case FEAT_HUNGER: return FEAT_HUNGER_N;
        case FEAT_SPACE: return FEAT_SPACE_N;
        case FEAT_REACH: return FEAT_REACH_N;
        default:        return FEAT_SMALL_N;
    }
}

const char *dqn_feature_name(FeatType f) {
    switch (f) {
        case FEAT_VIEW: return "view";
        case FEAT_TAIL: return "tail";
        case FEAT_HUNGER: return "hunger";
        case FEAT_SPACE: return "space";
        case FEAT_REACH: return "reach";
        default:        return "small";
    }
}

static int small_features(const Game *g, float *x) {
    int s = ql_state(g);
    for (int i = 0; i < FEAT_SMALL_N; i++) {
        x[i] = (float)((s >> i) & 1);
    }
    return FEAT_SMALL_N;
}

// Is p ahead of / behind / left of / right of the head, relative to the
// heading? Writes 4 values (0 or 1) to out.
static void relative_direction(const Game *g, Point p, float *out) {
    int fx = DIR_DX[g->dir], fy = DIR_DY[g->dir];
    int rx = DIR_DX[(g->dir + 1) % 4], ry = DIR_DY[(g->dir + 1) % 4];
    int vx = p.x - g->body[0].x, vy = p.y - g->body[0].y;
    int ahead = vx * fx + vy * fy, side = vx * rx + vy * ry;
    out[0] = ahead > 0;
    out[1] = ahead < 0;
    out[2] = side < 0; // left
    out[3] = side > 0; // right
}

int dqn_view(const Game *g, int radius, float *x) {
    // Mark the cells that would kill the head (like game_is_deadly: the tail
    // moves away this step, so it is not marked). The head itself isn't either.
    static unsigned char body[HEIGHT][WIDTH];
    memset(body, 0, sizeof(body));
    for (int i = 1; i < g->len - 1; i++) {
        body[g->body[i].y][g->body[i].x] = 1;
    }

    Point head = g->body[0];
    int w = 2 * radius + 1;
    // Unit vectors for "forward" and "right" in board coordinates.
    int fx = DIR_DX[g->dir], fy = DIR_DY[g->dir];
    int rx = DIR_DX[(g->dir + 1) % 4], ry = DIR_DY[(g->dir + 1) % 4];

    float *obstacle = x, *food = x + w * w;
    // Window row 0 is the farthest row ahead, column 0 the farthest left.
    for (int row = 0; row < w; row++) {
        for (int col = 0; col < w; col++) {
            int fwd = radius - row, right = col - radius;
            int px = head.x + fwd * fx + right * rx;
            int py = head.y + fwd * fy + right * ry;
            int k = row * w + col;
            int wall = px <= 0 || px >= WIDTH - 1 || py <= 0 || py >= HEIGHT - 1;
            obstacle[k] = (wall || body[py][px]) ? 1.0f : 0.0f;
            food[k] = (px == g->food.x && py == g->food.y) ? 1.0f : 0.0f;
        }
    }

    // Food direction relative to the heading, so it also works when the food
    // is outside the window.
    float *extra = x + 2 * w * w;
    relative_direction(g, g->food, extra);
    extra[4] = (float)g->len / MAX_LEN;
    return DQN_VIEW_COUNT(radius);
}

static int view_features(const Game *g, float *x) {
    return dqn_view(g, VIEW_R, x);
}

// The view, plus where the tail is. The tail is the one part of the body that
// is always safe to follow (it moves away every step), and for a long snake it
// is usually outside the window.
static int tail_features(const Game *g, float *x) {
    view_features(g, x);
    float *tail = x + FEAT_VIEW_N;
    Point head = g->body[0], end = g->body[g->len - 1];
    relative_direction(g, end, tail);
    // Manhattan distance, scaled so the farthest two interior cells give 1.
    int dist = abs(end.x - head.x) + abs(end.y - head.y);
    tail[4] = (float)dist / (WIDTH - 3 + HEIGHT - 3);
    return FEAT_TAIL_N;
}

// The view plus one number: how far the snake is through its starvation
// limit. Without it, starving would end episodes at a moment the network
// cannot see coming.
static int hunger_features(const Game *g, float *x) {
    view_features(g, x);
    float h = (float)g->steps_since_food / (float)QL_STARVE_STEPS(g->len);
    x[FEAT_VIEW_N] = h < 1.0f ? h : 1.0f;
    return FEAT_HUNGER_N;
}

int dqn_free_area(const Game *g, Action a, int cap) {
    Dir d = game_turn(g->dir, a);
    Point p = {g->body[0].x + DIR_DX[d], g->body[0].y + DIR_DY[d]};
    if (game_is_deadly(g, p)) return 0;

    // After the move the body is the new head plus body[0 .. len-2]: the
    // tail has moved on. (Eating would keep the tail; ignored here.)
    unsigned char blocked[HEIGHT][WIDTH] = {0};
    for (int i = 0; i < g->len - 1; i++) blocked[g->body[i].y][g->body[i].x] = 1;
    for (int x = 0; x < WIDTH; x++) blocked[0][x] = blocked[HEIGHT - 1][x] = 1;
    for (int y = 0; y < HEIGHT; y++) blocked[y][0] = blocked[y][WIDTH - 1] = 1;

    static Point queue[MAX_LEN];
    int qh = 0, qt = 0, found = 0;
    blocked[p.y][p.x] = 1;
    queue[qt++] = p;
    while (qh < qt && found < cap) {
        Point c = queue[qh++];
        for (int k = 0; k < 4; k++) {
            Point n = {c.x + DIR_DX[k], c.y + DIR_DY[k]};
            if (blocked[n.y][n.x]) continue;
            blocked[n.y][n.x] = 1;
            found++;
            queue[qt++] = n;
        }
    }
    return found < cap ? found : cap;
}

// The view plus, for each action, how much room it leads into compared to
// the snake's length (capped at 1 = "enough room for the whole body").
// The death analysis found that almost every death is a trap closed many
// moves earlier; a 9x9 window cannot show how big a region is, but a flood
// fill can. This hands the network the number it cannot compute itself.
static int space_features(const Game *g, float *x) {
    view_features(g, x);
    for (int a = 0; a < 3; a++) {
        x[FEAT_VIEW_N + a] = (float)dqn_free_area(g, (Action)a, g->len) / (float)g->len;
    }
    return FEAT_SPACE_N;
}

// The space features plus, for each action, whether the head can still
// follow its own tail afterwards (lookahead.h). A snake that can chase its
// tail is safe for good, so this flags the moves that keep a way out. The
// free-area numbers can't: a region can be big enough and still close up
// before the body has moved out of it.
static int reach_features(const Game *g, float *x) {
    space_features(g, x);
    for (int a = 0; a < 3; a++) {
        Game next = *g;
        Event ev = game_step_rel(&next, (Action)a);
        // After a meal the game has already placed the next food with its
        // own random numbers: forget it, nobody can know that yet.
        if (ev == EV_ATE) next.food = (Point){-1, -1};
        x[FEAT_SPACE_N + a] = (float)look_can_reach_tail(&next);
    }
    return FEAT_REACH_N;
}

int dqn_features(FeatType f, const Game *g, float *x) {
    switch (f) {
        case FEAT_VIEW: return view_features(g, x);
        case FEAT_TAIL: return tail_features(g, x);
        case FEAT_HUNGER: return hunger_features(g, x);
        case FEAT_SPACE: return space_features(g, x);
        case FEAT_REACH: return reach_features(g, x);
        default:        return small_features(g, x);
    }
}

int replay_init(Replay *rb, int cap, int nfeat) {
    memset(rb, 0, sizeof(*rb));
    rb->cap = cap;
    rb->nfeat = nfeat;
    rb->s = malloc((size_t)cap * nfeat);
    rb->s2 = malloc((size_t)cap * nfeat);
    rb->a = malloc(cap);
    rb->done = malloc(cap);
    rb->r = malloc(sizeof(float) * cap);
    if (!rb->s || !rb->s2 || !rb->a || !rb->done || !rb->r) {
        replay_free(rb);
        return 0;
    }
    return 1;
}

#define PRIO_EPS 0.01f // keeps every transition's priority above 0

int replay_enable_priority(Replay *rb, float alpha) {
    rb->leaves = 1;
    while (rb->leaves < rb->cap) rb->leaves *= 2;
    rb->tree = calloc(2 * (size_t)rb->leaves, sizeof(double));
    rb->alpha = alpha;
    rb->beta = 1.0f;
    rb->max_prio = 1.0f;
    return rb->tree != NULL;
}

static void tree_set(Replay *rb, int i, double value) {
    int k = rb->leaves + i;
    rb->tree[k] = value;
    for (k /= 2; k >= 1; k /= 2) { // every parent is the sum of its two children
        rb->tree[k] = rb->tree[2 * k] + rb->tree[2 * k + 1];
    }
}

int replay_sample(const Replay *rb, double u) {
    double x = u * rb->tree[1];
    int k = 1;
    while (k < rb->leaves) { // walk down: left if x falls in the left half
        if (x < rb->tree[2 * k]) {
            k = 2 * k;
        } else {
            x -= rb->tree[2 * k];
            k = 2 * k + 1;
        }
    }
    int i = k - rb->leaves;
    return i < rb->size ? i : rb->size - 1; // guard against rounding at the end
}

void replay_set_priority(Replay *rb, int i, float td_error) {
    float p = fabsf(td_error) + PRIO_EPS;
    if (p > rb->max_prio) rb->max_prio = p;
    tree_set(rb, i, pow(p, rb->alpha));
}

void replay_free(Replay *rb) {
    free(rb->tree);
    free(rb->s);
    free(rb->s2);
    free(rb->a);
    free(rb->done);
    free(rb->r);
    memset(rb, 0, sizeof(*rb));
}

static void encode(uint8_t *dst, const float *x, int n) {
    for (int i = 0; i < n; i++) {
        dst[i] = (uint8_t)(x[i] * 255.0f + 0.5f);
    }
}

static void decode(float *x, const uint8_t *src, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = src[i] / 255.0f;
    }
}

void replay_get(const Replay *rb, int i, float *s, float *s2) {
    decode(s, rb->s + (size_t)i * rb->nfeat, rb->nfeat);
    decode(s2, rb->s2 + (size_t)i * rb->nfeat, rb->nfeat);
}

void replay_push(Replay *rb, const float *s, int a, float r, const float *s2,
                 int done) {
    int i = rb->next;
    encode(rb->s + (size_t)i * rb->nfeat, s, rb->nfeat);
    encode(rb->s2 + (size_t)i * rb->nfeat, s2, rb->nfeat);
    rb->a[i] = (uint8_t)a;
    rb->r[i] = r;
    rb->done[i] = (uint8_t)done;
    if (rb->tree) {
        tree_set(rb, i, pow(rb->max_prio, rb->alpha)); // replayed at least once soon
    }
    rb->next = (i + 1) % rb->cap; // overwrite the oldest once full
    if (rb->size < rb->cap) {
        rb->size++;
    }
}

static int argmax3(const float *q) {
    int best = 0;
    for (int a = 1; a < QL_ACTIONS; a++) {
        if (q[a] > q[best]) {
            best = a;
        }
    }
    return best;
}

int dqn_best(const Net *net, const float *x) {
    NNCache c;
    nn_forward(net, x, &c);
    return argmax3(c.a[NN_LAYERS]);
}

int dqn_act(const Net *net, const float *x, float eps, uint64_t *rng) {
    float u = (float)game_rand(rng) / 4294967296.0f;
    if (u < eps) {
        return (int)(game_rand(rng) % QL_ACTIONS); // explore
    }
    return dqn_best(net, x);                       // exploit
}

float dqn_target(float r, int done, float gamma, const float *q_next) {
    if (done) {
        return r;
    }
    return r + gamma * q_next[argmax3(q_next)];
}

float dqn_target_double(float r, int done, float gamma,
                        const float *q_next_online, const float *q_next_target) {
    if (done) {
        return r;
    }
    return r + gamma * q_next_target[argmax3(q_next_online)];
}

#define BATCH_MAX 256

float dqn_train_batch(Net *online, const Net *target, Replay *rb,
                      int batch, float gamma, float lr, int double_dqn,
                      uint64_t *rng, float *mean_q) {
    static NNCache c, cn, co;
    float s[FEAT_MAX], s2[FEAT_MAX];
    float loss = 0.0f, qsum = 0.0f;
    int idx[BATCH_MAX];
    float weight[BATCH_MAX];

    if (batch > BATCH_MAX) batch = BATCH_MAX;
    if (rb->tree) {
        // Split the total priority into `batch` equal slices and take one
        // sample from each. Rare high-priority transitions come up more
        // often, so their gradient is scaled down by the importance weight
        // (size * P(i))^-beta, normalised so the largest weight is 1.
        double total = rb->tree[1];
        float wmax = 0.0f;
        for (int k = 0; k < batch; k++) {
            double u = (k + game_rand(rng) / 4294967296.0) / batch;
            idx[k] = replay_sample(rb, u);
            double prob = rb->tree[rb->leaves + idx[k]] / total;
            weight[k] = (float)pow(rb->size * prob, -rb->beta);
            if (weight[k] > wmax) wmax = weight[k];
        }
        for (int k = 0; k < batch; k++) weight[k] /= wmax;
    } else {
        for (int k = 0; k < batch; k++) {
            idx[k] = (int)(game_rand(rng) % (uint32_t)rb->size);
            weight[k] = 1.0f;
        }
    }

    nn_zero_grad(online);
    for (int k = 0; k < batch; k++) {
        int i = idx[k];
        replay_get(rb, i, s, s2);
        int a = rb->a[i];

        // The target comes from the *target* network and is treated as a
        // constant: no gradient flows through it.
        nn_forward(target, s2, &cn);
        float y;
        if (double_dqn) {
            nn_forward(online, s2, &co);
            y = dqn_target_double(rb->r[i], rb->done[i], gamma,
                                  co.a[NN_LAYERS], cn.a[NN_LAYERS]);
        } else {
            y = dqn_target(rb->r[i], rb->done[i], gamma, cn.a[NN_LAYERS]);
        }

        nn_forward(online, s, &c);
        float *q = c.a[NN_LAYERS];
        qsum += q[argmax3(q)];

        // Huber loss: squared for small errors, linear for large ones, so a
        // single surprising transition can't produce a huge gradient.
        float d = q[a] - y;
        if (rb->tree) {
            replay_set_priority(rb, i, d);
        }
        if (fabsf(d) <= 1.0f) {
            loss += weight[k] * 0.5f * d * d;
        } else {
            loss += weight[k] * (fabsf(d) - 0.5f);
            d = d > 0.0f ? 1.0f : -1.0f; // the slope of the linear part
        }
        nn_backward(online, &c, a, weight[k] * d);
    }
    nn_adam_step(online, lr, batch);

    if (mean_q) {
        *mean_q = qsum / batch;
    }
    return loss / batch;
}

float dqn_nstep_return(const float *r, int n, float gamma) {
    float sum = 0.0f;
    for (int k = n - 1; k >= 0; k--) {
        sum = r[k] + gamma * sum;
    }
    return sum;
}
