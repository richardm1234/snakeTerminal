/*
 * The training half of AlphaZero: the network learns from the planner.
 *
 *   ./alphazero play MODEL OUT.dat [--games N] [--first F] [--sims S]
 *                    [--depth D] [--budget B] [--min-visits V] [--nstep N]
 *   ./alphazero train MODEL OUT.bin DATA.dat... [--epochs E] [--lr LR] [--seed S]
 *
 * "play" lets the planner (planner.h, with MODEL as its network) play N games
 * and records every position: its features and up to three training targets,
 * one per move.
 *
 *   - the move the planner played: the real discounted rewards of the next
 *     N moves (--nstep, default 10; food +10, death -10, discount 0.95, as
 *     in train_dqn.c), plus the search's estimate from the position N moves
 *     later (--nstep 0: the whole real return to the end of the game);
 *   - a move that dies at once: -10, exactly;
 *   - another move the search explored at least V times: the played move's
 *     real return plus the search's estimate of how much better or worse
 *     this move is (the search judges differences between moves well, the
 *     game says how good the position really was);
 *   - a move the look-ahead vetoed as doomed, or one the search barely
 *     tried: no target (we do not know a good value for it).
 *
 * "train" starts from MODEL and fits its Q-outputs to those targets
 * (Huber loss, Adam), then saves OUT. The new network plays and plans
 * the next round. See PLANNER.md, "Learning from the planner".
 *
 * Games are seeded from their own random stream (not the one ./deaths uses),
 * so training never sees the evaluation games. --first F skips the first F
 * games of that stream, so rounds and parallel shards use different games.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dqn.h"
#include "game.h"
#include "nn.h"
#include "planner.h"

#define REWARD_FOOD 10.0f
#define REWARD_DEATH -10.0f
#define GAMMA 0.95f
#define MAX_STEPS 20000
#define TRUNCATE 100  // positions dropped at the end of a game that did not end in death
#define STREAM 777    // the self-play games' seed stream (./deaths uses 12345)
#define BATCH 64

// One recorded position.
typedef struct {
    uint8_t x[FEAT_MAX];   // features, stored as bytes like the replay buffer
    float target[3];
    uint8_t has[3];        // 1: target[a] is set
    uint8_t played;        // the planner's move
} Sample;

static void encode(const float *x, uint8_t *dst, int n) {
    for (int i = 0; i < n; i++) dst[i] = (uint8_t)(x[i] * 255.0f + 0.5f);
}

static void decode(const uint8_t *src, float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = src[i] / 255.0f;
}

static int play(int argc, char **argv) {
    if (argc < 4) return 2;
    const char *model = argv[2], *out = argv[3];
    int games = 10, first = 0, min_visits = 10, nstep = 10;
    PlanCfg cfg;
    plan_default(&cfg);
    cfg.sims = 100;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--games") && i + 1 < argc) games = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--first") && i + 1 < argc) first = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sims") && i + 1 < argc) cfg.sims = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) cfg.veto_depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--budget") && i + 1 < argc) cfg.veto_budget = atol(argv[++i]);
        else if (!strcmp(argv[i], "--min-visits") && i + 1 < argc) min_visits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--nstep") && i + 1 < argc) nstep = atoi(argv[++i]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (nstep < 0 || nstep > TRUNCATE) {
        fprintf(stderr, "--nstep must be 0 (whole game) to %d\n", TRUNCATE);
        return 2;
    }
    Net net;
    int feat;
    if (!nn_load(&net, &feat, model)) {
        fprintf(stderr, "could not load %s\n", model);
        return 1;
    }
    int nfeat = dqn_feature_count((FeatType)feat);
    FILE *f = fopen(out, "wb");
    if (!f) { perror(out); return 1; }
    fwrite(&nfeat, sizeof(int), 1, f);

    static Sample hist[MAX_STEPS];
    static int played[MAX_STEPS];
    static float reward[MAX_STEPS];
    static float search[MAX_STEPS]; // the search's estimate for the played move
    double bias = 0.0, bias2 = 0.0;
    long nbias = 0;
    uint64_t rng = STREAM;
    for (int e = 0; e < first; e++) { game_rand(&rng); game_rand(&rng); }
    long total = 0, agree = 0;
    for (int e = first; e < first + games; e++) {
        uint64_t seed = (uint64_t)game_rand(&rng) << 32;
        seed |= game_rand(&rng);
        Game g;
        game_reset(&g, seed);
        int t = 0;
        while (g.alive && g.steps_since_food <= QL_STARVE_STEPS(g.len) && t < MAX_STEPS) {
            float x[FEAT_MAX];
            dqn_features((FeatType)feat, &g, x);
            PlanInfo in;
            Action a = plan_action(&net, (FeatType)feat, &g, &cfg, &in);
            Sample *s = &hist[t];
            encode(x, s->x, nfeat);
            int best = 0;
            for (int b = 0; b < 3; b++) {
                s->has[b] = 0;
                if (in.net_q[b] > in.net_q[best]) best = b;
                if (b == (int)a) continue; // set below, from the real return
                if (in.deadly[b]) {
                    s->has[b] = 1;
                    s->target[b] = REWARD_DEATH;
                } else if (!in.vetoed[b] && in.visits[b] >= min_visits) {
                    s->has[b] = 2; // the search's value; anchored below
                    s->target[b] = in.value[b];
                }
            }
            agree += best == (int)a;
            s->played = (uint8_t)a;
            search[t] = in.value[a];
            Event ev = game_step_rel(&g, a);
            played[t] = a;
            reward[t] = ev == EV_DIED ? REWARD_DEATH
                      : (ev == EV_ATE || ev == EV_WON) ? REWARD_FOOD : 0.0f;
            t++;
        }
        // The real discounted return from each position, back to front.
        // A game that ended in death (or a full board) has nothing after the
        // end. A game cut short (starving, too long) does, so its last
        // positions are dropped: their returns would be too low.
        int keep = t;
        if (g.alive) keep = t > TRUNCATE ? t - TRUNCATE : 0;
        float G = 0.0f;
        for (int k = t - 1; k >= 0; k--) {
            G = reward[k] + GAMMA * G; // the whole real return (for the stats)
            // The target: with --nstep N, the real rewards of the next N moves,
            // then the search's estimate from there (less noise than the
            // whole return, where each random food spot adds its own luck).
            float target = G;
            if (nstep > 0 && k + nstep < t) {
                target = 0.0f;
                float disc = 1.0f;
                for (int i = 0; i < nstep; i++) {
                    target += disc * reward[k + i];
                    disc *= GAMMA;
                }
                target += disc * search[k + nstep];
            }
            hist[k].target[played[k]] = target;
            hist[k].has[played[k]] = 1;
            // Anchor the other moves to the same real return: keep the
            // search's difference between the moves, but shift it by how
            // far the search was off for the played move. Otherwise the
            // played move (a real return) and the others (the search's
            // estimates, which run about 2 too low) are on different scales.
            for (int b = 0; b < 3; b++) {
                if (hist[k].has[b] == 2) {
                    hist[k].target[b] += target - search[k];
                    hist[k].has[b] = 1;
                }
            }
            if (k < keep) {
                double d = search[k] - G;
                bias += d;
                bias2 += d * d;
                nbias++;
            }
        }
        fwrite(hist, sizeof(Sample), (size_t)keep, f);
        total += t;
        fprintf(stderr, "game %d: score %d, %s after %d steps, seed %llu\n", e, g.score,
                g.alive ? "starved" : "died", t, (unsigned long long)seed);
    }
    fclose(f);
    fprintf(stderr, "%ld positions; the network's best move was the planner's in %.1f%%\n",
            total, total ? 100.0 * agree / total : 0.0);
    if (nbias) {
        double m = bias / nbias;
        fprintf(stderr, "search estimate - real return, played move: mean %+.2f, rms %.2f\n",
                m, sqrt(bias2 / nbias));
    }
    nn_free(&net);
    return 0;
}

// Huber loss on every move that has a target; adds the gradient if train.
static float sample_loss(Net *net, const Sample *s, int nfeat, int train) {
    float x[FEAT_MAX];
    NNCache c;
    decode(s->x, x, nfeat);
    nn_forward(net, x, &c);
    float loss = 0.0f;
    for (int a = 0; a < 3; a++) {
        if (!s->has[a]) continue;
        float d = c.a[NN_LAYERS][a] - s->target[a];
        if (fabsf(d) <= 1.0f) {
            loss += 0.5f * d * d;
        } else {
            loss += fabsf(d) - 0.5f;
            d = d > 0.0f ? 1.0f : -1.0f;
        }
        if (train) nn_backward(net, &c, a, d);
    }
    return loss;
}

static int train(int argc, char **argv) {
    if (argc < 5) return 2;
    const char *model = argv[2], *out = argv[3];
    int epochs = 2;
    float lr = 3e-4f;
    uint64_t rng = 1;
    const char *files[64];
    int nfiles = 0;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--epochs") && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) rng = strtoull(argv[++i], NULL, 10);
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
        else if (nfiles < 64) files[nfiles++] = argv[i];
    }
    Net net;
    int feat;
    if (!nn_load(&net, &feat, model)) {
        fprintf(stderr, "could not load %s\n", model);
        return 1;
    }
    int nfeat = dqn_feature_count((FeatType)feat);

    // Load every data file into one array.
    Sample *data = NULL;
    long n = 0, cap = 0;
    for (int k = 0; k < nfiles; k++) {
        FILE *f = fopen(files[k], "rb");
        int nf = 0;
        if (!f || fread(&nf, sizeof(int), 1, f) != 1 || nf != nfeat) {
            fprintf(stderr, "%s: missing or made for other features\n", files[k]);
            return 1;
        }
        for (;;) {
            if (n == cap) {
                cap = cap ? cap * 2 : 65536;
                data = realloc(data, sizeof(Sample) * (size_t)cap);
                if (!data) { fprintf(stderr, "out of memory\n"); return 1; }
            }
            if (fread(&data[n], sizeof(Sample), 1, f) != 1) break;
            n++;
        }
        fclose(f);
    }
    if (n < 1000) { fprintf(stderr, "only %ld positions\n", n); return 1; }

    // Shuffle, then keep 5% aside to check the network is learning, not
    // memorising (positions from one game are similar, so this is optimistic).
    for (long i = n - 1; i > 0; i--) {
        long j = (long)(((uint64_t)game_rand(&rng) << 32 | game_rand(&rng)) % (uint64_t)(i + 1));
        Sample tmp = data[i]; data[i] = data[j]; data[j] = tmp;
    }
    long held = n / 20, ntrain = n - held;
    const Sample *val = data + ntrain;

    double vl = 0.0;
    for (long i = 0; i < held; i++) vl += sample_loss(&net, &val[i], nfeat, 0);
    printf("%ld positions (%ld held out); held-out loss before: %.3f\n", n, held, vl / held);
    for (int ep = 0; ep < epochs; ep++) {
        double tl = 0.0;
        for (long b = 0; b + BATCH <= ntrain; b += BATCH) {
            nn_zero_grad(&net);
            for (int k = 0; k < BATCH; k++) tl += sample_loss(&net, &data[b + k], nfeat, 1);
            nn_adam_step(&net, lr, BATCH);
        }
        vl = 0.0;
        for (long i = 0; i < held; i++) vl += sample_loss(&net, &val[i], nfeat, 0);
        printf("epoch %d: train loss %.3f, held-out loss %.3f\n", ep + 1, tl / ntrain, vl / held);
        fflush(stdout);
        // Reshuffle the training part for the next epoch.
        for (long i = ntrain - 1; i > 0; i--) {
            long j = (long)(((uint64_t)game_rand(&rng) << 32 | game_rand(&rng)) % (uint64_t)(i + 1));
            Sample tmp = data[i]; data[i] = data[j]; data[j] = tmp;
        }
    }
    if (!nn_save(&net, feat, out)) { fprintf(stderr, "could not save %s\n", out); return 1; }
    printf("saved %s\n", out);
    free(data);
    nn_free(&net);
    return 0;
}

int main(int argc, char **argv) {
    int r = 2;
    if (argc >= 2 && !strcmp(argv[1], "play")) r = play(argc, argv);
    else if (argc >= 2 && !strcmp(argv[1], "train")) r = train(argc, argv);
    if (r == 2) {
        fprintf(stderr,
                "usage: %s play MODEL OUT.dat [--games N] [--first F] [--sims S]\n"
                "                [--depth D] [--budget B] [--min-visits V] [--nstep N]\n"
                "       %s train MODEL OUT.bin DATA.dat... [--epochs E] [--lr LR] [--seed S]\n",
                argv[0], argv[0]);
    }
    return r;
}
