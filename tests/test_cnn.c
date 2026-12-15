/*
 * Tests for the CNN: gradients, convolution, threading, a hand-computed step.
 */
#include "check.h"

// Same idea as test_gradient_check, for the convolutional network: every
// parameter (filters, biases, dense weights) is nudged and compared.
static float cnn_check_loss(const CNN *net, const float *x, CNNCache *c, int a,
                            float y) {
    cnn_forward(net, x, c);
    float d = c->q[a] - y;
    return 0.5f * d * d;
}

static void test_cnn_gradient_check(void) {
    uint64_t rng = 11;
    CNN net;
    CNNCache c;
    // Radius 3: 7x7 input -> conv 5x5 -> stride-2 conv 2x2. Small enough to
    // check every parameter, big enough that patches overlap.
    CHECK(cnn_init(&net, 3, 3, 4, 5, &rng));
    CHECK(cnn_cache_init(&c, &net));
    for (int l = 0; l < CNN_LAYERS; l++) {
        int end = l + 1 < CNN_LAYERS ? net.w_off[l + 1] : net.nparam;
        for (int o = 0; o < end - net.b_off[l]; o++) {
            net.p[net.b_off[l] + o] = 0.1f; // keep ReLUs away from their kink
        }
    }
    int nin = cnn_input_count(&net);
    float x[DQN_VIEW_COUNT(3)] = {0};
    for (int i = 0; i < nin; i++) {
        x[i] = (float)(game_rand(&rng) % 1000) / 1000.0f;
    }
    int a = 2;
    float y = 1.5f;

    static float grad[4096];
    CHECK(net.nparam <= 4096);
    memset(grad, 0, sizeof(grad));
    cnn_forward(&net, x, &c);
    cnn_backward(&net, &c, a, c.q[a] - y, grad);

    const float h = 1e-2f;
    float worst = 0.0f;
    for (int i = 0; i < net.nparam; i++) {
        float keep = net.p[i];
        net.p[i] = keep + h;
        float up = cnn_check_loss(&net, x, &c, a, y);
        net.p[i] = keep - h;
        float down = cnn_check_loss(&net, x, &c, a, y);
        net.p[i] = keep;
        float diff = fabsf((up - down) / (2 * h) - grad[i]);
        if (diff > worst) worst = diff;
    }
    CHECK(worst < 1e-2f);
    cnn_cache_free(&c);
    cnn_free(&net);
}

// A convolution uses the same filter everywhere, so moving the input one cell
// to the right moves conv1's output one cell to the right. That's what lets a
// CNN learn "body next to me" once instead of once per position.
static void test_conv_shift(void) {
    uint64_t rng = 5;
    CNN net;
    CNNCache c;
    CHECK(cnn_init(&net, 4, 4, 4, 8, &rng));
    CHECK(cnn_cache_init(&c, &net));
    int w = net.side[0], w1 = net.side[1];
    float x[DQN_VIEW_COUNT(4)], a1[4 * 7 * 7];

    memset(x, 0, sizeof(x));
    x[4 * w + 3] = 1.0f; // one obstacle at row 4, column 3
    cnn_forward(&net, x, &c);
    memcpy(a1, c.a1, sizeof(float) * net.ch[1] * w1 * w1);

    memset(x, 0, sizeof(x));
    x[4 * w + 4] = 1.0f; // the same obstacle one column to the right
    cnn_forward(&net, x, &c);

    float worst = 0.0f;
    for (int ch = 0; ch < net.ch[1]; ch++) {
        for (int yy = 0; yy < w1; yy++) {
            for (int xx = 0; xx + 1 < w1; xx++) {
                float before = a1[(ch * w1 + yy) * w1 + xx];
                float after = c.a1[(ch * w1 + yy) * w1 + xx + 1];
                if (fabsf(before - after) > worst) worst = fabsf(before - after);
            }
        }
    }
    CHECK(worst < 1e-6f);
    cnn_cache_free(&c);
    cnn_free(&net);
}

// Splitting the batch over threads must give the same update as one thread
// (up to rounding, since the sums are added in a different order).
static void test_cnn_threads_agree(void) {
    uint64_t rng = 3;
    CNN one, many, target;
    CHECK(cnn_init(&one, 3, 4, 4, 8, &rng));
    CHECK(cnn_init(&many, 3, 4, 4, 8, &rng));
    CHECK(cnn_init(&target, 3, 4, 4, 8, &rng));
    cnn_copy(&many, &one);

    int nin = cnn_input_count(&one);
    Replay rb;
    CHECK(replay_init(&rb, 64, nin));
    Game g;
    game_reset(&g, 9);
    float s[DQN_VIEW_COUNT(3)], s2[DQN_VIEW_COUNT(3)];
    dqn_view(&g, 3, s);
    for (int i = 0; i < 64; i++) {
        int a = (int)(game_rand(&rng) % 3);
        Event ev = game_step_rel(&g, (Action)a);
        dqn_view(&g, 3, s2);
        replay_push(&rb, s, a, ev == EV_DIED ? -10.0f : 0.0f, s2, ev == EV_DIED);
        if (!g.alive) game_reset(&g, game_rand(&rng) + 1);
        dqn_view(&g, 3, s);
    }

    CNNWork w1, w4;
    CHECK(cnn_work_init(&w1, &one, 16, 1));
    CHECK(cnn_work_init(&w4, &many, 16, 4));
    uint64_t r1 = 77, r4 = 77; // same batch for both
    cnn_train_batch(&one, &target, &rb, &w1, 0.9f, 1e-3f, &r1, NULL);
    cnn_train_batch(&many, &target, &rb, &w4, 0.9f, 1e-3f, &r4, NULL);

    float worst = 0.0f;
    for (int i = 0; i < one.nparam; i++) {
        float d = fabsf(one.p[i] - many.p[i]);
        if (d > worst) worst = d;
    }
    CHECK(worst < 1e-5f);
    cnn_work_free(&w1);
    cnn_work_free(&w4);
    replay_free(&rb);
    cnn_free(&one);
    cnn_free(&many);
    cnn_free(&target);
}

// cnn_train_batch must do exactly what the pieces do by hand: target from
// the target network on s2, Q(s, a) from the online network on s. (An early
// version accidentally trained on Q(s2, a); each piece was right, only the
// wiring was wrong, so only a test like this one catches it.)
static void test_cnn_train_step_by_hand(void) {
    uint64_t rng = 21;
    CNN net, ref, target;
    CHECK(cnn_init(&net, 3, 4, 4, 8, &rng));
    CHECK(cnn_init(&ref, 3, 4, 4, 8, &rng));
    CHECK(cnn_init(&target, 3, 4, 4, 8, &rng));
    cnn_copy(&ref, &net);
    int nin = cnn_input_count(&net);

    // One non-terminal transition whose s and s2 differ.
    Game g;
    Point body[] = {{10, 10}, {10, 11}, {10, 12}};
    setup(&g, body, 3, DIR_UP, (Point){11, 8});
    float s[DQN_VIEW_COUNT(3)], s2[DQN_VIEW_COUNT(3)];
    dqn_view(&g, 3, s);
    game_step_rel(&g, ACT_RIGHT);
    dqn_view(&g, 3, s2);
    Replay rb;
    CHECK(replay_init(&rb, 1, nin));
    replay_push(&rb, s, ACT_RIGHT, 0.5f, s2, 0);

    CNNWork w;
    CHECK(cnn_work_init(&w, &net, 1, 1));
    uint64_t r = 1;
    cnn_train_batch(&net, &target, &rb, &w, 0.9f, 1e-2f, &r, NULL);

    // The same step, by hand.
    CNNCache c;
    CHECK(cnn_cache_init(&c, &ref));
    replay_get(&rb, 0, s, s2);
    cnn_forward(&target, s2, &c);
    float y = dqn_target(0.5f, 0, 0.9f, c.q);
    cnn_forward(&ref, s, &c);
    float d = c.q[ACT_RIGHT] - y;
    if (d > 1.0f) d = 1.0f;
    if (d < -1.0f) d = -1.0f;
    static float grad[8192];
    CHECK(ref.nparam <= 8192);
    memset(grad, 0, sizeof(grad));
    cnn_backward(&ref, &c, ACT_RIGHT, d, grad);
    cnn_adam_step(&ref, grad, 1e-2f, 1);

    float worst = 0.0f;
    for (int i = 0; i < net.nparam; i++) {
        float diff = fabsf(net.p[i] - ref.p[i]);
        if (diff > worst) worst = diff;
    }
    CHECK(worst < 1e-6f);
    cnn_cache_free(&c);
    cnn_work_free(&w);
    replay_free(&rb);
    cnn_free(&net);
    cnn_free(&ref);
    cnn_free(&target);
}

void run_cnn_tests(void) {
    test_cnn_gradient_check();
    test_conv_shift();
    test_cnn_threads_agree();
    test_cnn_train_step_by_hand();
}
