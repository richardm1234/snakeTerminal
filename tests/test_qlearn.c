/*
 * Tests for the tabular Q-learning update.
 */
#include "check.h"

static void test_q_update(void) {
    static QTable t;
    memset(&t, 0, sizeof(t));
    t.q[1][0] = 1.0f;
    t.q[2][0] = 2.0f; t.q[2][1] = 5.0f; t.q[2][2] = 3.0f;

    // target = 1 + 0.9 * 5 = 5.5 ; Q = 1 + 0.5 * (5.5 - 1) = 3.25
    ql_update(&t, 1, 0, 1.0f, 2, 0, 0.5f, 0.9f);
    CHECK(fabsf(t.q[1][0] - 3.25f) < 1e-6f);

    // Terminal: no bootstrapping. target = 1 ; Q = 3.25 + 0.5 * (1 - 3.25)
    ql_update(&t, 1, 0, 1.0f, 2, 1, 0.5f, 0.9f);
    CHECK(fabsf(t.q[1][0] - 2.125f) < 1e-6f);

    CHECK(ql_best(&t, 2) == 1);
}

void run_qlearn_tests(void) {
    test_q_update();
}
