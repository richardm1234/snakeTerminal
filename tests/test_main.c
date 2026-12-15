/*
 * Runs every test file and reports the totals.
 *   make check
 */
#include "check.h"

int test_checks = 0;
int test_failures = 0;

int main(void) {
    run_game_tests();
    run_qlearn_tests();
    run_dqn_tests();
    run_planner_tests();
    run_features_tests();
    run_cnn_tests();

    if (test_failures) {
        printf("%d of %d check(s) failed\n", test_failures, test_checks);
        return 1;
    }
    printf("All tests passed (%d checks)\n", test_checks);
    return 0;
}
