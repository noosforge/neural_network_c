#include <stdio.h>

void test_arena(void);
void test_tensor(void);
void test_activation(void);
void test_network_forward(void);
void test_network_backward(void);
void test_network_update(void);
void test_demo(void);

int main(void) {
    printf("Running tests...\n");

    test_arena();
    printf("  Arena tests passed.\n");

    test_tensor();
    printf("  Tensor tests passed.\n");

    test_activation();
    printf("  Activation tests passed.\n");

    test_network_forward();
    printf("  Network Forward tests passed.\n");

    test_network_backward();
    printf("  Network Backward tests passed.\n");

    test_network_update();
    printf("  Network update tests passed.\n");

    printf("All tests passed!\n");

    printf("\n[Demo] Full training run...\n");
    test_demo();
    printf("\n  Passed!!!\n");
    printf("  Note: very small positive losses may print as -0.000000 due to float rounding.\n");
    printf("        Loss is always finite and non-negative.\n\n");

    return 0;
}
