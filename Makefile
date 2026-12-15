# -fopenmp lets train_cnn split each batch over several CPU cores (cnn.c).
CFLAGS = -O2 -fopenmp -Wall -Wextra
LDLIBS = -lm
SRC = src
CORE = $(addprefix $(SRC)/,game.c qlearn.c nn.c dqn.c cnn.c lookahead.c planner.c)
HEADERS = $(wildcard $(SRC)/*.h)

TESTS = $(wildcard tests/*.c)

all: snake train train_dqn train_cnn test deaths

snake: $(SRC)/snake.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/snake.c $(CORE) -o snake -lncurses $(LDLIBS)

train: $(SRC)/train.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/train.c $(CORE) -o train $(LDLIBS)

train_dqn: $(SRC)/train_dqn.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/train_dqn.c $(CORE) -o train_dqn $(LDLIBS)

train_cnn: $(SRC)/train_cnn.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/train_cnn.c $(CORE) -o train_cnn $(LDLIBS)

deaths: $(SRC)/deaths.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/deaths.c $(CORE) -o deaths $(LDLIBS)

test: $(TESTS) tests/check.h $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) -I$(SRC) -Itests $(TESTS) $(CORE) -o test $(LDLIBS)

check: test
	./test

# Same tests under AddressSanitizer + UndefinedBehaviorSanitizer (any finding aborts).
sanitize: $(TESTS) tests/check.h $(CORE) $(HEADERS)
	$(CC) -O1 -g -fopenmp -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all \
		-I$(SRC) -Itests $(TESTS) $(CORE) -o test_san $(LDLIBS)
	./test_san

# Static analysis; fails on any warning.
lint:
	cppcheck --enable=warning,performance,portability --error-exitcode=1 --inline-suppr \
		--suppress=missingIncludeSystem -I$(SRC) -Itests $(SRC) tests

clean:
	rm -f snake train train_dqn train_cnn test deaths test_san

.PHONY: all check sanitize lint clean
