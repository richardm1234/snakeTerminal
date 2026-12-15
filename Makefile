# -fopenmp lets train_cnn split each batch over several CPU cores (cnn.c).
CFLAGS = -O2 -fopenmp -Wall -Wextra
LDLIBS = -lm
SRC = src
CORE = $(addprefix $(SRC)/,game.c qlearn.c nn.c dqn.c cnn.c lookahead.c planner.c)
HEADERS = $(wildcard $(SRC)/*.h)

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

test: $(SRC)/test.c $(CORE) $(HEADERS)
	$(CC) $(CFLAGS) $(SRC)/test.c $(CORE) -o test $(LDLIBS)

check: test
	./test

clean:
	rm -f snake train train_dqn train_cnn test deaths

.PHONY: all check clean
