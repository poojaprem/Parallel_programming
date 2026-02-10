CC = mpicc
CFLAGS = -O3 -Wall -Wextra
LDFLAGS = -lm
TARGET = matmul
SRC = matmul.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
