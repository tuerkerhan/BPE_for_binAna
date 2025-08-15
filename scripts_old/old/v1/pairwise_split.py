import json
import random
import sys

def split_pairwise_dataset(input_file, train_file, test_file, split_ratio=0.8, seed=42):
    random.seed(seed)

    with open(input_file, 'r') as f:
        data = [line.strip() for line in f if line.strip()]

    random.shuffle(data)

    split_point = int(len(data) * split_ratio)
    train_data = data[:split_point]
    test_data = data[split_point:]

    with open(train_file, 'w') as f:
        for line in train_data:
            f.write(line + '\n')

    with open(test_file, 'w') as f:
        for line in test_data:
            f.write(line + '\n')

    print(f"Total samples: {len(data)}")
    print(f"Train samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python pairwise_split.py <input_pairwise_dataset.jsonl> <train_output.jsonl> <test_output.jsonl>")
        sys.exit(1)

    input_file = sys.argv[1]
    train_file = sys.argv[2]
    test_file = sys.argv[3]

    split_pairwise_dataset(input_file, train_file, test_file)
