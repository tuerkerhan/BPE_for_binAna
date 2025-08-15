import json
import os
import sys
from tqdm import tqdm

class PairwiseDatasetBuilder:
    def __init__(self, merge_rules):
        self.merge_rules = [tuple(rule.split("_")) for rule in merge_rules]

    def sanitize_filename(self, name):
        name = name.replace("::", "--")
        name = name.replace("<", "_")
        name = name.replace(">", "_")
        name = name.replace("*", "_")
        name = name.replace(" ", "")
        return name

    def normalize_token(self, token):
        if token in {"ADDR", "MEM", "CONST"}:
            return token

        if token.startswith("_Z"):
            return "SYMBOL"

        if any(x in token for x in ["<", ">", "::", "std", "char_traits", "allocator"]):
            return "SYMBOL"

        if any(x in token for x in ["qword ptr", "dword ptr", "xmmword ptr", "byte ptr", "word ptr"]):
            return "MEM"

        if token.startswith("0x"):
            return "ADDR"

        if len(token) > 30:
            return "SYMBOL"

        if "_" in token and token.islower() == False:
            return "SYMBOL"

        return token

    def tokenize_and_normalize(self, code):
        parts = code.strip().split()
        if not parts:
            return []
        opcode = parts[0]
        operands = " ".join(parts[1:]).split(",")
        operands = [self.normalize_token(op.strip()) for op in operands if op.strip()]
        return [opcode] + operands

    def encode_sequence(self, tokens):
        seq = tokens[:]
        for pair in self.merge_rules:
            new_token = "_".join(pair)
            i = 0
            while i < len(seq)-1:
                if (seq[i], seq[i+1]) == pair:
                    seq[i] = new_token
                    del seq[i+1]
                else:
                    i += 1
        return seq

    def extract_sequence(self, func_json):
        sequence = []
        asm = func_json.get("asm", {})
        for addr, instrs in asm.items():
            for _, instr_data in instrs.items():
                code = instr_data.get("code", "")
                tokens = self.tokenize_and_normalize(code)
                sequence.extend(tokens)
        return sequence

    def build_pairwise_dataset(self, pair_file, asm_root, output_file, max_pairs=None):
        pairs = []
        with open(pair_file, 'r') as f:
            for line in f:
                pairs.append(json.loads(line.strip()))

        dataset = []

        for idx, item in enumerate(tqdm(pairs, desc="Building pairwise dataset")):
            if max_pairs is not None and idx >= max_pairs:
                break

            id_ = item["datapoint_id"]
            path1, path2 = item["paths"]
            label = 1 if item["similarity"] == "+1" else 0

            file1 = os.path.join(asm_root, self.sanitize_filename(path1.lstrip("/")))
            file2 = os.path.join(asm_root, self.sanitize_filename(path2.lstrip("/")))

            try:
                with open(file1, 'r') as f1:
                    func1_json = json.load(f1)
                with open(file2, 'r') as f2:
                    func2_json = json.load(f2)

                seq1 = self.extract_sequence(func1_json)
                seq2 = self.extract_sequence(func2_json)

                seq1_encoded = self.encode_sequence(seq1)
                seq2_encoded = self.encode_sequence(seq2)

                dataset.append({
                    "datapoint_id": id_,
                    "func1_tokens": seq1_encoded,
                    "func2_tokens": seq2_encoded,
                    "similarity": label
                })

            except Exception as e:
                print(f"Skipping {id_} due to error: {e}")

        with open(output_file, 'w') as out_f:
            for data in dataset:
                out_f.write(json.dumps(data) + "\n")

        print(f"Pairwise dataset saved to {output_file}")

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python build_pairwise_dataset.py <bpe_merge_rules.json> <binary_similarity-train.jsonl> <asm_root_folder> <output_file.jsonl> [max_pairs]")
        sys.exit(1)

    merge_rules_file = sys.argv[1]
    pair_file = sys.argv[2]
    asm_root = sys.argv[3]
    output_file = sys.argv[4]

    max_pairs = int(sys.argv[5]) if len(sys.argv) > 5 else None

    with open(merge_rules_file, 'r') as f:
        merge_rules = json.load(f)

    builder = PairwiseDatasetBuilder(merge_rules)
    builder.build_pairwise_dataset(pair_file, asm_root, output_file, max_pairs)
