import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# Dataset
class PairwiseAssemblyDataset(Dataset):
    def __init__(self, file_path):
        self.data = []
        self.vocab = {"<PAD>": 0, "<UNK>": 1}
        self.inverse_vocab = {0: "<PAD>", 1: "<UNK>"}

        with open(file_path, "r") as f:
            for line in f:
                item = json.loads(line.strip())
                self.data.append(item)
                for tok in item["func1_tokens"] + item["func2_tokens"]:
                    if tok not in self.vocab:
                        idx = len(self.vocab)
                        self.vocab[tok] = idx
                        self.inverse_vocab[idx] = tok

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        func1 = [self.vocab.get(tok, 1) for tok in item["func1_tokens"]]
        func2 = [self.vocab.get(tok, 1) for tok in item["func2_tokens"]]
        label = 1 if item["similarity"] == 1 else 0
        return torch.tensor(func1), torch.tensor(func2), torch.tensor(label, dtype=torch.float32)

# Collate
def collate_fn(batch):
    func1, func2, labels = zip(*batch)
    func1_padded = nn.utils.rnn.pad_sequence(func1, batch_first=True, padding_value=0)
    func2_padded = nn.utils.rnn.pad_sequence(func2, batch_first=True, padding_value=0)
    labels = torch.stack(labels)
    return func1_padded, func2_padded, labels

# Model
class PairwiseSimilarityModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.fc1 = nn.Linear(embedding_dim * 4, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, func1, func2):
        emb1 = self.embedding(func1).mean(dim=1)
        emb2 = self.embedding(func2).mean(dim=1)
        diff = torch.abs(emb1 - emb2)
        prod = emb1 * emb2
        combined = torch.cat([emb1, emb2, diff, prod], dim=1)
        x = self.relu(self.fc1(combined))
        out = torch.sigmoid(self.fc2(x)).squeeze(1)
        return out

# Train + Eval
def train_and_evaluate(train_file, test_file, epochs=10, batch_size=64, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset = PairwiseAssemblyDataset(train_file)
    test_dataset = PairwiseAssemblyDataset(test_file)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = PairwiseSimilarityModel(vocab_size=len(train_dataset.vocab)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for func1, func2, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            func1, func2, labels = func1.to(device), func2.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(func1, func2)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")

    # Save model
    torch.save(model.state_dict(), "sem_token_model_80k.pt")
    print("Model saved to sem_token_model.pt")

    # Eval
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for func1, func2, labels in tqdm(test_loader, desc="Evaluating"):
            func1, func2, labels = func1.to(device), func2.to(device), labels.to(device)
            outputs = model(func1, func2)
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, [1 if p > 0.5 else 0 for p in all_preds])
    f1 = f1_score(all_labels, [1 if p > 0.5 else 0 for p in all_preds])
    try:
        auc = roc_auc_score(all_labels, all_preds)
    except:
        auc = 0.0

    print(f"Test Accuracy: {acc:.4f}, F1: {f1:.4f}, ROC-AUC: {auc:.4f}")

# Run
if __name__ == "__main__":
    train_file = "train_80k.jsonl"
    test_file = "test_20k.jsonl"
    train_and_evaluate(train_file, test_file, epochs=15, batch_size=64, lr=1e-3)
