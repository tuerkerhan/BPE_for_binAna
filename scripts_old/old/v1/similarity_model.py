import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import logging
import time
import random
import sys

# --- CORRECTED LOGGING CONFIGURATION ---
# Configure logging to handle UTF-8 characters correctly on all systems.
log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# File handler: Always write logs to a file with UTF-8
file_handler = logging.FileHandler('training.log', mode='w', encoding='utf-8')
file_handler.setFormatter(log_formatter)
logger.addHandler(file_handler)

# Console handler: Also use UTF-8 for console output to prevent errors
# This is especially important for Windows environments.
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(log_formatter)
logger.addHandler(stream_handler)
# --- END OF CORRECTION ---

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

# Load data from JSON Lines file
logger.info("Loading data from 'new_pairwise_100k.jsonl'")
data_list = []
# --- NOTE: Update the file path to match your system ---
with open('dataset/new_pairwise_100k.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        data_list.append(json.loads(line))
logger.info(f"Loaded {len(data_list)} pairs")

# Determine vocab_size and create a map of function properties
all_ids = set()
func_properties = {}
for datapoint in data_list:
    # func1
    all_ids.update(datapoint['func1_ids'])
    func1_tuple = tuple(datapoint['func1_ids'])
    if func1_tuple not in func_properties:
        func_properties[func1_tuple] = {'ids': datapoint['func1_ids'], 'len': datapoint['func1_len']}
    # func2
    all_ids.update(datapoint['func2_ids'])
    func2_tuple = tuple(datapoint['func2_ids'])
    if func2_tuple not in func_properties:
        func_properties[func2_tuple] = {'ids': datapoint['func2_ids'], 'len': datapoint['func2_len']}

vocab_size = max(all_ids) + 1  # +1 for padding
logger.info(f"Vocabulary size: {vocab_size}")

# Group functions based on transitive similarity (similarity=1)
logger.info("Grouping functions by transitive similarity (creating classes)...")
similarity_graph = defaultdict(set)
unique_functions = set(func_properties.keys())

for datapoint in data_list:
    if datapoint['similarity'] == 1:
        func1 = tuple(datapoint['func1_ids'])
        func2 = tuple(datapoint['func2_ids'])
        similarity_graph[func1].add(func2)
        similarity_graph[func2].add(func1)
logger.info(f"Identified {len(unique_functions)} unique functions")

# Find connected components for transitive similarity (these are the clusters/classes)
def find_connected_components(graph, funcs):
    clusters = []
    visited = set()
    def dfs(node, cluster):
        cluster.append(node)
        visited.add(node)
        for neighbor in graph.get(node, set()):
            if neighbor not in visited:
                dfs(neighbor, cluster)
    for func in funcs:
        if func not in visited:
            cluster = []
            dfs(func, cluster)
            clusters.append(cluster)
    return clusters

clusters = find_connected_components(similarity_graph, unique_functions)
logger.info(f"Created {len(clusters)} function clusters (classes) based on similarity=1")

# Assign clusters to splits (90% train, 5% val, 5% test)
logger.info("Splitting clusters into train, validation, and test sets...")
train_val_clusters, test_clusters = train_test_split(
    clusters, test_size=0.05, random_state=42
)
train_clusters, val_clusters = train_test_split(
    train_val_clusters, test_size=(0.05 / 0.95), random_state=42  # 5% of original total
)
logger.info(f"Cluster distribution: {len(train_clusters)} train, {len(val_clusters)} validation, {len(test_clusters)} test")

# --- NEW DATA GENERATION LOGIC ---
def create_balanced_dataset_from_clusters(clusters_for_split, func_properties):
    """
    Creates a balanced dataset from clusters.
    - Positive pairs: Functions from the same cluster.
    - Negative pairs: Functions from different clusters.
    """
    if not clusters_for_split:
        return []

    # Map function to its cluster for fast lookup
    func_to_cluster_map = {func: i for i, cluster in enumerate(clusters_for_split) for func in cluster}
    all_funcs_in_split = list(func_to_cluster_map.keys())

    # 1. Create all possible positive pairs within each cluster
    positive_pairs = []
    for cluster in clusters_for_split:
        if len(cluster) > 1:
            for i in range(len(cluster)):
                for j in range(i + 1, len(cluster)):
                    positive_pairs.append((cluster[i], cluster[j]))

    # 2. Create an equal number of negative pairs
    negative_pairs = set()
    target_negative_count = len(positive_pairs)
    if not all_funcs_in_split or target_negative_count == 0:
         logger.warning("Could not generate positive or negative pairs for this split.")
         return []

    while len(negative_pairs) < target_negative_count:
        func1, func2 = random.sample(all_funcs_in_split, 2)
        if func_to_cluster_map.get(func1) != func_to_cluster_map.get(func2):
            pair = tuple(sorted((func1, func2))) # Sort to ensure uniqueness
            negative_pairs.add(pair)

    # 3. Format pairs into the required data structure
    dataset = []
    for func1, func2 in positive_pairs:
        dataset.append({
            'func1_ids': func_properties[func1]['ids'], 'func1_len': func_properties[func1]['len'],
            'func2_ids': func_properties[func2]['ids'], 'func2_len': func_properties[func2]['len'],
            'similarity': 1.0
        })

    for func1, func2 in negative_pairs:
        dataset.append({
            'func1_ids': func_properties[func1]['ids'], 'func1_len': func_properties[func1]['len'],
            'func2_ids': func_properties[func2]['ids'], 'func2_len': func_properties[func2]['len'],
            'similarity': 0.0
        })

    random.shuffle(dataset)
    return dataset

logger.info("Generating new train, validation, and test sets as requested...")
train_data = create_balanced_dataset_from_clusters(train_clusters, func_properties)
val_data = create_balanced_dataset_from_clusters(val_clusters, func_properties)
test_data = create_balanced_dataset_from_clusters(test_clusters, func_properties)

logger.info(f"Train set: {len(train_data)} pairs, Validation set: {len(val_data)} pairs, Test set: {len(test_data)} pairs")

# Log similarity label distribution
if train_data:
    train_labels = [d['similarity'] for d in train_data]
    logger.info(f"Train set label distribution - 0: {train_labels.count(0.0)}, 1: {train_labels.count(1.0)}")
if val_data:
    val_labels = [d['similarity'] for d in val_data]
    logger.info(f"Validation set label distribution - 0: {val_labels.count(0.0)}, 1: {val_labels.count(1.0)}")
if test_data:
    test_labels = [d['similarity'] for d in test_data]
    logger.info(f"Test set label distribution - 0: {test_labels.count(0.0)}, 1: {test_labels.count(1.0)}")

# Custom Dataset class
class FunctionPairDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        datapoint = self.data_list[idx]
        func1_ids = torch.tensor(datapoint['func1_ids'], dtype=torch.long)
        func1_len = datapoint['func1_len']
        func2_ids = torch.tensor(datapoint['func2_ids'], dtype=torch.long)
        func2_len = datapoint['func2_len']
        similarity = torch.tensor(datapoint['similarity'], dtype=torch.float)
        return func1_ids, func1_len, func2_ids, func2_len, similarity

# Collate function to pad sequences
def collate_fn(batch):
    func1_ids_list, func1_lens, func2_ids_list, func2_lens, similarities = zip(*batch)
    func1_ids_padded = pad_sequence(func1_ids_list, batch_first=True, padding_value=0)
    func2_ids_padded = pad_sequence(func2_ids_list, batch_first=True, padding_value=0)
    func1_lens = torch.tensor(func1_lens, dtype=torch.long)
    func2_lens = torch.tensor(func2_lens, dtype=torch.long)
    similarities = torch.stack(similarities)
    return func1_ids_padded, func1_lens, func2_ids_padded, func2_lens, similarities

# Create DataLoaders
batch_size = 64
train_dataset = FunctionPairDataset(train_data)
val_dataset = FunctionPairDataset(val_data)
test_dataset = FunctionPairDataset(test_data)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
logger.info(f"DataLoaders created: {len(train_loader)} train batches, {len(val_loader)} validation batches, {len(test_loader)} test batches")

# Define Siamese MLP model
class SiameseMLP(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(SiameseMLP, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, func1_ids, func1_lengths, func2_ids, func2_lengths):
        embedded_func1 = self.embedding(func1_ids)
        mean_vec1 = embedded_func1.sum(dim=1) / func1_lengths.float().unsqueeze(1)
        embedded_func2 = self.embedding(func2_ids)
        mean_vec2 = embedded_func2.sum(dim=1) / func2_lengths.float().unsqueeze(1)
        concat_vec = torch.cat([mean_vec1, mean_vec2], dim=1)
        output = self.mlp(concat_vec)
        return output.squeeze(1)

# Hyperparameters
embedding_dim = 64
hidden_dim = 128
learning_rate = 0.001
num_epochs = 10
log_batch_interval = 10

# Initialize model, loss, and optimizer
model = SiameseMLP(vocab_size, embedding_dim, hidden_dim).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
logger.info("Initialized Siamese MLP model and optimizer")

# Training and evaluation functions
def train_model(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training", leave=False)):
        func1_ids, func1_lens, func2_ids, func2_lens, targets = [x.to(device) for x in batch]
        optimizer.zero_grad()
        outputs = model(func1_ids, func1_lens, func2_ids, func2_lens)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        predicted = (torch.sigmoid(outputs) > 0.5).float()
        all_preds.extend(predicted.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = np.mean(np.array(all_preds) == np.array(all_targets))
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    logger.info(f"Train Metrics -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    return avg_loss, accuracy

def evaluate_model(model, dataloader, criterion, split_name="Validation"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    if not dataloader:
        logger.warning(f"No data for {split_name} set. Skipping evaluation.")
        return 0.0, 0.0
    with torch.no_grad():
        for batch in dataloader:
            func1_ids, func1_lens, func2_ids, func2_lens, targets = [x.to(device) for x in batch]
            outputs = model(func1_ids, func1_lens, func2_ids, func2_lens)
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    avg_loss = total_loss / len(dataloader)
    accuracy = np.mean(np.array(all_preds) == np.array(all_targets)) if all_targets else 0.0
    precision = precision_score(all_targets, all_preds, zero_division=0)
    recall = recall_score(all_targets, all_preds, zero_division=0)
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    logger.info(f"{split_name} Metrics -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    return avg_loss, accuracy

# Training loop
logger.info("Starting training loop...")
best_val_loss = float('inf')
for epoch in range(num_epochs):
    start_time = time.time()
    logger.info(f"Epoch {epoch + 1}/{num_epochs} started")
    train_loss, train_accuracy = train_model(model, train_loader, optimizer, criterion)
    val_loss, val_accuracy = evaluate_model(model, val_loader, criterion, "Validation")
    epoch_time = time.time() - start_time
    logger.info(f"Epoch {epoch + 1}: Train Loss = {train_loss:.4f}, Train Acc = {train_accuracy:.4f}, "
                f"Val Loss = {val_loss:.4f}, Val Acc = {val_accuracy:.4f}, Time = {epoch_time:.2f}s")
    if val_data and val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pth')
        logger.info(f"Saved best model with validation loss: {best_val_loss:.4f}")

# Load best model and evaluate on test set
logger.info("Loading best model for test evaluation...")
if val_data:
    try:
        model.load_state_dict(torch.load('best_model.pth'))
    except FileNotFoundError:
        logger.warning("Could not find 'best_model.pth'. Evaluating with the last model state.")
test_loss, test_accuracy = evaluate_model(model, test_loader, criterion, "Test")
logger.info(f"Final Test Results: Loss = {test_loss:.4f}, Accuracy = {test_accuracy:.4f}")
logger.info("Training completed.")