# train_hybrid_router.py (Corrected Filename Logic)

import os, csv
import pandas as pd
import numpy as np
from tqdm import tqdm
import joblib
import argparse
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

# --- PyTorch Imports ---
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =====================================================================================
#  1. SETUP ARGUMENT PARSER
# =====================================================================================
parser = argparse.ArgumentParser(description='Train the Hybrid (LSTM + Features) Router.')
parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., ML1M)')
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

SEED = args.seed
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
SEED_SUFFIX = f"_seed{SEED}"

def record_router_metrics(dataset, router_type, strategy, seed, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary',
                                                  pos_label=1, zero_division=0)
    path = 'router_training_metrics.csv'
    new = not os.path.isfile(path)
    with open(path, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['dataset', 'router_type', 'strategy', 'seed', 'n_test',
                        'accuracy', 'precision_T5', 'recall_T5', 'f1_T5'])
        w.writerow([dataset, router_type, strategy, seed, len(y_true),
                    f'{acc:.6f}', f'{p:.6f}', f'{r:.6f}', f'{f1:.6f}'])
    print(f"   [saved metrics] acc={acc:.4f} P={p:.4f} R={r:.4f} F1={f1:.4f} -> {path}")

# =====================================================================================
#  2. CONFIGURATION
# =====================================================================================
DATASET_NAME = args.dataset
dataset_lower = args.dataset.lower() # Use a consistent variable name

# --- FIX: Correctly construct the input filename ---
INPUT_FILENAME = f"artifacts/router_data/router_training_data_hybrid_{dataset_lower}.csv"
# ---------------------------------------------------

# --- Hyperparameters ---
EMBEDDING_DIM = 64
LSTM_HIDDEN_DIM = 128
NUM_LSTM_LAYERS = 2
LEARNING_RATE = 0.001
EPOCHS = 15
BATCH_SIZE = 128
NUM_FEATURES = 7

# =====================================================================================
#  3. MODEL AND DATASET DEFINITION
# =====================================================================================

class Attention(nn.Module):
    """A simple Attention layer."""
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_output):
        # lstm_output shape: (batch_size, seq_len, hidden_dim)
        attn_weights = F.softmax(self.attn(lstm_output), dim=1)
        # attn_weights shape: (batch_size, seq_len, 1)
        context_vector = torch.sum(attn_weights * lstm_output, dim=1)
        # context_vector shape: (batch_size, hidden_dim)
        return context_vector, attn_weights

class HybridRouter(nn.Module):
    def __init__(self, vocab_size, embedding_dim, lstm_hidden_dim, num_lstm_layers, num_features):
        super(HybridRouter, self).__init__()
        # --- Sequence Head (Private Investigator) ---
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, lstm_hidden_dim, num_layers=num_lstm_layers, batch_first=True, bidirectional=True)
        # The attention layer input is doubled because of Bi-LSTM
        self.attention = Attention(lstm_hidden_dim * 2)
        
        # --- Combined MLP (The Judge) ---
        # Input size = (LSTM output) + (num static features)
        combined_input_dim = (lstm_hidden_dim * 2) + num_features
        
        self.layer_norm = nn.LayerNorm(combined_input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(combined_input_dim, combined_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(combined_input_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x_seq, x_feat):
        # Process sequence
        embedded = self.embedding(x_seq)
        lstm_out, _ = self.lstm(embedded)
        
        # Apply attention to the LSTM output
        context_vector, _ = self.attention(lstm_out)
        
        # Concatenate the sequence context vector with the static features
        combined_vector = torch.cat((context_vector, x_feat), dim=1)
        
        # Normalize the combined vector
        normalized_vector = self.layer_norm(combined_vector)
        
        # Pass through final MLP for decision
        output = self.mlp(normalized_vector)
        return output

class HybridDataset(Dataset):
    def __init__(self, sequences, features, labels):
        self.sequences = sequences
        self.features = features
        self.labels = labels
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, idx):
        tokenized_seq = [item_to_idx.get(item, 0) for item in self.sequences[idx]]
        return {
            'sequence': torch.tensor(tokenized_seq, dtype=torch.long),
            'features': torch.tensor(self.features[idx], dtype=torch.float),
            'label': torch.tensor(self.labels[idx], dtype=torch.float)
        }

def pad_collate_fn_hybrid(batch):
    sequences = [item['sequence'] for item in batch]
    features = [item['features'] for item in batch]
    labels = [item['label'] for item in batch]
    
    padded_sequences = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    
    return padded_sequences, torch.stack(features), torch.stack(labels)

# =====================================================================================
#  4. MAIN LOGIC
# =====================================================================================

# --- DATA LOADING AND PREP ---
try:
    df = pd.read_csv(INPUT_FILENAME)
    df.dropna(inplace=True)
    df['history_sequence'] = df['history_sequence'].apply(lambda x: eval(x))
    print(f"✅ Successfully loaded {INPUT_FILENAME} with {len(df)} samples.")
except FileNotFoundError:
    print(f"❌ Error: {INPUT_FILENAME} not found. Please run the data generation script first.")
    exit()

all_items = set()
df['history_sequence'].apply(lambda seq: all_items.update(seq))
item_to_idx = {item: i + 1 for i, item in enumerate(all_items)}
VOCAB_SIZE = len(all_items) + 1

# --- SPLIT DATA AND SCALE FEATURES ---
FEATURES_TO_USE = ['context_length', 'total_interactions', 'item_popularity', 'interaction_volatility', 'session_recency_bias', 'global_conformity', 'bpr_performance_score']
LABEL_TO_USE = 'hybrid_label'

X_seq = df['history_sequence'].tolist()
X_feat = df[FEATURES_TO_USE].values
y = df[LABEL_TO_USE].tolist()

X_seq_train, X_seq_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
    X_seq, X_feat, y, test_size=0.25, random_state=SEED, stratify=y
)

# IMPORTANT: Scale the static features after splitting to prevent data leakage
scaler = StandardScaler()
X_feat_train = scaler.fit_transform(X_feat_train)
X_feat_test = scaler.transform(X_feat_test)

# --- CREATE DATASETS AND DATALOADERS ---
train_dataset = HybridDataset(X_seq_train, X_feat_train, y_train)
test_dataset = HybridDataset(X_seq_test, X_feat_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=pad_collate_fn_hybrid)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn_hybrid)

# --- MODEL INITIALIZATION AND TRAINING ---
router = HybridRouter(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    lstm_hidden_dim=LSTM_HIDDEN_DIM,
    num_lstm_layers=NUM_LSTM_LAYERS,
    num_features=NUM_FEATURES
)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(router.parameters(), lr=LEARNING_RATE)

print(f"\nTraining Hybrid router for {EPOCHS} epochs...")
for epoch in range(EPOCHS):
    router.train()
    total_loss = 0
    for sequences, features, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        optimizer.zero_grad()
        outputs = router(sequences, features).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# --- EVALUATION ---
print("\n✅ Hybrid Router has been trained!")
router.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for sequences, features, labels in test_loader:
        outputs = router(sequences, features).squeeze()
        preds = (outputs > 0.5).int()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

print(f"\nRouter Accuracy on the test set: {accuracy_score(all_labels, all_preds):.2%}")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Route to BPR (0)', 'Route to T5 (1)']))

record_router_metrics(DATASET_NAME, 'Hybrid', 'hybrid', SEED, all_labels, all_preds)

# --- SAVING MODELS ---
model_filename = f'artifacts/routers/router_model_hybrid_{dataset_lower}{SEED_SUFFIX}.pth'
vocab_filename = f'artifacts/routers/router_vocab_hybrid_{dataset_lower}{SEED_SUFFIX}.joblib'
scaler_filename = f'artifacts/routers/router_scaler_hybrid_{dataset_lower}{SEED_SUFFIX}.joblib'

torch.save(router.state_dict(), model_filename)
joblib.dump(item_to_idx, vocab_filename)
joblib.dump(scaler, scaler_filename) # Also save the scaler!
print(f"\n✅ Final Hybrid router model saved to '{model_filename}'")
print(f"✅ Vocabulary saved to '{vocab_filename}'")
print(f"✅ Feature scaler saved to '{scaler_filename}'")

