# train_router.py (Looping Version for Single-Stage System)

import os, csv
import pandas as pd
import numpy as np
from tqdm import tqdm
import joblib
import argparse
import random

# --- Scikit-learn & XGBoost Imports ---
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

# --- PyTorch Imports for LSTM ---
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =====================================================================================
#  1. SETUP ARGUMENT PARSER
# =====================================================================================
parser = argparse.ArgumentParser(description='Train both CE and AS single-stage routers for a specific dataset.')
parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., Beauty, ML1M)')
parser.add_argument('--router_type', type=str, required=True, choices=['LSTM', 'XGBoost'], help='The architecture of the router to train.')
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
    path = 'artifacts/router_data/router_training_metrics.csv'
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
#  2. DYNAMICALLY SET CONFIGURATION
# =====================================================================================
DATASET_NAME = args.dataset
ROUTER_TYPE = args.router_type

DATASET_SUFFIX = f"_{DATASET_NAME.lower()}"
INPUT_FILENAME = f"artifacts/router_data/router_training_data_{DATASET_NAME.lower()}.csv"

# --- Define the list of strategies to loop through ---
LABEL_STRATEGIES = ['Cost-Effective', 'Accuracy-Seeking']

# --- Hyperparameters for LSTM ---
EMBEDDING_DIM = 64
LSTM_HIDDEN_DIM = 128
NUM_LSTM_LAYERS = 2
LEARNING_RATE = 0.001
EPOCHS = 10
BATCH_SIZE = 128
# =====================================================================================

# =====================================================================================
#  MAIN LOOP - Runs once for each labeling strategy
# =====================================================================================
for strategy in LABEL_STRATEGIES:
    
    # --- Automatically set paths and labels for the current loop iteration ---
    LABEL_TO_USE = 'label_cost_effective' if strategy == 'Cost-Effective' else 'label_accuracy_seeker'
    MODEL_SUFFIX = '_ce' if strategy == 'Cost-Effective' else '_as'

    print("\n" + "="*80)
    print(f"🚀 Starting Single-Stage Router Training for: {DATASET_NAME} ({ROUTER_TYPE}, {strategy}) 🚀")
    print("="*80)

    # --- DATA LOADING ---
    try:
        df = pd.read_csv(INPUT_FILENAME)
        df.dropna(inplace=True)
        if ROUTER_TYPE == 'LSTM':
            df['history_sequence'] = df['history_sequence'].apply(lambda x: eval(x))
        print(f"✅ Successfully loaded {INPUT_FILENAME} with {len(df)} samples.")
    except FileNotFoundError:
        print(f"❌ Error: {INPUT_FILENAME} not found. Please run build_router.py for this dataset first.")
        exit()

    # (The rest of the script is now inside the loop)
    # ... [LSTMRouter class, training logic, and saving logic] ...
    # =====================================================================================
    #  LSTM MODEL AND DATASET DEFINITION
    # =====================================================================================
    if ROUTER_TYPE == 'LSTM':
        all_items = set()
        df['history_sequence'].apply(lambda seq: all_items.update(seq))
        item_to_idx = {item: i + 1 for i, item in enumerate(all_items)}
        VOCAB_SIZE = len(all_items) + 1

        class SequenceDataset(Dataset):
            def __init__(self, sequences, labels):
                self.sequences = sequences
                self.labels = labels
            def __len__(self):
                return len(self.sequences)
            def __getitem__(self, idx):
                tokenized_seq = [item_to_idx.get(item, 0) for item in self.sequences[idx]]
                return {'sequence': torch.tensor(tokenized_seq, dtype=torch.long), 'label': torch.tensor(self.labels[idx], dtype=torch.float)}

        class LSTMRouter(nn.Module):
            def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers):
                super(LSTMRouter, self).__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
                # A Bidirectional LSTM layer
                self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True)
        
                # A Dropout layer
                self.dropout = nn.Dropout(0.3)
        
                # The final layer's input must be hidden_dim * 2 to account for both directions
                self.fc = nn.Linear(hidden_dim * 2, 1)
        
                self.sigmoid = nn.Sigmoid()

            def forward(self, x):
                embedded = self.embedding(x)
        
                # The 'hidden' variable contains the final hidden states from all layers and directions
                lstm_out, (hidden, _) = self.lstm(embedded)
        
                # Concatenate the final hidden state from the forward pass (hidden[-2])
                # and the backward pass (hidden[-1]) of the last layer.
                final_hidden_state = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        
                # Apply dropout to the concatenated hidden state before the final layer
                dropped_out = self.dropout(final_hidden_state)
        
                out = self.fc(dropped_out)
                return self.sigmoid(out)

        def pad_collate_fn(batch):
            sequences = [item['sequence'] for item in batch]
            labels = [item['label'] for item in batch]
            padded_sequences = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
            return padded_sequences, torch.stack(labels)

    # =====================================================================================
    #  MAIN LOGIC
    # =====================================================================================
    if ROUTER_TYPE == 'XGBoost':
        FEATURES_TO_USE = ['context_length', 'total_interactions', 'item_popularity', 'interaction_volatility', 'session_recency_bias', 'global_conformity', 'bpr_performance_score']
        X = df[FEATURES_TO_USE]
        y = df[LABEL_TO_USE]
        
        scale_pos_weight = (y == 0).sum() / (y == 1).sum() if (y == 1).sum() > 0 else 1
        print(f"\nCalculated 'scale_pos_weight' for imbalance: {scale_pos_weight:.2f}")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
        
        router = XGBClassifier(random_state=SEED, scale_pos_weight=scale_pos_weight, use_label_encoder=False, eval_metric='logloss')
        router.fit(X_train, y_train)
        print("\n✅ XGBoost Router has been trained!")
        
        y_pred = router.predict(X_test)
        print(f"\nRouter Accuracy on the test set: {accuracy_score(y_test, y_pred):.2%}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Route to BPR (0)', 'Route to T5 (1)']))

        record_router_metrics(DATASET_NAME, 'XGBoost', MODEL_SUFFIX.lstrip('_'), SEED, y_test, y_pred)
        
        # Save with dynamic filename
        model_filename = f'artifacts/routers/router_model_xgboost{MODEL_SUFFIX}{DATASET_SUFFIX}{SEED_SUFFIX}.joblib'
        joblib.dump(router, model_filename)
        print(f"\n✅ Final XGBoost router model saved to '{model_filename}'")

    elif ROUTER_TYPE == 'LSTM':
        X = df['history_sequence'].tolist()
        y = df[LABEL_TO_USE].tolist()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
        
        train_dataset = SequenceDataset(X_train, y_train)
        test_dataset = SequenceDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=pad_collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=pad_collate_fn)

        router = LSTMRouter(vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM, hidden_dim=LSTM_HIDDEN_DIM, num_layers=NUM_LSTM_LAYERS)
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(router.parameters(), lr=LEARNING_RATE)

        print(f"\nTraining LSTM router for {EPOCHS} epochs...")
        for epoch in range(EPOCHS):
            router.train()
            total_loss = 0
            for sequences, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
                optimizer.zero_grad()
                outputs = router(sequences).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
        
        print("\n✅ LSTM Router has been trained!")
        router.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for sequences, labels in test_loader:
                outputs = router(sequences).squeeze()
                preds = (outputs > 0.5).int()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.tolist())

        print(f"\nRouter Accuracy on the test set: {accuracy_score(all_labels, all_preds):.2%}")
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=['Route to BPR (0)', 'Route to T5 (1)']))

        record_router_metrics(DATASET_NAME, 'LSTM', MODEL_SUFFIX.lstrip('_'), SEED, all_labels, all_preds)
        
        # Save with dynamic filenames
        model_filename = f'artifacts/routers/router_model_lstm{MODEL_SUFFIX}{DATASET_SUFFIX}{SEED_SUFFIX}.pth'
        vocab_filename = f'artifacts/routers/router_vocab_lstm{MODEL_SUFFIX}{DATASET_SUFFIX}{SEED_SUFFIX}.joblib'
        torch.save(router.state_dict(), model_filename)
        joblib.dump(item_to_idx, vocab_filename)
        print(f"\n✅ Final LSTM router model saved to '{model_filename}' and vocab to '{vocab_filename}'")