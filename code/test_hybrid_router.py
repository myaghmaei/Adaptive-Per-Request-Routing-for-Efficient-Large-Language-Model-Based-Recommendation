# test_hybrid_router.py (Corrected Filename Logic)

import os
import time
import math
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5Tokenizer, T5Config
from scipy.sparse import csr_matrix
from implicit.bpr import BayesianPersonalizedRanking
import joblib
from sklearn.preprocessing import StandardScaler


# --- Add paths and import necessary modules ---
import sys
sys.path.append('./src/src_t5')
from model.P5_T5 import P5_T5
from utils import evaluate
from utils.generation_trie import Trie, prefix_allowed_tokens_fn
from utils.utils import ReadLineFromFile
from utils.indexing import construct_user_sequence_dict

# =====================================================================================
#  1. SETUP ARGUMENT PARSER
# =====================================================================================
parser = argparse.ArgumentParser(description='Test the Hybrid (LSTM + Features) Router system.')
parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., ML1M)')
parser.add_argument('--t5_model_file', type=str, required=True, help='The filename of the fine-tuned T5 model .pt file')
args = parser.parse_args()

# =====================================================================================
#  2. MODEL AND CONFIGURATION
# =====================================================================================
# (Copy the HybridRouter and Attention class definitions here)
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)
    def forward(self, lstm_output):
        attn_weights = F.softmax(self.attn(lstm_output), dim=1)
        context_vector = torch.sum(attn_weights * lstm_output, dim=1)
        return context_vector, attn_weights

class HybridRouter(nn.Module):
    def __init__(self, vocab_size, embedding_dim, lstm_hidden_dim, num_lstm_layers, num_features):
        super(HybridRouter, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, lstm_hidden_dim, num_layers=num_lstm_layers, batch_first=True, bidirectional=True)
        self.attention = Attention(lstm_hidden_dim * 2)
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
        embedded = self.embedding(x_seq)
        lstm_out, _ = self.lstm(embedded)
        context_vector, _ = self.attention(lstm_out)
        combined_vector = torch.cat((context_vector, x_feat), dim=1)
        normalized_vector = self.layer_norm(combined_vector)
        output = self.mlp(normalized_vector)
        return output

# --- DYNAMIC PATHS AND CONSTANTS ---
dataset_name = args.dataset
dataset_lower = args.dataset.lower()

ROUTER_MODEL_PATH = f'artifacts/routers/router_model_hybrid_{dataset_lower}.pth'
ROUTER_VOCAB_PATH = f'artifacts/routers/router_vocab_hybrid_{dataset_lower}.joblib'
ROUTER_SCALER_PATH = f'artifacts/routers/router_scaler_hybrid_{dataset_lower}.joblib'

BPR_MODEL_DIR = f'artifacts/bpr_models/bpr_model_{dataset_lower}'
T5_MODEL_PATH = f'model/{dataset_name}/{args.t5_model_file}'
REINDEXED_SEQUENCE_PATH = f'data/{dataset_name}/user_sequence_sequential_indexing_original.txt'

# --- FIX: Correctly construct the input filename ---
FEATURES_INPUT_PATH = f'artifacts/router_data/router_training_data_hybrid_{dataset_lower}.csv'
# ---------------------------------------------------


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 10
HISTORY_WINDOW_SIZE = 40
NUM_FEATURES = 7
FEATURES_TO_USE = ['context_length', 'total_interactions', 'item_popularity', 'interaction_volatility', 'session_recency_bias', 'global_conformity', 'bpr_performance_score']

# =====================================================================================
#  3. LOAD ALL MODELS AND DATA
# =====================================================================================
print("\nPHASE 1: Loading all models...")
try:
    # --- Load Hybrid Router ---
    item_to_idx = joblib.load(ROUTER_VOCAB_PATH)
    scaler = joblib.load(ROUTER_SCALER_PATH)
    VOCAB_SIZE = len(item_to_idx) + 1
    router = HybridRouter(vocab_size=VOCAB_SIZE, embedding_dim=64, lstm_hidden_dim=128, num_lstm_layers=2, num_features=NUM_FEATURES)
    router.load_state_dict(torch.load(ROUTER_MODEL_PATH, map_location=DEVICE))
    router.to(DEVICE)
    router.eval()
    print("✅ Hybrid Router model, vocab, and scaler loaded.")

    # (Load BPR, T5, and other data dependencies)
    # ...
    bpr_item_factors = np.load(os.path.join(BPR_MODEL_DIR, 'model_factors.npy'))
    bpr_user_factors = np.load(os.path.join(BPR_MODEL_DIR, 'user_factors.npy'))
    bpr_user_map = np.load(os.path.join(BPR_MODEL_DIR, 'user_map.npy'), allow_pickle=True).item()
    bpr_item_map = np.load(os.path.join(BPR_MODEL_DIR, 'item_map.npy'), allow_pickle=True).item()
    bpr_idx_to_itemid = {v: k for k, v in bpr_item_map.items()}
    bpr_model = BayesianPersonalizedRanking(factors=bpr_item_factors.shape[1])
    bpr_model.item_factors = bpr_item_factors
    bpr_model.user_factors = bpr_user_factors
    bpr_model.fit(csr_matrix(([1], ([0], [0])), shape=(1, 1)), show_progress=False)

    t5_tokenizer = T5Tokenizer.from_pretrained('t5-small', model_max_length=512)
    config = T5Config.from_pretrained('t5-small')
    config.vocab_size = 32100
    t5_model = P5_T5(config)
    t5_model.load_state_dict(torch.load(T5_MODEL_PATH, map_location=DEVICE))
    t5_model.to(DEVICE)
    t5_model.eval()
    print("✅ BPR and T5 models loaded.")
    
    features_df = pd.read_csv(FEATURES_INPUT_PATH)
    features_df['user_id'] = features_df['user_id'].astype(str)
    reindexed_user_sequence = ReadLineFromFile(REINDEXED_SEQUENCE_PATH)
    reindexed_user_seq_dict = construct_user_sequence_dict(reindexed_user_sequence)

except FileNotFoundError as e:
    print(f"❌ ERROR: A required file was not found. Please ensure all models are trained.")
    print(f"Missing file detail: {e}")
    exit()

# (Prepare test data and dependencies)
# ...
test_data = {}
for user_id, item_sequence in reindexed_user_seq_dict.items():
    if len(item_sequence) >= 2:
        history, ground_truth = item_sequence[:-1], item_sequence[-1]
        test_data[user_id] = {'history': history, 'ground_truth': ground_truth}

user_col, item_col = [], []
for user_id, data in test_data.items():
    if user_id in bpr_user_map:
        for item_id in data['history']:
            if item_id in bpr_item_map:
                user_col.append(bpr_user_map[user_id])
                item_col.append(bpr_item_map[item_id])
bpr_final_test_matrix = csr_matrix((np.ones(len(user_col)), (user_col, item_col)), shape=(len(bpr_user_map), len(bpr_item_map)))

all_item_ids = set(item for seq in reindexed_user_seq_dict.values() for item in seq)
candidate_sequences = [[0] + t5_tokenizer.encode(f"{dataset_name} item_{item_id}") for item_id in all_item_ids]
candidate_trie = Trie(candidate_sequences)
prefix_function = prefix_allowed_tokens_fn(candidate_trie)
print("✅ All data and dependencies ready.")

# =====================================================================================
#  4. EVALUATION LOOP
# =====================================================================================
print(f"\nPHASE 2: Evaluating the Hybrid router system...")
system_results = []
for user_id, data in tqdm(test_data.items()):
    history, ground_truth = data['history'], data['ground_truth']
    
    user_features_row = features_df[features_df['user_id'] == user_id]
    if user_features_row.empty:
        continue
        
    # --- GET INPUTS FOR HYBRID ROUTER ---
    # 1. Sequence Input
    t5_history = history[-HISTORY_WINDOW_SIZE:]
    tokenized_seq = [item_to_idx.get(item, 0) for item in t5_history]
    sequence_tensor = torch.tensor(tokenized_seq, dtype=torch.long).unsqueeze(0).to(DEVICE)

    # 2. Features Input (Must be scaled with the saved scaler)
    features_raw = user_features_row[FEATURES_TO_USE].values
    features_scaled = scaler.transform(features_raw)
    features_tensor = torch.tensor(features_scaled, dtype=torch.float).to(DEVICE)

    # --- MAKE ROUTING DECISION ---
    with torch.no_grad():
        probability = router(sequence_tensor, features_tensor).item()
    route = 1 if probability > 0.5 else 0
    
    # (The rest of the evaluation logic is the same)
    # ...
    ndcg, latency, hit = 0.0, 0.0, 0.0
    if route == 1: # T5
        # ... (T5 logic unchanged)
        formatted_history = [f"item_{item_id}" for item_id in t5_history]
        history_string = ' , '.join(formatted_history)
        prompt_template = "Considering {dataset} user_{user_id} has interacted with {dataset} items {history} . What is the next recommendation for the user ?"
        input_text = prompt_template.format(dataset=dataset_name, user_id=user_id, history=history_string)
        input_ids = t5_tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).input_ids.to(DEVICE)
        start_time = time.time()
        with torch.no_grad():
            prediction_output = t5_model.generate(input_ids=input_ids, max_length=50, num_beams=K, num_return_sequences=K, output_scores=True, return_dict_in_generate=True, prefix_allowed_tokens_fn=prefix_function)
        latency = (time.time() - start_time) * 1000
        generated_sents = t5_tokenizer.batch_decode(prediction_output.sequences, skip_special_tokens=True)
        gold_standard_output = f"{dataset_name} item_{ground_truth}"
        rel_vector = evaluate.rel_results(generated_sents, [gold_standard_output], prediction_output.sequences_scores, k=K)
        ndcg = evaluate.ndcg_at_k(rel_vector, k=K)
        hit = evaluate.hit_at_k(rel_vector, k=K)
    else: # BPR
        # ... (BPR logic unchanged)
        if user_id in bpr_user_map:
            start_time = time.time()
            recommended_indices, _ = bpr_model.recommend(bpr_user_map[user_id], bpr_final_test_matrix[bpr_user_map[user_id]], N=K)
            latency = (time.time() - start_time) * 1000
            bpr_recs = [bpr_idx_to_itemid.get(idx) for idx in recommended_indices]
            try:
                rank = bpr_recs.index(ground_truth) + 1
                ndcg = 1 / math.log2(rank + 1)
                hit = 1.0
            except (ValueError, KeyError): pass
            
    system_results.append({'routed_to': 'T5' if route == 1 else 'BPR', 'ndcg': ndcg, 'hit': hit, 'latency': latency})

# =====================================================================================
#  5. REPORT FINAL RESULTS
# =====================================================================================
results_df = pd.DataFrame(system_results)
avg_system_ndcg = results_df['ndcg'].mean()
avg_system_hr = results_df['hit'].mean()
avg_system_latency = results_df['latency'].mean()
routing_distribution = results_df['routed_to'].value_counts(normalize=True) * 100

print("\n" + "-"*50)
print(f"🚀 HYBRID ROUTER PERFORMANCE REPORT ({dataset_name}) 🚀")
print("-"*50)
print(f"  - Average System NDCG@10: {avg_system_ndcg:.4f}")
print(f"  - Average System Latency: {avg_system_latency:.2f} ms")
print(f"  - Average System HR@10:   {avg_system_hr:.4f}")
print("\n--- Routing Distribution ---")
print(f"  - Requests routed to T5:  {routing_distribution.get('T5', 0):.2f}%")
print(f"  - Requests routed to BPR: {routing_distribution.get('BPR', 0):.2f}%")
print("="*50)

