# test_hybrid.py (Flexible Looping Version for Single-Stage System)

import os
import time
import math
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from transformers import T5Tokenizer, T5Config
from scipy.sparse import csr_matrix
from implicit.bpr import BayesianPersonalizedRanking
import joblib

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
parser = argparse.ArgumentParser(description='Test a single-stage hybrid system for a specific dataset.')
parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., Beauty, ML1M)')
parser.add_argument('--t5_model_file', type=str, required=True, help='The filename of the fine-tuned T5 model .pt file')
parser.add_argument('--config', type=str, required=True, 
                    choices=['lstm_ce', 'lstm_as', 'xgboost_ce', 'xgboost_as', 'all'],
                    help='The specific router configuration to test, or "all" to test all four.')
args = parser.parse_args()

# =====================================================================================
#  LSTMRouter Class Definition (Shared by all tests)
# =====================================================================================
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

# =====================================================================================
#  MAIN LOOP
# =====================================================================================

# --- Define Global Constants ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K=10
# -----------------------------

# --- Define configurations to loop through ---
if args.config == 'all':
    configs_to_test = ['lstm_ce', 'lstm_as', 'xgboost_ce', 'xgboost_as']
else:
    configs_to_test = [args.config]

for config_name in configs_to_test:
    # --- Parse the configuration ---
    router_type_str, strategy_str = config_name.split('_')
    ROUTER_TYPE = 'LSTM' if router_type_str == 'lstm' else 'XGBoost'
    LABEL_STRATEGY = 'Cost-Effective' if strategy_str == 'ce' else 'Accuracy-Seeking'

    # --- Dynamically set paths for the current configuration ---
    dataset_name = args.dataset
    dataset_lower = args.dataset.lower()
    MODEL_SUFFIX = '_ce' if LABEL_STRATEGY == 'Cost-Effective' else '_as'
    DATASET_SUFFIX = f"_{dataset_lower}"
    
    if ROUTER_TYPE == 'XGBoost':
        ROUTER_MODEL_PATH = f'artifacts/routers/router_model_xgboost{MODEL_SUFFIX}{DATASET_SUFFIX}.joblib'
    else: # LSTM
        ROUTER_MODEL_PATH = f'artifacts/routers/router_model_lstm{MODEL_SUFFIX}{DATASET_SUFFIX}.pth'
        ROUTER_VOCAB_PATH = f'artifacts/routers/router_vocab_lstm{MODEL_SUFFIX}{DATASET_SUFFIX}.joblib'

    BPR_MODEL_DIR = f'artifacts/bpr_models/bpr_model_{dataset_lower}'
    T5_MODEL_PATH = f'model/{dataset_name}/{args.t5_model_file}'
    REINDEXED_SEQUENCE_PATH = f'data/{dataset_name}/user_sequence_sequential_indexing_original.txt'
    
    print("\n" + "="*80)
    print(f"🚀 Starting Test for Config: {dataset_name} ({ROUTER_TYPE}, {LABEL_STRATEGY}) 🚀")
    print("="*80)

    # --- Load all models and data for the current configuration ---
    try:
        # (Model and data loading logic is now inside the loop)
        if ROUTER_TYPE == 'XGBoost':
            router = joblib.load(ROUTER_MODEL_PATH)
            # Load pre-calculated features for XGBoost
            features_df = pd.read_csv(f'artifacts/router_data/router_training_data_{dataset_lower}.csv')
            features_df['user_id'] = features_df['user_id'].astype(str)
            FEATURES_TO_USE = ['context_length', 'total_interactions', 'item_popularity', 'interaction_volatility', 'session_recency_bias', 'global_conformity', 'bpr_performance_score']
            print("✅ XGBoost Router model and features loaded.")
        else: # LSTM
            item_to_idx = joblib.load(ROUTER_VOCAB_PATH)
            VOCAB_SIZE = len(item_to_idx) + 1
            router = LSTMRouter(vocab_size=VOCAB_SIZE, embedding_dim=64, hidden_dim=128, num_layers=2)
            router.load_state_dict(torch.load(ROUTER_MODEL_PATH, map_location=DEVICE))
            router.to(DEVICE)
            router.eval()
            print("✅ LSTM Router model and vocabulary loaded.")

        # (Load BPR, T5, and other data dependencies)
        # ... [Identical loading code as your original script] ...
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
        
        reindexed_user_sequence = ReadLineFromFile(REINDEXED_SEQUENCE_PATH)
        reindexed_user_seq_dict = construct_user_sequence_dict(reindexed_user_sequence)
        all_item_ids = set(item for seq in reindexed_user_seq_dict.values() for item in seq)

        user_col, item_col = [], []
        for user_id, sequence in reindexed_user_seq_dict.items():
            if user_id in bpr_user_map and len(sequence) > 1:
                for item_id in sequence[:-1]:
                    if item_id in bpr_item_map:
                        user_col.append(bpr_user_map[user_id])
                        item_col.append(bpr_item_map[item_id])
        bpr_final_test_matrix = csr_matrix((np.ones(len(user_col)), (user_col, item_col)), shape=(len(bpr_user_map), len(bpr_item_map)))

        candidate_sequences = [[0] + t5_tokenizer.encode(f"{dataset_name} item_{item_id}") for item_id in all_item_ids]
        candidate_trie = Trie(candidate_sequences)
        prefix_function = prefix_allowed_tokens_fn(candidate_trie)
        print("✅ All data and models ready.")

    except FileNotFoundError as e:
        print(f"❌ ERROR: A required file was not found for this configuration. Please ensure all models are trained.")
        print(f"Missing file detail: {e}")
        continue # Skip to the next configuration in the loop

    # --- Evaluation Loop ---
    system_results = []
    for user_id, sequence in tqdm(reindexed_user_seq_dict.items(), desc=f"Evaluating {config_name}"):
        if len(sequence) < 2:
            continue
        history, ground_truth = sequence[:-1], sequence[-1]

        route = 0
        if ROUTER_TYPE == 'XGBoost':
            user_features = features_df[features_df['user_id'] == user_id]
            if not user_features.empty:
                features_for_prediction = user_features[FEATURES_TO_USE]
                route = router.predict(features_for_prediction)[0]
        else: # LSTM
            tokenized_seq = [item_to_idx.get(item, 0) for item in history]
            sequence_tensor = torch.tensor(tokenized_seq, dtype=torch.long).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probability = router(sequence_tensor).item()
            route = 1 if probability > 0.5 else 0
        
        # (The rest of the evaluation logic is the same)
        # ... [if/else for T5/BPR, record results] ...
        ndcg, latency, hit = 0.0, 0.0, 0.0
        
        if route == 1: # T5
            t5_history = history[-20:]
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

    # --- Report Results for the current configuration ---
    results_df = pd.DataFrame(system_results)
    avg_system_ndcg = results_df['ndcg'].mean()
    avg_system_hr = results_df['hit'].mean()
    avg_system_latency = results_df['latency'].mean()
    routing_distribution = results_df['routed_to'].value_counts(normalize=True) * 100

    print("\n" + "-"*50)
    print(f"🚀 SINGLE-STAGE HYBRID PERFORMANCE REPORT 🚀")
    print(f"  - Dataset: {dataset_name}")
    print(f"  - Router: {ROUTER_TYPE} ({LABEL_STRATEGY})")
    print("-"*50)
    print(f"  - Average System NDCG@10: {avg_system_ndcg:.4f}")
    print(f"  - Average System Latency: {avg_system_latency:.2f} ms")
    print(f"  - Average System HR@10:   {avg_system_hr:.4f}")
    print("\n--- Routing Distribution ---")
    print(f"  - Requests routed to T5:   {routing_distribution.get('T5', 0):.2f}%")
    print(f"  - Requests routed to BPR:  {routing_distribution.get('BPR', 0):.2f}%")
    print("="*80)

