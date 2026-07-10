# build_router_data_hybrid.py (with Caching & ROI Threshold)

import os
import time
import math
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from transformers import T5Tokenizer, T5Config
from scipy.sparse import csr_matrix
from implicit.bpr import BayesianPersonalizedRanking
from collections import defaultdict

# --- Add paths and import necessary modules ---
import sys
sys.path.append('./src/src_t5')
from model.P5_T5 import P5_T5
from utils import evaluate
from utils.generation_trie import Trie, prefix_allowed_tokens_fn
from utils.utils import ReadLineFromFile
from utils.indexing import construct_user_sequence_dict

# =====================================================================================
#  1. SETUP ARGUMENT PARSER & CONFIGURATION
# =====================================================================================
parser = argparse.ArgumentParser(description='Generate training data for the Hybrid Router with caching.')
parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., ML1M)')
parser.add_argument('--t5_model_file', type=str, required=True, help='The filename of the fine-tuned T5 model .pt file')
# --- NEW: Argument to control the ROI Threshold ---
parser.add_argument('--roi_threshold', type=float, default=0.1, help='The minimum NDCG gain required to label a request for T5.')
args = parser.parse_args()

# --- Configuration ---
dataset_name = args.dataset
dataset_lower = args.dataset.lower()
ROI_THRESHOLD = args.roi_threshold

# --- File Paths ---
REINDEXED_SEQUENCE_PATH = f'data/{dataset_name}/user_sequence_sequential_indexing_original.txt'
BPR_MODEL_DIR = f'artifacts/bpr_models/bpr_model_{dataset_lower}'
T5_MODEL_PATH = f'model/{dataset_name}/{args.t5_model_file}'
PERFORMANCE_CACHE_FILENAME = f'artifacts/router_data/performance_cache_{dataset_lower}.csv' # <<< NEW CACHE FILE
OUTPUT_FILENAME = f'artifacts/router_data/router_training_data_hybrid_{dataset_lower}.csv'

print(f"--- Starting Data Generation for Hybrid Router: {dataset_name} ---")
print(f"Using ROI Threshold: {ROI_THRESHOLD}")

# --- Model Constants ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_LABELING = 80 # Using K=80 for generating the best possible labels
WINDOW_SIZE = 5
HISTORY_WINDOW_SIZE = 40
# =====================================================================================

# (Model and Feature Loading phases remain unchanged)
# ... [PHASE 1, 2, 3, 4 code remains here] ...
print("\nPHASE 1: Loading dataset...")
try:
    reindexed_user_sequence = ReadLineFromFile(REINDEXED_SEQUENCE_PATH)
except FileNotFoundError:
    print(f"❌ ERROR: Sequence file not found at {REINDEXED_SEQUENCE_PATH}.")
    exit()
reindexed_user_seq_dict = construct_user_sequence_dict(reindexed_user_sequence)

print("\nPHASE 2 & 3: Loading models and calculating static features...")
# This part is relatively fast, so it can run every time.
# --- Load BPR Model ---
try:
    bpr_item_factors = np.load(os.path.join(BPR_MODEL_DIR, 'model_factors.npy'))
    bpr_user_factors = np.load(os.path.join(BPR_MODEL_DIR, 'user_factors.npy'))
    bpr_user_map = np.load(os.path.join(BPR_MODEL_DIR, 'user_map.npy'), allow_pickle=True).item()
    bpr_item_map = np.load(os.path.join(BPR_MODEL_DIR, 'item_map.npy'), allow_pickle=True).item()
    bpr_idx_to_itemid = {v: k for k, v in bpr_item_map.items()}
    bpr_model = BayesianPersonalizedRanking(factors=bpr_item_factors.shape[1])
    bpr_model.item_factors = bpr_item_factors
    bpr_model.user_factors = bpr_user_factors
    bpr_model.fit(csr_matrix(([1], ([0], [0])), shape=(1, 1)), show_progress=False)
except FileNotFoundError as e:
    print(f"❌ ERROR: BPR model file not found. {e}")
    exit()

# --- Feature Calculation ---
user_features = {}
item_popularity = defaultdict(int)
all_item_ids = set()
global_transition_map = defaultdict(lambda: defaultdict(int))
training_sequences = []

for user_id, item_sequence in reindexed_user_seq_dict.items():
    for item_id in item_sequence:
        item_popularity[item_id] += 1
        all_item_ids.add(item_id)
    if len(item_sequence) >= 3:
        training_sequences.append(item_sequence[:-2])

for seq in training_sequences:
    for i in range(len(seq)):
        current_item = seq[i]
        window = seq[i+1 : i+1+WINDOW_SIZE]
        for next_item in window:
            global_transition_map[current_item][next_item] += 1

# Pre-calculate BPR matrix for feature generation
feature_gen_user_col, feature_gen_item_col = [], []
for user_id, sequence in reindexed_user_seq_dict.items():
    if user_id in bpr_user_map and len(sequence) > 2:
        for item_id in sequence[:-2]:
            if item_id in bpr_item_map:
                feature_gen_user_col.append(bpr_user_map[user_id])
                feature_gen_item_col.append(bpr_item_map[item_id])
bpr_feature_gen_matrix = csr_matrix((np.ones(len(feature_gen_user_col)), (feature_gen_user_col, feature_gen_item_col)), shape=(len(bpr_user_map), len(bpr_item_map)))

print("Calculating static user features...")
for user_id, item_sequence in tqdm(reindexed_user_seq_dict.items()):
    # ... [The entire user_features calculation loop remains exactly the same] ...
    total_user_interactions = len(item_sequence)
    user_features[user_id] = {'total_interactions': total_user_interactions}
    if total_user_interactions > 0:
        sum_of_global_counts = sum([item_popularity.get(i, 0) for i in item_sequence])
        user_features[user_id]['item_popularity'] = sum_of_global_counts / total_user_interactions
    else:
        user_features[user_id]['item_popularity'] = 0
    full_history_popularities = [item_popularity.get(i, 0) for i in item_sequence]
    user_features[user_id]['interaction_volatility'] = np.std(full_history_popularities) if len(full_history_popularities) > 1 else 0
    user_train_seq = item_sequence[:-2]
    if len(user_train_seq) > 1:
        hits, num_transitions = 0, len(user_train_seq) - 1
        for i in range(num_transitions):
            current_item, actual_next = user_train_seq[i], user_train_seq[i+1]
            if current_item in global_transition_map and global_transition_map[current_item]:
                predicted_next = max(global_transition_map[current_item], key=global_transition_map[current_item].get)
                if actual_next == predicted_next: hits += 1
        user_features[user_id]['global_conformity'] = hits / num_transitions
    else:
        user_features[user_id]['global_conformity'] = 0.0
    bpr_perf_score = 0.0
    if user_id in bpr_user_map and len(item_sequence) >= 3:
        ground_truth_for_feature = item_sequence[-2]
        rec_indices, _ = bpr_model.recommend(bpr_user_map[user_id], bpr_feature_gen_matrix[bpr_user_map[user_id]], N=K_LABELING)
        bpr_recs = [bpr_idx_to_itemid.get(idx) for idx in rec_indices]
        try:
            rank = bpr_recs.index(ground_truth_for_feature) + 1
            bpr_perf_score = 1 / math.log2(rank + 1)
        except (ValueError, KeyError): pass
    user_features[user_id]['bpr_performance_score'] = bpr_perf_score

user_features_df = pd.DataFrame.from_dict(user_features, orient='index').reset_index().rename(columns={'index': 'user_id'})
user_features_df['user_id'] = user_features_df['user_id'].astype(str)

print("✅ Static features calculated.")


# =====================================================================================
#  PHASE 4: GENERATE OR LOAD PERFORMANCE DATA (<<< NEW CACHING LOGIC)
# =====================================================================================

if os.path.exists(PERFORMANCE_CACHE_FILENAME):
    print(f"\n✅ Cache file found! Loading pre-computed performance data from '{PERFORMANCE_CACHE_FILENAME}'...")
    performance_df = pd.read_csv(PERFORMANCE_CACHE_FILENAME)
    performance_df['user_id'] = performance_df['user_id'].astype(str)

else:
    print(f"\n⏳ Cache file not found. Generating performance data (this will take a while)...")
    # --- Load T5 Model (only if needed) ---
    try:
        t5_tokenizer = T5Tokenizer.from_pretrained('t5-small', model_max_length=512)
        config = T5Config.from_pretrained('t5-small')
        config.vocab_size = 32100
        t5_model = P5_T5(config)
        t5_model.load_state_dict(torch.load(T5_MODEL_PATH, map_location=DEVICE))
        t5_model.to(DEVICE)
        t5_model.eval()
    except FileNotFoundError as e:
        print(f"❌ ERROR: T5 model file not found. {e}")
        exit()
    print("✅ T5 model loaded.")

    # Prepare data for performance calculation
    test_data = {}
    for user_id, item_sequence in reindexed_user_seq_dict.items():
        if len(item_sequence) >= 3:
            history, ground_truth = item_sequence[:-2], item_sequence[-2]
            test_data[user_id] = {'history': history, 'ground_truth': ground_truth}

    user_col, item_col = [], []
    for user_id, data in test_data.items():
        if user_id in bpr_user_map:
            for item_id in data['history']:
                if item_id in bpr_item_map:
                    user_col.append(bpr_user_map[user_id])
                    item_col.append(bpr_item_map[item_id])
    bpr_train_user_item_matrix = csr_matrix((np.ones(len(user_col)), (user_col, item_col)), shape=(len(bpr_user_map), len(bpr_item_map)))

    candidate_sequences = [[0] + t5_tokenizer.encode(f"{dataset_name} item_{item_id}") for item_id in all_item_ids]
    candidate_trie = Trie(candidate_sequences)
    prefix_function = prefix_allowed_tokens_fn(candidate_trie)

    performance_records = []
    for user_id, data in tqdm(test_data.items(), desc="Generating Performance Cache"):
        history, ground_truth_item = data['history'], data['ground_truth']
        
        # --- BPR Performance ---
        ndcg_bpr, hr_bpr = 0.0, 0.0
        if user_id in bpr_user_map:
            recommended_indices, _ = bpr_model.recommend(bpr_user_map[user_id], bpr_train_user_item_matrix[bpr_user_map[user_id]], N=K_LABELING)
            bpr_recs = [bpr_idx_to_itemid.get(idx) for idx in recommended_indices]
            try:
                rank = bpr_recs.index(ground_truth_item) + 1
                ndcg_bpr = 1 / math.log2(rank + 1)
                hr_bpr = 1.0
            except (ValueError, KeyError): pass

        # --- T5 Performance ---
        t5_history = history[-HISTORY_WINDOW_SIZE:]
        formatted_history = [f"item_{item_id}" for item_id in t5_history]
        history_string = ' , '.join(formatted_history)
        prompt_template = "Considering {dataset} user_{user_id} has interacted with {dataset} items {history} . What is the next recommendation for the user ?"
        input_text = prompt_template.format(dataset=dataset_name, user_id=user_id, history=history_string)
        input_ids = t5_tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True).input_ids.to(DEVICE)
        
        with torch.no_grad():
            prediction_output = t5_model.generate(input_ids=input_ids, max_length=50, num_beams=K_LABELING, num_return_sequences=K_LABELING, output_scores=True, return_dict_in_generate=True, prefix_allowed_tokens_fn=prefix_function)
        
        generated_sents = t5_tokenizer.batch_decode(prediction_output.sequences, skip_special_tokens=True)
        gold_standard_output = f"{dataset_name} item_{ground_truth_item}"
        rel_vector = evaluate.rel_results(generated_sents, [gold_standard_output], prediction_output.sequences_scores, k=K_LABELING)
        ndcg_t5 = evaluate.ndcg_at_k(rel_vector, k=K_LABELING)
        hr_t5 = evaluate.hit_at_k(rel_vector, k=K_LABELING)

        performance_records.append({
            'user_id': user_id,
            'history_sequence': t5_history, # We need the sequence for the LSTM
            'ndcg_bpr': ndcg_bpr, 'hr_bpr': hr_bpr,
            'ndcg_t5': ndcg_t5, 'hr_t5': hr_t5
        })

    performance_df = pd.DataFrame(performance_records)
    performance_df.to_csv(PERFORMANCE_CACHE_FILENAME, index=False)
    print(f"\n✅ Performance data generated and saved to cache file '{PERFORMANCE_CACHE_FILENAME}'.")

# =====================================================================================
#  PHASE 5: APPLY LABELING STRATEGY AND MERGE DATA
# =====================================================================================
print(f"\nPHASE 5: Applying ROI Threshold labeling (Threshold = {ROI_THRESHOLD})...")

# --- NEW "ROI Thresholder" Logic ---
performance_df['hybrid_label'] = ((performance_df['ndcg_t5'] - performance_df['ndcg_bpr']) > ROI_THRESHOLD).astype(int)

# Merge features with performance and label data
final_df = pd.merge(user_features_df, performance_df, on='user_id', how='inner')

# Add context_length as the length of the history_sequence
final_df['context_length'] = final_df['history_sequence'].apply(len)
# Add session_recency_bias
def calculate_recency_bias(row):
    full_sequence = reindexed_user_seq_dict.get(row['user_id'], [])
    t5_history = row['history_sequence']
    recency_bias = 0.0
    if len(full_sequence) > len(t5_history):
        recent_popularities = [item_popularity.get(i, 0) for i in t5_history]
        avg_pop_recent = np.mean(recent_popularities) if recent_popularities else 0
        old_history = full_sequence[:-len(t5_history)]
        old_popularities = [item_popularity.get(i, 0) for i in old_history]
        avg_pop_old = np.mean(old_popularities) if old_popularities else 0
        recency_bias = avg_pop_recent - avg_pop_old
    return recency_bias

final_df['session_recency_bias'] = final_df.apply(calculate_recency_bias, axis=1)


# =====================================================================================
#  PHASE 6: SAVE FINAL TRAINING DATA
# =====================================================================================
# Select and reorder columns for the final training file
final_columns = [
    'user_id', 'history_sequence', 'context_length',
    'total_interactions', 'item_popularity', 'interaction_volatility',
    'global_conformity', 'bpr_performance_score', 'session_recency_bias',
    'ndcg_bpr', 'hr_bpr', 'ndcg_t5', 'hr_t5', 'hybrid_label'
]
final_df = final_df[final_columns]

final_df.to_csv(OUTPUT_FILENAME, index=False)
print(f"\nPHASE 6: Complete! Final training data saved to '{OUTPUT_FILENAME}'")

# --- Optional: Print stats for the final labeled data ---
label_dist = final_df['hybrid_label'].value_counts(normalize=True) * 100
print("\n--- Final Label Distribution ---")
print(f"Label 1 (Route to T5): {label_dist.get(1, 0):.2f}%")
print(f"Label 0 (Route to BPR): {label_dist.get(0, 0):.2f}%")
print("--------------------------------")

