import numpy as np
import pandas as pd
import time
from scipy.sparse import csr_matrix
from implicit.bpr import BayesianPersonalizedRanking
from tqdm import tqdm
import os
import math
import argparse # Added for command-line arguments

# =====================================================================================
#  1. SETUP ARGUMENT PARSER
# =====================================================================================
parser = argparse.ArgumentParser(description='Test a pre-trained BPR model for a specific dataset.')
parser.add_argument('--dataset', type=str, default='ML1M', help='The name of the dataset (e.g., ML1M, ML100K)')
args = parser.parse_args()

# =====================================================================================
#  2. DYNAMICALLY SET PATHS
# =====================================================================================
dataset_name = args.dataset
input_file = f'data/{dataset_name}/user_sequence_sequential_indexing_original.txt'
model_dir = f'artifacts/bpr_models/bpr_model_{dataset_name.lower()}' # e.g., bpr_model_ml100k

print(f"Starting BPR testing for dataset: {dataset_name}")
print(f"Model directory: {model_dir}")
print(f"Input file: {input_file}")

# =====================================================================================
#  3. Load Saved Model and Mappings
# =====================================================================================
print("\nLoading BPR model and mappings...")
try:
    item_factors = np.load(os.path.join(model_dir, 'model_factors.npy'))
    user_factors = np.load(os.path.join(model_dir, 'user_factors.npy'))
    user_map = np.load(os.path.join(model_dir, 'user_map.npy'), allow_pickle=True).item()
    item_map = np.load(os.path.join(model_dir, 'item_map.npy'), allow_pickle=True).item()
except FileNotFoundError:
    print(f"❌ ERROR: Model files not found in '{model_dir}'")
    print("Please make sure you have trained the BPR model for this dataset first.")
    exit()


# Recreate the inverse mapping from index to original item ID
idx_to_itemid = {v: k for k, v in item_map.items()}

# Re-initialize the model with the loaded factors
bpr_model = BayesianPersonalizedRanking(factors=item_factors.shape[1])
bpr_model.item_factors = item_factors
bpr_model.user_factors = user_factors

# =====================================================================================
#  4. Load Data and Create Test Set
# =====================================================================================
print("Loading data to create test set...")
user_col, item_col = [], []
test_data = {} # Key: user_id, Value: last_item_id

with open(input_file, 'r') as f:
    for line in f.readlines():
        parts = line.strip().split(' ')
        user_id = parts[0]
        item_sequence = parts[1:]

        if len(item_sequence) >= 2:
            # Add all but the last item to the training data for filtering
            for item_id in item_sequence[:-1]:
                user_col.append(user_id)
                item_col.append(item_id)
            # Hold out the last item as the ground truth
            test_data[user_id] = item_sequence[-1]

train_df = pd.DataFrame({'user_id': user_col, 'item_id': item_col})
train_df['user_idx'] = train_df['user_id'].map(user_map)
train_df['item_idx'] = train_df['item_id'].map(item_map)

train_df.dropna(inplace=True)
train_df['user_idx'] = train_df['user_idx'].astype(int)
train_df['item_idx'] = train_df['item_idx'].astype(int)

train_user_item_matrix = csr_matrix(
    (np.ones(len(train_df)), (train_df['user_idx'], train_df['item_idx'])),
    shape=(len(user_map), len(item_map))
)

# =====================================================================================
#  5. Evaluate the Model
# =====================================================================================
print(f"Evaluating model on {len(test_data)} test users...")
K = 10
hits = 0
total_ndcg = 0
total_latency = 0

for user_id, true_item_id in tqdm(test_data.items()):
    if user_id in user_map:
        user_idx = user_map[user_id]

        start_time = time.time()
        recommended_indices, _ = bpr_model.recommend(user_idx, train_user_item_matrix[user_idx], N=K)
        latency = (time.time() - start_time) * 1000
        total_latency += latency

        recommended_item_ids = [idx_to_itemid.get(idx, 'N/A') for idx in recommended_indices]

        try:
            rank = recommended_item_ids.index(true_item_id) + 1
            hits += 1
            total_ndcg += 1 / math.log2(rank + 1)
        except ValueError:
            pass

# =====================================================================================
#  6. Display Results
# =====================================================================================
num_test_users = len(test_data)
hit_ratio_at_10 = hits / num_test_users
ndcg_at_10 = total_ndcg / num_test_users
average_latency_ms = total_latency / num_test_users

print("\n" + "="*50)
print(f"🚀 BPR-MF FINAL AGGREGATED RESULTS ({dataset_name}) 🚀")
print("="*50)
print(f"  - Hit Ratio @ 10: {hit_ratio_at_10:.4f}")
print(f"  - NDCG @ 10:      {ndcg_at_10:.4f}")
print(f"  - Avg. Latency:   {average_latency_ms:.4f} ms per user")
print("="*50)