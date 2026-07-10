import pandas as pd
import numpy as np
import time
from scipy.sparse import csr_matrix
from implicit.bpr import BayesianPersonalizedRanking
import os
import argparse # Added for command-line arguments

# =====================================================================================
#  1. SETUP ARGUMENT PARSER
# =====================================================================================
parser = argparse.ArgumentParser(description='Train BPR model for a specific dataset.')
parser.add_argument('--dataset', type=str, default='ML1M', help='The name of the dataset (e.g., ML1M, ML100K)')
args = parser.parse_args()

# =====================================================================================
#  2. DYNAMICALLY SET PATHS
# =====================================================================================
dataset_name = args.dataset
input_file = f'data/{dataset_name}/user_sequence_sequential_indexing_original.txt'
output_dir = f'artifacts/bpr_models/bpr_model_{dataset_name.lower()}' # e.g., bpr_model_ml100k

print(f"Starting BPR training for dataset: {dataset_name}")
print(f"Input file: {input_file}")
print(f"Output directory: {output_dir}")

# =====================================================================================
#  3. Load and Parse the Data
# =====================================================================================
print("\nLoading preprocessed data...")
user_col, item_col = [], []
try:
    with open(input_file, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split(' ')
            user_id = parts[0]
            # Add each user-item interaction as a pair
            for item_id in parts[1:]:
                user_col.append(user_id)
                item_col.append(item_id)
except FileNotFoundError:
    print(f"❌ ERROR: Input file not found at {input_file}")
    print("Please make sure you have preprocessed this dataset first.")
    exit()


# Create a DataFrame
interactions_df = pd.DataFrame({'user_id': user_col, 'item_id': item_col})
print(f"Loaded {len(interactions_df)} total interactions.")


# --- 4. Create User-Item Interaction Matrix --- (Unchanged)
# Convert unique user and item IDs to zero-based integer indices
interactions_df['user_idx'] = interactions_df['user_id'].astype('category').cat.codes
interactions_df['item_idx'] = interactions_df['item_id'].astype('category').cat.codes

# Create the sparse matrix
user_item_matrix = csr_matrix(
    (np.ones(len(interactions_df)), (interactions_df['user_idx'], interactions_df['item_idx']))
)
print("Created user-item interaction matrix.")


# --- 5. Train the BPR Model --- (Unchanged)
print("\nTraining BPR-MF model...")

# Initialize the model
bpr_model = BayesianPersonalizedRanking(factors=100, regularization=0.01, iterations=100)

# Measure training time
start_time = time.time()
bpr_model.fit(user_item_matrix)
end_time = time.time()

training_time = end_time - start_time
print(f"Training finished in {training_time:.2f} seconds.")


# --- 6. Save the Trained Model and Mappings --- (Output dir is now dynamic)
print(f"\nSaving model and user/item mappings to '{output_dir}'...")
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Save the model
np.save(os.path.join(output_dir, 'model_factors.npy'), bpr_model.item_factors)
np.save(os.path.join(output_dir, 'user_factors.npy'), bpr_model.user_factors)

# Save the mappings from original ID to matrix index
user_map = dict(zip(interactions_df['user_id'], interactions_df['user_idx']))
item_map = dict(zip(interactions_df['item_id'], interactions_df['item_idx']))
np.save(os.path.join(output_dir, 'user_map.npy'), user_map)
np.save(os.path.join(output_dir, 'item_map.npy'), item_map)

print(f"\nBPR-MF setup complete for {dataset_name}. Model and mappings are saved in the '{output_dir}' directory.")