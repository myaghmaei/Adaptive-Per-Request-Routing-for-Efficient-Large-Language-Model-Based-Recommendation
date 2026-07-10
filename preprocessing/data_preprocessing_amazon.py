# data_preprocessing_amazon.py (Final Version with Command-Line Argument)
import pandas as pd
import os
import gzip
import json
import argparse
from collections import defaultdict

# --- K-Core Helper Functions (Copied from movielens script) ---
def filter_k_core(dataframe, user_core, item_core):
    """Iteratively filter users and items until all have at least k interactions."""
    print(f"Applying user {user_core}-core and item {item_core}-core filtering...")
    while True:
        user_counts = dataframe['uid'].value_counts()
        item_counts = dataframe['iid'].value_counts()
        
        # Check if k-core condition is met before filtering
        if all(user_counts >= user_core) and all(item_counts >= item_core):
            print("K-core condition met.")
            break
        
        # Filter users and items that don't meet the coreness threshold
        valid_users = user_counts[user_counts >= user_core].index
        valid_items = item_counts[item_counts >= item_core].index
        
        # Create a boolean mask for rows to keep
        is_valid_row = dataframe['uid'].isin(valid_users) & dataframe['iid'].isin(valid_items)
        
        # If no rows were removed, the filtering is stable
        if dataframe.shape[0] == is_valid_row.sum():
            break
        
        dataframe = dataframe[is_valid_row]
        print(f"Filtering... Users: {len(dataframe['uid'].unique())}, Items: {len(dataframe['iid'].unique())}, Interactions: {len(dataframe)}")
        
    return dataframe

# --- Official Data Loading Functions ---
def getDF(path):
    i = 0
    df = {}
    for d in parse(path):
        df[i] = d
        i += 1
    return pd.DataFrame.from_dict(df, orient='index')

def parse(path):
    g = gzip.open(path, 'rb')
    for l in g:
        yield json.loads(l)

# --- Main Preprocessing Function ---
def preprocess_amazon(dataset_name, user_core=5, item_core=5):
    print(f"Starting {dataset_name} preprocessing...")
    
    # --- Define paths dynamically ---
    raw_data_path = f'../raw_data/{dataset_name}/'
    output_path = f'../data/{dataset_name}/'
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        
    # Construct filename based on dataset name (e.g., Electronics_5.json.gz)
    json_file_name = f'{dataset_name}_5.json.gz'
    # Handle the "All Beauty" special case
    if dataset_name == 'Beauty':
        json_file_name = 'All_Beauty_5.json.gz'
    json_file = os.path.join(raw_data_path, json_file_name)
    
    # --- Load Data ---
    print(f"Loading data from {json_file}...")
    try:
        full_df = getDF(json_file)
    except FileNotFoundError:
        print(f"❌ ERROR: Raw data file not found at {json_file}.")
        print("Please make sure you have downloaded the correct 5-core file and named it appropriately.")
        return

    # --- Select, Rename, and Filter ---
    if not {'reviewerID', 'asin', 'unixReviewTime'}.issubset(full_df.columns):
        print("❌ ERROR: DataFrame does not contain required columns: reviewerID, asin, unixReviewTime.")
        return

    ratings_df = full_df[['reviewerID', 'asin', 'unixReviewTime']].copy()
    ratings_df.rename(columns={'reviewerID': 'uid', 'asin': 'iid', 'unixReviewTime': 'timestamp'}, inplace=True)
    
    # Apply the robust K-Core filtering
    filtered_df = filter_k_core(ratings_df, user_core, item_core)
    
    # CRITICAL STEP: Sort by timestamp
    print("Sorting interactions by timestamp...")
    filtered_df = filtered_df.sort_values('timestamp')
    
    # --- Group into Sequences and Save ---
    print("Grouping interactions into user sequences...")
    filtered_df['uid'] = filtered_df['uid'].astype(str)
    filtered_df['iid'] = filtered_df['iid'].astype(str)
    user_sequences = filtered_df.groupby('uid')['iid'].apply(list)
    
    output_file = os.path.join(output_path, 'user_sequence.txt')
    print(f"Saving processed sequences to {output_file}...")
    with open(output_file, 'w') as f:
        for user_id, items in user_sequences.items():
            f.write(f"{user_id} {' '.join(items)}\n")
            
    print(f"\n✅ Preprocessing complete. Final dataset for {dataset_name} has {len(user_sequences)} users.")

if __name__ == '__main__':
    # --- Use ArgumentParser to get dataset name from command line ---
    parser = argparse.ArgumentParser(description='Preprocess Amazon review data.')
    parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset category (e.g., Electronics, Beauty, Video_Games)')
    args = parser.parse_args()
    
    preprocess_amazon(dataset_name=args.dataset)