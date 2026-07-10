# data_preprocessing_bookcrossing.py (Improved Version)
import pandas as pd
import os
from collections import defaultdict

# --- K-Core Helper Functions (Copied from your movielens script) ---
def check_k_core(dataframe, user_core, item_core):
    user_count = defaultdict(int)
    item_count = defaultdict(int)
    for user in dataframe['user_id'].tolist():
        user_count[user] += 1
    for item in dataframe['item_id'].tolist():
        item_count[item] += 1
    
    is_k_core = True
    for user, count in user_count.items():
        if count < user_core:
            is_k_core = False
            break
    if not is_k_core:
        return user_count, item_count, False

    for item, count in item_count.items():
        if count < item_core:
            return user_count, item_count, False
            
    return user_count, item_count, True

def filter_k_core(dataframe, user_core, item_core):
    print(f"Applying user {user_core}-core and item {item_core}-core filtering...")
    while True:
        user_counts = dataframe['user_id'].value_counts()
        item_counts = dataframe['item_id'].value_counts()
        
        # Check if k-core condition is met
        if all(user_counts >= user_core) and all(item_counts >= item_core):
            print("K-core condition met.")
            break
        
        # Filter users with less than user_core interactions
        valid_users = user_counts[user_counts >= user_core].index
        dataframe = dataframe[dataframe['user_id'].isin(valid_users)]
        
        # Filter items with less than item_core interactions
        valid_items = item_counts[item_counts >= item_core].index
        dataframe = dataframe[dataframe['item_id'].isin(valid_items)]
        
        print(f"Filtering... Users: {len(dataframe['user_id'].unique())}, Items: {len(dataframe['item_id'].unique())}, Interactions: {len(dataframe)}")
        
    return dataframe

# --- Main Preprocessing Function ---
def preprocess_bookcrossing(user_core=5, item_core=5):
    print("Starting Book-Crossing preprocessing with K-Core filtering...")
    
    raw_data_path = '../raw_data/BookCrossing/'
    output_path = '../data/BookCrossing/'
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        
    ratings_file = os.path.join(raw_data_path, 'BX-Book-Ratings.csv')
    
    print(f"Loading ratings from {ratings_file}...")
    try:
        ratings_df = pd.read_csv(ratings_file, sep=';', encoding='latin-1', on_bad_lines='skip')
    except FileNotFoundError:
        print(f"❌ ERROR: Raw data files not found in {raw_data_path}.")
        return

    ratings_df.columns = ['user_id', 'item_id', 'rating']
    
    # Filter out implicit feedback (rating == 0) for better signal quality
    print("Filtering out implicit feedback (0-rated interactions)...")
    ratings_df = ratings_df[ratings_df['rating'] != 0].copy()
    
    # Apply the robust K-Core filtering
    filtered_df = filter_k_core(ratings_df, user_core, item_core)
    
    # Sort by user and treat as a sequence (chronological order is not available)
    print("Grouping interactions into user sequences...")
    filtered_df['user_id'] = filtered_df['user_id'].astype(str)
    filtered_df['item_id'] = filtered_df['item_id'].astype(str)
    user_sequences = filtered_df.groupby('user_id')['item_id'].apply(list)
    
    # --- Save Processed Data ---
    output_file = os.path.join(output_path, 'user_sequence.txt')
    print(f"Saving processed sequences to {output_file}...")
    with open(output_file, 'w') as f:
        for user_id, items in user_sequences.items():
            f.write(f"{user_id} {' '.join(items)}\n")
            
    print(f"\n✅ Preprocessing complete. Final dataset has {len(user_sequences)} users.")

if __name__ == '__main__':
    preprocess_bookcrossing(user_core=5, item_core=5)