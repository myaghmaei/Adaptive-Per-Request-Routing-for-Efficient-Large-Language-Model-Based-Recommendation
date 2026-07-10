import pandas as pd
import numpy as np
import argparse
from collections import Counter

def analyze_dataset_lengths(dataset_name):
    """
    Analyzes the distribution of user interaction history lengths for a given dataset.
    """
    print(f"\n--- Analyzing Dataset: {dataset_name} ---")
    sequence_file = f'data/{dataset_name}/user_sequence.txt'
    
    try:
        with open(sequence_file, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"❌ ERROR: Cannot find the sequence file at '{sequence_file}'")
        return

    if not lines:
        print("Dataset is empty.")
        return

    lengths = [len(line.strip().split(' ')) - 1 for line in lines]
    
    print("\n--- Interaction Length Distribution ---")
    print(f"Total Users: {len(lengths)}")
    print(f"Min Length:    {np.min(lengths)}")
    print(f"Max Length:    {np.max(lengths)}")
    print(f"Average Length: {np.mean(lengths):.2f}")
    
    print("\n--- Percentiles ---")
    print(f"25th Percentile (Q1): {np.percentile(lengths, 25)}")
    print(f"50th Percentile (Median): {np.percentile(lengths, 50)}")
    print(f"75th Percentile (Q3): {np.percentile(lengths, 75)}")
    print(f"90th Percentile:      {np.percentile(lengths, 90)}")
    print(f"95th Percentile:      {np.percentile(lengths, 95)}")
    print("-------------------------------------\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze user sequence lengths in a dataset.')
    parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., Digital_Music, ML1M)')
    args = parser.parse_args()
    analyze_dataset_lengths(args.dataset)