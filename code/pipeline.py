import os
import subprocess
import argparse
import sys

# Scripts live in this folder (code/); they must be executed with the project
# root as the working directory so their relative paths (src/, model/, data/,
# artifacts/) resolve correctly.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run_command(command):
    """Runs a command (list form) from the project root and exits if it fails."""
    try:
        print(f"\nExecuting: {' '.join(str(c) for c in command)}")
        subprocess.run(command, check=True, cwd=ROOT)
    except subprocess.CalledProcessError as e:
        print(f"Command failed with exit code {e.returncode}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"Error: could not find the script to run ({command[1]}).")
        sys.exit(1)


def script(name):
    return os.path.join(HERE, name)


def main():
    parser = argparse.ArgumentParser(description='Run the full single-stage router pipeline for a specific dataset.')
    parser.add_argument('--dataset', type=str, required=True, help='The name of the dataset (e.g., ML1M, Beauty)')
    parser.add_argument('--t5_model_file', type=str, required=True, help='The filename of the fine-tuned T5 model .pt file')
    args = parser.parse_args()

    dataset_name = args.dataset
    t5_model_file = args.t5_model_file

    print("=" * 80)
    print(f"STARTING SINGLE-STAGE PIPELINE FOR DATASET: {dataset_name}")
    print("=" * 80)

    # Step 1: Build the router training data (runs only once)
    print("\n--- [Step 1/3] Building data for single-stage routers... ---")
    run_command([sys.executable, script("build_router.py"),
                 "--dataset", dataset_name,
                 "--t5_model_file", t5_model_file])

    # Step 2: Train all router architectures (train script loops over CE/AS strategies)
    print("\n--- [Step 2/3] Training all router architectures (LSTM and XGBoost)... ---")
    run_command([sys.executable, script("train_router.py"),
                 "--dataset", dataset_name, "--router_type", "LSTM"])
    run_command([sys.executable, script("train_router.py"),
                 "--dataset", dataset_name, "--router_type", "XGBoost"])

    # Step 3: Test all router configurations
    print("\n--- [Step 3/3] Testing all router configurations... ---")
    run_command([sys.executable, script("test_hybrid.py"),
                 "--dataset", dataset_name,
                 "--t5_model_file", t5_model_file,
                 "--config", "all"])

    print("\n" + "=" * 80)
    print(f"SINGLE-STAGE PIPELINE COMPLETED SUCCESSFULLY FOR: {dataset_name}")
    print("=" * 80)


if __name__ == '__main__':
    main()
