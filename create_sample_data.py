import numpy as np
import json
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define the mapping from MMLU labels (A,B,C,D) to integers
label_map = {"A": 0, "B": 1, "C": 2, "D": 3}

# Model names
model_names = [
    'mmlu_results_val_gemma_12b.json',
    'mmlu_results_val_llama_3.1_8b_it.json', 
    'mmlu_results_val_Mistral-7B_instruct.json',
    'mmlu_results_val_qwen3_8b.json',
    'mmlu_results_val_phi4_mini_4b_it.json'
]

# Number of samples
N = 1000
K = 4  # Number of classes
M = 5  # Number of models

# Generate ground truth labels with some class imbalance
# Class distribution: [0.4, 0.3, 0.2, 0.1]
class_probs = [0.4, 0.3, 0.2, 0.1]
ground_truth_labels = np.random.choice(4, size=N, p=class_probs)

# Generate predictions for each model
# Each model will have different strengths on different classes
model_strengths = np.array([
    [0.8, 0.6, 0.7, 0.5],  # Model 0: strong on class 0, weak on class 3
    [0.6, 0.8, 0.5, 0.7],  # Model 1: strong on class 1, weak on class 2
    [0.7, 0.5, 0.8, 0.6],  # Model 2: strong on class 2, weak on class 1
    [0.5, 0.7, 0.6, 0.8],  # Model 3: strong on class 3, weak on class 0
    [0.65, 0.65, 0.65, 0.65]  # Model 4: balanced but moderate performance
])

# Add some noise to make it more realistic
noise_level = 0.1

for m, model_name in enumerate(model_names):
    print(f"Generating data for {model_name}...")
    
    data = []
    for i in range(N):
        true_label = ground_truth_labels[i]
        
        # Generate base probabilities using model strengths
        base_probs = np.zeros(K)
        for k in range(K):
            if k == true_label:
                # Higher probability for correct class
                base_probs[k] = model_strengths[m, k]
            else:
                # Lower probability for incorrect classes
                base_probs[k] = (1 - model_strengths[m, k]) / (K - 1)
        
        # Add noise
        noise = np.random.normal(0, noise_level, K)
        probs = base_probs + noise
        
        # Ensure probabilities are positive and sum to 1
        probs = np.maximum(probs, 0.01)  # Minimum probability
        probs = probs / probs.sum()
        
        # Convert to dictionary format
        prob_dict = {label: float(probs[label_map[label]]) for label in label_map.keys()}
        
        # Create record
        record = {
            'ground_truth': list(label_map.keys())[true_label],
            'probabilities': prob_dict
        }
        
        data.append(record)
    
    # Save to file
    with open(model_name, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"  Saved {len(data)} samples to {model_name}")

print(f"\nGenerated sample data for {M} models with {N} samples each.")
print(f"Class distribution: {np.bincount(ground_truth_labels) / N}")
print("Sample data generation complete!")