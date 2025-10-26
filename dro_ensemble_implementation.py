import numpy as np
import cvxpy as cp
import json
import sys 
import math
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import torch
import torch.nn as nn
from typing import Dict, List, Union, Tuple

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class DROEnsembleWeighting:
    """
    Distributionally Robust Optimization for Ensemble Weighting
    
    This class implements Group DRO (Distributionally Robust Optimization) 
    adapted for ensemble weighting, where each class is treated as a group.
    The method learns robust ensemble weights that perform well across 
    different class distributions.
    """
    
    def __init__(self, n_models: int, n_classes: int, step_size: float = 0.01, 
                 device: str = 'cpu'):
        """
        Initialize DRO ensemble weighting.
        
        Args:
            n_models: Number of models in the ensemble
            n_classes: Number of classes
            step_size: Learning rate for group weight updates
            device: Device to run computations on
        """
        self.n_models = n_models
        self.n_classes = n_classes
        self.step_size = step_size
        self.device = device
        
        # Initialize group weights (one per class)
        # Start with uniform distribution
        self.group_weights = torch.ones(n_classes, device=device) / n_classes
        
        # Initialize ensemble weights (one per model)
        self.ensemble_weights = torch.ones(n_models, device=device) / n_models
        
    def compute_class_losses(self, predictions: np.ndarray, labels: np.ndarray) -> torch.Tensor:
        """
        Compute per-class losses for the current ensemble weights.
        
        Args:
            predictions: Shape (M, N, K) - M models, N samples, K classes
            labels: Shape (N,) - true labels
            
        Returns:
            class_losses: Shape (K,) - loss for each class
        """
        M, N, K = predictions.shape
        
        # Convert to torch tensors
        pred_tensor = torch.tensor(predictions, device=self.device, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, device=self.device, dtype=torch.long)
        weights_tensor = self.ensemble_weights
        
        # Compute ensemble predictions: (N, K)
        ensemble_preds = torch.einsum('m,mnk->nk', weights_tensor, pred_tensor)
        
        # Compute cross-entropy loss for each sample
        log_probs = torch.log_softmax(ensemble_preds, dim=1)
        sample_losses = -log_probs[torch.arange(N), labels_tensor]  # (N,)
        
        # Compute per-class losses
        class_losses = torch.zeros(K, device=self.device)
        for k in range(K):
            class_mask = (labels_tensor == k)
            if class_mask.sum() > 0:
                class_losses[k] = sample_losses[class_mask].mean()
            else:
                class_losses[k] = 0.0
                
        return class_losses
    
    def update_group_weights(self, class_losses: torch.Tensor):
        """
        Update group weights using the DRO update rule.
        
        Args:
            class_losses: Shape (K,) - loss for each class
        """
        # DRO update: w_j = w_j * exp(step_size * loss_j) / sum(w_j * exp(step_size * loss_j))
        exp_weights = self.group_weights * torch.exp(self.step_size * class_losses)
        self.group_weights = exp_weights / exp_weights.sum()
    
    def update_ensemble_weights(self, predictions: np.ndarray, labels: np.ndarray):
        """
        Update ensemble weights to minimize the group-weighted loss.
        
        Args:
            predictions: Shape (M, N, K) - M models, N samples, K classes
            labels: Shape (N,) - true labels
        """
        M, N, K = predictions.shape
        
        # Convert to torch tensors
        pred_tensor = torch.tensor(predictions, device=self.device, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, device=self.device, dtype=torch.long)
        
        # Set up optimization problem
        w = cp.Variable(M)
        
        # Compute per-class losses as functions of w
        class_losses = []
        for k in range(K):
            class_mask = (labels_tensor == k).cpu().numpy()
            if np.sum(class_mask) == 0:
                class_losses.append(0)
                continue
                
            # Get predictions for this class
            class_preds = pred_tensor[:, class_mask, :].cpu().numpy()  # (M, n_k, K)
            class_labels = labels_tensor[class_mask].cpu().numpy()  # (n_k,)
            
            # Compute ensemble predictions for this class
            # w^T * preds = sum_m w_m * preds[m, :, :]
            ensemble_preds = cp.sum([w[m] * class_preds[m, :, :] for m in range(M)], axis=0)
            
            # Compute cross-entropy loss
            log_probs = cp.log_sum_exp(ensemble_preds, axis=1) - ensemble_preds[range(len(class_labels)), class_labels]
            class_losses.append(cp.mean(log_probs))
        
        # Weighted sum of class losses
        total_loss = sum(self.group_weights[k].item() * class_losses[k] for k in range(K))
        
        # Constraints
        constraints = [cp.sum(w) == 1, w >= 0]
        
        # Solve
        problem = cp.Problem(cp.Minimize(total_loss), constraints)
        try:
            problem.solve()
            if w.value is not None:
                self.ensemble_weights = torch.tensor(w.value, device=self.device, dtype=torch.float32)
        except Exception as e:
            print(f"Warning: DRO optimization failed: {e}")
            # Keep current weights
    
    def train(self, predictions: np.ndarray, labels: np.ndarray, 
              n_epochs: int = 50, verbose: bool = True) -> List[float]:
        """
        Train the DRO ensemble weights.
        
        Args:
            predictions: Shape (M, N, K) - M models, N samples, K classes
            labels: Shape (N,) - true labels
            n_epochs: Number of training epochs
            verbose: Whether to print progress
            
        Returns:
            losses: List of losses over training
        """
        losses = []
        
        for epoch in range(n_epochs):
            # Compute class losses
            class_losses = self.compute_class_losses(predictions, labels)
            
            # Update group weights
            self.update_group_weights(class_losses)
            
            # Update ensemble weights
            self.update_ensemble_weights(predictions, labels)
            
            # Compute total weighted loss
            total_loss = torch.sum(self.group_weights * class_losses).item()
            losses.append(total_loss)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{n_epochs}, Loss: {total_loss:.4f}")
                print(f"  Group weights: {self.group_weights.cpu().numpy()}")
                print(f"  Ensemble weights: {self.ensemble_weights.cpu().numpy()}")
        
        return losses
    
    def get_weights(self) -> np.ndarray:
        """Get the current ensemble weights."""
        return self.ensemble_weights.cpu().numpy()
    
    def get_group_weights(self) -> np.ndarray:
        """Get the current group weights."""
        return self.group_weights.cpu().numpy()


def load_predictions_from_files(file_list, label_map):
    """
    Loads predictions and labels from a list of JSON files.
    """
    all_model_predictions = []
    ground_truth_labels = []
    
    M = len(file_list)
    K = len(label_map)
    
    # We'll use the first model's file to also get the ground truth labels
    for m, file_name in enumerate(file_list):
        print(f"Loading data from model {m} ({file_name})...")
        try:
            with open(file_name, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"FATAL ERROR: File not found: {file_name}")
            print("Please make sure all JSON files are in the same directory as this script.")
            sys.exit(1)
        except json.JSONDecodeError:
            print(f"FATAL ERROR: Could not parse JSON in file: {file_name}")
            sys.exit(1)

        model_probs = []
        
        if m == 0:
            # First file, so we also read the labels
            N = len(data)
            print(f"Found {N} samples.")
            for record in data:
                # Store label
                gt_label_str = record['ground_truth']
                ground_truth_labels.append(label_map[gt_label_str])
                
                # Store probabilities
                probs_dict = record['probabilities']
                prob_vector = np.array([probs_dict[label] for label in label_map])
                model_probs.append(prob_vector)
        else:
            # Subsequent files, just read probs
            # Basic check to ensure files match
            if len(data) != N:
                print(f"WARNING: File {file_name} has {len(data)} samples, but expected {N}.")
            
            for i in range(N):
                if i >= len(data):
                    # Handle mismatched length by padding with uniform, though this is bad data
                    model_probs.append(np.full(K, 1.0 / K))
                    continue
                    
                record = data[i]
                probs_dict = record['probabilities']
                prob_vector = np.array([probs_dict[label] for label in label_map])
                model_probs.append(prob_vector)
        
        all_model_predictions.append(np.array(model_probs))

    # Stack into the required (M, N, K) shape
    predictions = np.stack(all_model_predictions, axis=0)
    
    # Convert labels to (N,) array
    labels = np.array(ground_truth_labels)
    
    return predictions, labels, M, K, N


def split_train_test_pool(predictions, labels, K, test_pool_fraction=0.2, seed=42):
    """
    Splits the data into a training set and a disjoint test pool.
    The split is stratified to ensure all classes are represented in the pool.
    """
    np.random.seed(seed)
    M, N, _ = predictions.shape
    
    train_indices = []
    test_pool_indices = []
    
    print(f"\nSplitting data: {1-test_pool_fraction:.0%} train, {test_pool_fraction:.0%} test pool...")

    for j in range(K):
        class_j_indices = np.where(labels == j)[0]
        n_j = len(class_j_indices)
        
        if n_j == 0:
            print(f"Warning: No samples for class {j} in dataset.")
            continue
            
        n_pool_j = int(n_j * test_pool_fraction)
        if n_pool_j == 0 and n_j > 0:
             # Ensure at least one sample in pool if possible
            n_pool_j = 1 
        
        n_train_j = n_j - n_pool_j
        if n_train_j <= 0:
             print(f"Warning: Class {j} has only {n_j} samples. Not enough for train/test split.")
             # Put all in train set to avoid breaking moment calculation
             train_indices.extend(class_j_indices)
             continue

        shuffled_j_indices = np.random.permutation(class_j_indices)
        
        class_pool_indices = shuffled_j_indices[:n_pool_j]
        class_train_indices = shuffled_j_indices[n_pool_j:]
        
        test_pool_indices.extend(class_pool_indices)
        train_indices.extend(class_train_indices)
        
        print(f"  Class {j}: {n_train_j} train, {n_pool_j} test pool")

    # Final data
    train_preds = predictions[:, train_indices, :]
    train_labels = labels[train_indices]
    
    test_pool_preds = predictions[:, test_pool_indices, :]
    test_pool_labels = labels[test_pool_indices]
    
    print(f"Total train samples: {len(train_labels)}")
    print(f"Total test pool samples: {len(test_pool_labels)}\n")
    
    return train_preds, train_labels, test_pool_preds, test_pool_labels


def calculate_accuracy(w, predictions, labels):
    """
    Calculates the classification accuracy for a given weight vector.
    """
    # Compute weighted average predictions
    # w (M,) * predictions (M, N, K) -> (N, K)
    # einsum: 'm,mnk->nk'
    ensemble_probs = np.einsum('m,mnk->nk', w, predictions)
    
    # Get the predicted class index
    predicted_labels = np.argmax(ensemble_probs, axis=1) # shape (N,)
    
    # Compare with true labels
    correct_predictions = (predicted_labels == labels)
    
    # Calculate mean accuracy
    accuracy = np.mean(correct_predictions)
    
    return accuracy


def get_accuracy_weights(predictions, labels, M):
    """
    Weights proportional to individual model accuracy.
    """
    accuracies = []
    for m in range(M):
        pred_labels = np.argmax(predictions[m], axis=1)
        acc = np.mean(pred_labels == labels)
        accuracies.append(acc)
    
    accuracies = np.array(accuracies)
    if accuracies.sum() == 0:
        return np.full(M, 1.0 / M)
    return accuracies / accuracies.sum()


def create_label_shifted_dataset(
    test_pool_predictions, 
    test_pool_labels, 
    target_distribution, 
    test_set_size, 
    seed=42
):
    """
    Resample from the TEST POOL to create a test set with the target distribution.
    """
    np.random.seed(seed)
    M, N_pool, K = test_pool_predictions.shape
    
    target_distribution = np.array(target_distribution)
    target_distribution = target_distribution / target_distribution.sum()
    
    # Calculate exact number of samples needed per class
    target_counts = np.round(target_distribution * test_set_size).astype(int)
    
    # Adjust counts to sum exactly to test_set_size
    diff = test_set_size - target_counts.sum()
    if diff != 0:
        max_idx = np.argmax(target_counts)
        target_counts[max_idx] += diff
    
    sampled_indices = []
    
    for j in range(K):
        # Find all samples of class j *in the test pool*
        class_j_pool_indices = np.where(test_pool_labels == j)[0]
        
        n_available = len(class_j_pool_indices)
        n_needed = target_counts[j]
        
        if n_needed == 0:
            continue
            
        if n_available == 0:
            print(f"Warning: Need {n_needed} samples for class {j}, but pool is empty. Skipping.")
            continue
        
        # Sample *with replacement* if we need more than we have
        replace = (n_needed > n_available)
        if replace:
             print(f"Warning: Class {j} needs {n_needed} samples, but pool only has {n_available}. Sampling with replacement.")
            
        sampled = np.random.choice(class_j_pool_indices, size=n_needed, replace=replace)
        sampled_indices.extend(sampled)
    
    sampled_indices = np.array(sampled_indices)
    np.random.shuffle(sampled_indices)
    
    # Create the final test set from the sampled indices
    shifted_predictions = test_pool_predictions[:, sampled_indices, :]
    shifted_labels = test_pool_labels[sampled_indices]
    
    return shifted_predictions, shifted_labels


def generate_shift_distributions(source_dist, shift_type, magnitude, K):
    """
    Generate various types of label shifts.
    """
    source_dist = np.array(source_dist)
    
    if shift_type == 'concentrate':
        # Concentrates mass on the dominant class
        dominant_class = np.argmax(source_dist)
        target_dist = (1 - magnitude) * source_dist
        target_dist[dominant_class] += magnitude
        
    elif shift_type == 'singleton':
        # Moves mass to a single, non-dominant class
        non_dominant_class = np.argmin(source_dist)
        singleton_dist = np.zeros(K)
        singleton_dist[non_dominant_class] = 1.0
        target_dist = (1 - magnitude) * source_dist + magnitude * singleton_dist
        
    elif shift_type == 'skew':
        # Skews the distribution to an arbitrary fixed point
        skew_dist = np.array([0.5, 0.3, 0.1, 0.1]) 
        if K != 4:
             skew_dist = (np.arange(K, 0, -1)).astype(float)
             skew_dist /= skew_dist.sum()
        
        target_dist = (1 - magnitude) * source_dist + magnitude * skew_dist
        
    elif shift_type == 'random':
        # Creates a random non-uniform distribution
        alpha = source_dist * K * (10 - 9 * magnitude)
        target_dist = np.random.dirichlet(alpha)
    else:
        target_dist = source_dist
    
    target_dist = np.maximum(target_dist, 1e-10)
    target_dist = target_dist / target_dist.sum()
    return target_dist


def calculate_kl_divergence(p, q):
    """
    Calculates the KL divergence KL(p || q).
    """
    p = np.asarray(p)
    q = np.asarray(q)
    
    # Add epsilon to avoid log(0) or 0 * log(0)
    p = np.where(p == 0, 1e-10, p)
    q = np.where(q == 0, 1e-10, q)
    
    return np.sum(p * (np.log(p) - np.log(q)))


def evaluate_on_shifted_data(w, predictions, labels):
    """
    Evaluate ensemble on potentially shifted data.
    """
    ensemble_probs = np.einsum('m,mnk->nk', w, predictions)
    predicted_labels = np.argmax(ensemble_probs, axis=1)
    
    # Handle case with no labels
    if len(labels) == 0:
        return {'accuracy': 0.0, 'risk': 0.0, 'predictions': []}
        
    accuracy = np.mean(predicted_labels == labels)
    
    # Compute risk
    M, N, K = predictions.shape
    risks = []
    for n in range(N):
        one_hot = np.zeros(K)
        one_hot[labels[n]] = 1.0
        risk = np.sum((one_hot - ensemble_probs[n]) ** 2)
        risks.append(risk)
    
    return {
        'accuracy': accuracy,
        'risk': np.mean(risks),
        'predictions': predicted_labels
    }


if __name__ == "__main__":
    # Define the mapping from MMLU labels (A,B,C,D) to integers
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    
    # List of your JSON prediction files
    model_json_files = [
        'mmlu_results_val_gemma_12b.json',
        'mmlu_results_val_llama_3.1_8b_it.json',
        'mmlu_results_val_Mistral-7B_instruct.json',
        'mmlu_results_val_qwen3_8b.json',
        'mmlu_results_val_phi4_mini_4b_it.json'
    ]
    
    print("\n--- 1. Data Loading ---")
    all_predictions, all_labels, M, K, N_total = load_predictions_from_files(
        model_json_files, label_map
    )
    print(f"Loaded {N_total} total samples.")
    print(f"M={M}, K={K}\n")

    TEST_POOL_FRACTION = 0.2
    
    train_predictions, train_labels, test_pool_predictions, test_pool_labels = \
        split_train_test_pool(all_predictions, all_labels, K, TEST_POOL_FRACTION)
        
    N_train = len(train_labels)
    N_pool = len(test_pool_labels)
    
    if N_train == 0 or N_pool == 0:
        print("FATAL ERROR: Data split resulted in 0 train or test pool samples.")
        print("Check your dataset or `TEST_POOL_FRACTION`.")
        sys.exit(1)

    print("--- 2. Training DRO Ensemble Weights ---")
    
    # Initialize DRO ensemble weighting
    dro_ensemble = DROEnsembleWeighting(
        n_models=M, 
        n_classes=K, 
        step_size=0.01,
        device='cpu'
    )
    
    # Train DRO weights
    print("Training DRO ensemble weights...")
    dro_losses = dro_ensemble.train(
        train_predictions, 
        train_labels, 
        n_epochs=50, 
        verbose=True
    )
    
    # Get final weights
    w_dro = dro_ensemble.get_weights()
    group_weights = dro_ensemble.get_group_weights()
    
    print(f"\nFinal DRO ensemble weights: {w_dro}")
    print(f"Final group weights: {group_weights}")
    
    # Calculate accuracies
    dro_acc_train = calculate_accuracy(w_dro, train_predictions, train_labels)
    dro_acc_pool = calculate_accuracy(w_dro, test_pool_predictions, test_pool_labels)
    
    print(f"DRO Accuracy (on TRAIN): {dro_acc_train * 100:.2f}%")
    print(f"DRO Accuracy (on POOL):  {dro_acc_pool * 100:.2f}%")

    # Compare with other methods
    print("\n--- 3. Comparing Methods ---")
    
    weights_to_test = {
        'Uniform': np.full(M, 1.0 / M),
        'Accuracy-Based': get_accuracy_weights(train_predictions, train_labels, M),
        'DRO (Group DRO)': w_dro
    }
    
    print("\n--- Baseline Ensemble Performance (on Source/TRAIN Data) ---")
    for name, w in weights_to_test.items():
        acc = calculate_accuracy(w, train_predictions, train_labels)
        print(f"{name:20s}: w = {np.round(w, 3)}, Accuracy = {acc*100:.2f}%")

    print("\n--- Baseline Ensemble Performance (on Unshifted/POOL Data) ---")
    for name, w in weights_to_test.items():
        acc = calculate_accuracy(w, test_pool_predictions, test_pool_labels)
        print(f"{name:20s}: w = {np.round(w, 3)}, Accuracy = {acc*100:.2f}%")

    # Test on label shifts
    print("\n--- 4. Label Shift Robustness Testing ---")
    
    shift_types = ['concentrate']
    magnitudes = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    n_trials = 5
    TEST_SET_SIZE = 400
    
    # Get source distribution from training data
    counts = np.bincount(train_labels, minlength=K)
    q_s = counts / N_train
    
    results = defaultdict(lambda: defaultdict(list))
    
    print(f"Shift types: {shift_types}")
    print(f"Magnitudes: {magnitudes}")
    print(f"Trials per config: {n_trials}")
    print(f"Test set size: {TEST_SET_SIZE}\n")
    
    total_tests = len(shift_types) * len(magnitudes) * n_trials
    test_count = 0
    
    for shift_type in shift_types:
        print(f"\nTesting {shift_type} shift...")
        
        for magnitude in magnitudes:
            for trial in range(n_trials):
                test_count += 1
                
                # Generate target distribution
                target_dist = generate_shift_distributions(q_s, shift_type, magnitude, K)
                
                # Create test set from pool
                shifted_preds, shifted_labels = create_label_shifted_dataset(
                    test_pool_predictions, 
                    test_pool_labels, 
                    target_dist, 
                    TEST_SET_SIZE, 
                    seed=42 + trial
                )
                
                if len(shifted_labels) == 0:
                    print(f"Warning: Test set creation failed for {shift_type} mag {magnitude}. Skipping.")
                    continue

                # Calculate actual properties
                actual_dist = np.bincount(shifted_labels, minlength=K) / len(shifted_labels)
                kl_div = calculate_kl_divergence(actual_dist, q_s)
                
                # Evaluate each strategy
                for strategy_name, weight_vec in weights_to_test.items():
                    eval_result = evaluate_on_shifted_data(
                        weight_vec, shifted_preds, shifted_labels
                    )
                    
                    key = (shift_type, magnitude)
                    results[strategy_name][key].append({
                        'accuracy': eval_result['accuracy'],
                        'risk': eval_result['risk'],
                        'kl_divergence': kl_div,
                        'actual_dist': actual_dist
                    })
                
                if test_count % 10 == 0:
                    print(f"   Progress: {test_count}/{total_tests} tests completed")

    print("\n--- Tests Completed! ---\n")

    # Analysis and visualization
    print("=" * 70)
    print("RESULTS ANALYSIS")
    print("=" * 70)

    fig, axes = plt.subplots(2, len(shift_types), figsize=(5*len(shift_types), 10))
    if len(shift_types) == 1:
        axes = axes.reshape(-1, 1)

    for col, shift_type in enumerate(shift_types):
        plot_data = defaultdict(lambda: defaultdict(list))
        for (stype, mag), trials in results[list(weights_to_test.keys())[0]].items():
            if stype == shift_type:
                for strategy_name in weights_to_test.keys():
                    strategy_trials = results[strategy_name][(stype, mag)]
                    accs = [t['accuracy'] for t in strategy_trials]
                    risks = [t['risk'] for t in strategy_trials]
                    kls = [t['kl_divergence'] for t in strategy_trials]
                    plot_data[strategy_name]['kl_divergences'].append(np.mean(kls))
                    plot_data[strategy_name]['accuracies'].append(np.mean(accs))
                    plot_data[strategy_name]['accuracy_stds'].append(np.std(accs))
                    plot_data[strategy_name]['risks'].append(np.mean(risks))
                    plot_data[strategy_name]['risk_stds'].append(np.std(risks))
        
        for strategy_name in plot_data.keys():
            sorted_idx = np.argsort(plot_data[strategy_name]['kl_divergences'])
            for key in plot_data[strategy_name].keys():
                plot_data[strategy_name][key] = [plot_data[strategy_name][key][i] for i in sorted_idx]
        
        ax_acc = axes[0, col]
        for strategy_name, data in plot_data.items():
            x_values = data['kl_divergences']
            accs = data['accuracies']
            stds = data['accuracy_stds']
            ax_acc.plot(x_values, accs, marker='o', label=strategy_name, linewidth=2.5, markersize=8)
            ax_acc.fill_between(x_values, 
                                np.array(accs) - np.array(stds),
                                np.array(accs) + np.array(stds),
                                alpha=0.2)
        ax_acc.set_xlabel('KL Divergence (Test || Source)', fontsize=12, fontweight='bold')
        ax_acc.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax_acc.set_title(f'{shift_type.capitalize()} Shift - Accuracy', fontsize=13, fontweight='bold')
        ax_acc.legend(fontsize=10)
        ax_acc.grid(True, alpha=0.3, linestyle='--')
        
        ax_risk = axes[1, col]
        for strategy_name, data in plot_data.items():
            x_values = data['kl_divergences']
            risks = data['risks']
            stds = data['risk_stds']
            ax_risk.plot(x_values, risks, marker='s', label=strategy_name, linewidth=2.5, markersize=8)
            ax_risk.fill_between(x_values,
                                 np.array(risks) - np.array(stds),
                                 np.array(risks) + np.array(stds),
                                 alpha=0.2)
        ax_risk.set_xlabel('KL Divergence (Test || Source)', fontsize=12, fontweight='bold')
        ax_risk.set_ylabel('Risk', fontsize=12, fontweight='bold')
        ax_risk.set_title(f'{shift_type.capitalize()} Shift - Risk', fontsize=13, fontweight='bold')
        ax_risk.legend(fontsize=10)
        ax_risk.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig('dro_ensemble_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved figure: dro_ensemble_comparison.png")
    plt.show()

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    for strategy_name in weights_to_test.keys():
        all_accs = []
        all_risks = []
        worst_accs = []
        for key, trials in results[strategy_name].items():
            accs = [t['accuracy'] for t in trials]
            risks = [t['risk'] for t in trials]
            all_accs.extend(accs)
            all_risks.extend(risks)
            worst_accs.append(min(accs))
        print(f"\n{strategy_name}:")
        print(f"   Overall Mean Accuracy:   {np.mean(all_accs):.4f} ± {np.std(all_accs):.4f}")
        print(f"   Overall Mean Risk:       {np.mean(all_risks):.4f} ± {np.std(all_risks):.4f}")
        print(f"   Minimum Accuracy:        {np.min(all_accs):.4f}")
        print(f"   Maximum Risk:            {np.max(all_risks):.4f}")
        print(f"   Mean Worst-Case Acc:     {np.mean(worst_accs):.4f}")

    print("\n" + "=" * 70)
    print("FINAL ASSESSMENT")
    print("=" * 70)
    robustness_scores = {}
    for strategy_name in weights_to_test.keys():
        all_accs = []
        for key, trials in results[strategy_name].items():
            all_accs.extend([t['accuracy'] for t in trials])
        if not all_accs:
            robustness_scores[strategy_name] = -np.inf
            continue
        min_acc = np.min(all_accs)
        std_acc = np.std(all_accs)
        robustness_score = min_acc - std_acc
        robustness_scores[strategy_name] = robustness_score
    print("\nRobustness Scores (higher is better):")
    sorted_strategies = sorted(robustness_scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (strategy_name, score) in enumerate(sorted_strategies, 1):
        print(f"   {rank}. {strategy_name:<20s}: {score:.4f}")
    best_strategy = sorted_strategies[0][0]
    print(f"\n🏆 Most Robust Strategy: {best_strategy}")

    print("\n" + "=" * 70)
    print("DRO ENSEMBLE WEIGHTING COMPLETE")
    print("=" * 70)