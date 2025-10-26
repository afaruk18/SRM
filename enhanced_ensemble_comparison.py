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
from typing import List

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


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


def compute_moments(predictions, labels, M, K):
    """
    Computes the quadratic risk moments (A_j, b_j) for each class j.
    """
    A_matrices = np.zeros((K, M, M))
    b_vectors = np.zeros((K, M))
    
    for j in range(K):
        class_indices = np.where(labels == j)[0]
        
        if len(class_indices) == 0:
            print(f"Warning: No samples found for class {j}. Risk moments will be zero.")
            continue
            
        # Select predictions for this class: shape (M, num_samples_j, K)
        class_preds = predictions[:, class_indices, :]
        num_samples_j = len(class_indices)
        
        # p_bar_j[m, k] = E[p_m(x)_k | y=j]
        # We average over samples (axis 1)
        # Resulting shape: (M, K)
        p_bar_j = np.mean(class_preds, axis=1)
        
        # b_j[m] = -2 * E[p_m(x)_j | y=j] = -2 * p_bar_j[m, j]
        b_vectors[j] = -2 * p_bar_j[:, j]
        
        # A_j[a, b] = E[p_a(x)^T p_b(x) | y=j]
        for a in range(M):
            for b in range(M):
                # pa: shape (num_samples_j, K)
                pa = class_preds[a, :, :]
                # pb: shape (num_samples_j, K)
                pb = class_preds[b, :, :]
                
                # Compute dot product for each sample
                # 'nk,nk->n' means: (N,K) * (N,K) -> sum over K -> (N,)
                inner_products = np.einsum('nk,nk->n', pa, pb)
            
                # Average over samples
                A_matrices[j, a, b] = np.mean(inner_products)
                
    return A_matrices, b_vectors


def calculate_risk(w, A_j, b_j):
    """
    Calculates the class-conditional risk r(w, y_j) = w^T A_j w + b_j^T w + c_j
    """
    c_j = 1.0  # From the paper, c_j = 1
    
    quadratic_term = w.T @ A_j @ w
    linear_term = b_j.T @ w
    
    risk = quadratic_term + linear_term + c_j
    return risk


def compute_worst_case_q(r_vector, q_s, kappa):
    """
    Computes the worst-case distribution q* (KL divergence version)
    """
    if kappa == 0.0 or np.isinf(kappa):
        # This handles the limiting cases mentioned in the appendix
        # k -> 0: q* concentrates on max_j r_j
        # k -> inf: q* = q_s
        if kappa == 0.0:
            q_star = np.zeros_like(q_s)
            q_star[np.argmax(r_vector)] = 1.0
            return q_star
        if np.isinf(kappa):
            return q_s
    
    # Use stability trick (r_max cancels out)
    r_max = np.max(r_vector)
    exp_terms = np.exp((r_vector - r_max) / kappa)
    
    numerator = q_s * exp_terms
    denominator = np.sum(numerator)
    
    if denominator == 0:
        # Handle underflow if all terms are somehow zero
        return q_s
        
    q_star = numerator / denominator
    return q_star


def solve_k_series(qs, r_values, tau, order=1):
    qs = np.array(qs)
    r_values = np.array(r_values)
    
    # Handle degenerate case (zero variance)
    R_source = np.sum(qs * r_values)
    R_worst = np.max(r_values)
    if tau <= R_source:
        return np.inf
    if tau >= R_worst:
        return 0.0
    
    max_moment = order + 1  
    
    # Compute raw moments m_p = sum qs * r^p for p=1 to max_moment
    m = np.zeros(max_moment + 1)
    for p in range(1, max_moment + 1):
        m[p] = np.sum(qs * r_values ** p)
    
    # Compute cumulants using recurrence
    kappa = np.zeros(max_moment + 1)
    kappa[1] = m[1]
    for n in range(2, max_moment + 1):
        s = 0.0
        for k in range(1, n):
            binom_coeff = math.comb(n - 1, k - 1)
            s += binom_coeff * kappa[k] * m[n - k]
        kappa[n] = m[n] - s
    
    # Compute a_m = kappa_m / m!
    a = np.zeros(max_moment + 1)
    for mm in range(1, max_moment + 1):
        a[mm] = kappa[mm] / math.factorial(mm)
    
    # Handle zero variance
    if np.isclose(a[2], 0.0):
        return 0.0
    
    delta_tau = tau - a[1]  # tau - mu1
    
    if delta_tau <= 0:
        return np.inf
    
    # Now compute c_n using the recurrence
    c = np.zeros(order + 1)
    c[1] = 1.0 / a[2]
    
    # Initialize S_poly (coefficients of S, index k for u^k)
    S_poly = np.zeros(order + 1)
    S_poly[1] = c[1]
    
    for n in range(2, order + 1):
        # Rebuild powers up to m=n with current S_poly (up to degree n-1)
        powers = [None] * (n + 1)
        powers[0] = np.zeros(order + 1)
        powers[0][0] = 1.0
        powers[1] = S_poly.copy()
        for mm in range(2, n + 1):
            powers[mm] = np.convolve(powers[mm - 1], S_poly)[:order + 1]
        
        # Compute sum_term = sum_{m=2}^n a[m+1] * [u^n] S^m
        sum_term = 0.0
        for m in range(2, n + 1):
            if m + 1 > max_moment:
                continue  # a[m+1]=0 if beyond computed
            sum_term += a[m + 1] * powers[m][n]
        
        c[n] = -sum_term / a[2]
        
        # Update S_poly with new c[n]
        S_poly[n] = c[n]
    
    # Compute S approximation
    S_approx = 0.0
    for n in range(1, order + 1):
        S_approx += c[n] * (delta_tau ** n)
    
    if S_approx <= 0:
        # Safeguard against invalid approximation
        print("Warning: S_approx <= 0, returning 0 for kappa.")
        return 0.0
    
    kappa = 1.0 / S_approx
    return kappa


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


def solve_adversarial_weights(A_matrices, b_vectors, q_star, M, K):
    """
    Solve: min_w sum_{j=1}^K q*_j * r(w, y_j)
    """
    # Construct adversarially-weighted matrices
    A_adv = np.zeros((M, M))
    b_adv = np.zeros(M)
    
    for j in range(K):
        A_adv += q_star[j] * A_matrices[j]
        b_adv += q_star[j] * b_vectors[j]
    
    # Set up optimization
    w_opt = cp.Variable(M)
    # The constant term (sum_j q*_j * c_j) doesn't affect the argmin, so we can omit it.
    objective = cp.Minimize(cp.quad_form(w_opt, A_adv) + b_adv @ w_opt)
    constraints = [cp.sum(w_opt) == 1, w_opt >= 0]
    
    # Solve
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve()
    except cp.error.SolverError:
        print("Warning: Solver (OSQP) failed. Trying SCS.")
        problem.solve(solver='SCS')

    if w_opt.value is None:
        print("FATAL ERROR: CVXPY could not solve the QP subproblem.")
        return np.full(M, 1.0/M), np.inf # Return uniform as fallback
        
    return w_opt.value, problem.value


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


class DROEnsembleWeighting:
    """
    Distributionally Robust Optimization for Ensemble Weighting
    
    This class implements Group DRO adapted for ensemble weighting, where each class 
    is treated as a group. The method learns robust ensemble weights that perform 
    well across different class distributions.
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

    # --- 2. Compute Moments (from TRAIN data) ---
    print("--- 2. Computing Risk Moments (A, b) from TRAIN data ---")
    A_matrices, b_vectors = compute_moments(train_predictions, train_labels, M, K)
    print(f"Computed A_matrices with shape (K, M, M): {A_matrices.shape}")
    print(f"Computed b_vectors with shape (K, M): {b_vectors.shape}\n")

    # --- 3. Risk Calculation (using TRAIN data) ---
    print("--- 3. Risk Calculation (using TRAIN data) ---")
    w_example = np.full(M, 1.0 / M)
    print(f"Using example uniform weight vector w = {np.round(w_example, 3)}")

    counts = np.bincount(train_labels, minlength=K)
    print(f"TRAIN Class counts: {counts}")
    
    if N_train == 0:
        print("FATAL ERROR: No samples in training set (N_train=0).")
        sys.exit(1)
        
    q_s = counts / N_train # This is our Source Distribution
    print(f"Source distribution q_s (from train set) = {np.round(q_s, 3)}")

    # Calculate the class-conditional risk r(w, y_j) for each class
    class_risks_example = np.array([
        calculate_risk(w_example, A_matrices[j], b_vectors[j]) for j in range(K)
    ])
    for j, risk in enumerate(class_risks_example):
        print(f"   Class-conditional risk for class {j}: r(w, y_{j}) = {risk:.4f}")

    R_source_example = np.sum(q_s * class_risks_example)
    R_worst_example = np.max(class_risks_example)
    print(f"Total risk on source distribution: R(w, q_s) = {R_source_example:.4f}")
    print(f"Worst-case risk (max_j r_j):   R_worst(w) = {R_worst_example:.4f}")

    # Calculate Initial Accuracy on TRAIN set
    initial_accuracy_train = calculate_accuracy(w_example, train_predictions, train_labels)
    print(f"Accuracy with uniform weights (on TRAIN):   {initial_accuracy_train * 100:.2f}%")
    # Calculate Initial Accuracy on TEST POOL (for reference)
    initial_accuracy_pool = calculate_accuracy(w_example, test_pool_predictions, test_pool_labels)
    print(f"Accuracy with uniform weights (on POOL):    {initial_accuracy_pool * 100:.2f}%\n")

    # --- 3.5. Training ERM Baseline (from TRAIN data) ---
    print("--- 3.5. Training ERM Baseline (from TRAIN data) ---")
    # "Train" ERM by solving the QP against the *source* distribution q_s
    w_erm, _ = solve_adversarial_weights(
        A_matrices, b_vectors, q_s, M, K
    )
    print(f"Found ERM weights w_erm = {np.round(w_erm, 4)}")
    erm_class_risks = np.array([calculate_risk(w_erm, A_matrices[j], b_vectors[j]) for j in range(K)])
    erm_source_risk = np.sum(q_s * erm_class_risks)
    print(f"ERM source risk (R(w_erm, q_s)) = {erm_source_risk:.4f}\n")

    # --- 4. Training DRO Ensemble Weights ---
    print("--- 4. Training DRO Ensemble Weights ---")
    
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
    print(f"DRO Accuracy (on POOL):  {dro_acc_pool * 100:.2f}%\n")

    # --- 5. Set Algorithm Parameters for Robust Optimization ---
    tau_dynamic = R_source_example + 0.2 * (R_worst_example - R_source_example)
    T = 100  # Maximum number of iterations
    tau = tau_dynamic # Aspiration level
    epsilon_conv = 1e-6 # Convergence tolerance
    
    print(f"--- 5. Algorithm Parameters ---")
    print(f"Valid τ range for initial w: [{R_source_example:.4f}, {R_worst_example:.4f}]")
    print(f"Setting dynamic tau = {tau:.4f}")
    print(f"Max iterations T = {T}")
    print(f"Convergence tolerance = {epsilon_conv}\n")
    
    # --- 6. Implement Full Algorithm 2 (Iterative Solution) ---
    print("--- 6. Starting Robust Satisficing Optimization (using TRAIN data) ---")
    
    w_t = np.full(M, 1.0 / M) # w_0: Initial ensemble weights (uniform)
    kappa_t = np.inf # Initialize fragility
    
    print(f"Initial weights w_0 = {np.round(w_t, 3)}")
    print(f"Source dist q_s = {np.round(q_s, 3)}")
    print(f"Aspiration tau = {tau}\n")

    for t in range(T):
        print(f"--- Iteration {t} ---")
        class_risks_t = np.array([
            calculate_risk(w_t, A_matrices[j], b_vectors[j]) for j in range(K)
        ])
        print(f"   Class Risks r_t: {np.round(class_risks_t, 4)}")
        R_source_t = np.sum(q_s * class_risks_t)
        R_worst_t = np.max(class_risks_t)
        print(f"   Current Risk: R_source={R_source_t:.4f}, R_worst={R_worst_t:.4f}")
        kappa_t = solve_k_series(q_s, class_risks_t, tau, order=4)
        
        if kappa_t is None:
            print("   Error: Could not solve for kappa. Stopping.")
            break
        elif np.isinf(kappa_t):
            print(f"   Info: tau ({tau:.4f}) is below source risk ({R_source_t:.4f}).")
        elif kappa_t == 0.0:
            print(f"   Info: tau ({tau:.4f}) is at or above worst-case risk ({R_worst_t:.4f}).")
            
        print(f"   Solved Fragility κ_t = {kappa_t:.6f}")
        q_star_t = compute_worst_case_q(class_risks_t, q_s, kappa_t)
        print(f"   Worst-case q*_t = {np.round(q_star_t, 4)}")
        w_t_plus_1, problem_value = solve_adversarial_weights(
            A_matrices, b_vectors, q_star_t, M, K
        )
        print(f"   New Weights w_{t+1} = {np.round(w_t_plus_1, 4)}")
        weight_change = np.linalg.norm(w_t_plus_1 - w_t)
        print(f"   Weight change ||w_t+1 - w_t|| = {weight_change:.2e}")
        if weight_change < epsilon_conv:
            print(f"\nConvergence reached in {t+1} iterations.")
            w_t = w_t_plus_1
            break
        w_t = w_t_plus_1
        if t == T - 1:
            print(f"\nMaximum iterations ({T}) reached.")

    print("\n--- Optimization Finished ---")
    w_robust = w_t # Rename for clarity
    print(f"Final Robust Weights w_robust = {np.round(w_robust, 4)}")
    
    final_risks = np.array([
            calculate_risk(w_robust, A_matrices[j], b_vectors[j]) for j in range(K)
    ])
    final_R_source = np.sum(q_s * final_risks)
    print(f"Final Source Risk (on train):   {final_R_source:.4f}")
    
    # --- Calculate Final Accuracy on TRAIN and TEST POOL ---
    final_acc_train = calculate_accuracy(w_robust, train_predictions, train_labels)
    final_acc_pool = calculate_accuracy(w_robust, test_pool_predictions, test_pool_labels)
    print(f"Final Accuracy (on TRAIN): {final_acc_train * 100:.2f}%")
    print(f"Final Accuracy (on POOL):  {final_acc_pool * 100:.2f}%")

    # ============================================================================
    # COMPREHENSIVE COMPARISON
    # ============================================================================

    print("\n" + "=" * 70)
    print("COMPREHENSIVE ENSEMBLE WEIGHTING COMPARISON")
    print("=" * 70)

    weights_to_test = {
        'Uniform': np.full(M, 1.0 / M),
        'Accuracy-Based': get_accuracy_weights(train_predictions, train_labels, M),
        'ERM (Source Min)': w_erm,
        'DRO (Group DRO)': w_dro,
        'Robust (Your Method)': w_robust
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
    print("\n--- Label Shift Robustness Testing ---")
    
    shift_types = ['concentrate']
    magnitudes = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    n_trials = 5
    TEST_SET_SIZE = 400
    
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
    plt.savefig('comprehensive_ensemble_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved figure: comprehensive_ensemble_comparison.png")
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
    print("COMPREHENSIVE ENSEMBLE COMPARISON COMPLETE")
    print("=" * 70)