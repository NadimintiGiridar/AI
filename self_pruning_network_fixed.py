"""
Self-Pruning Neural Network with Learnable Gates on CIFAR-10
CORRECTED VERSION - Proper gate initialization and sparsity loss scaling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time


# ============================================================================
# 1. CUSTOM PRUNABLE LINEAR LAYER
# ============================================================================

class PrunableLinear(nn.Module):
    """
    Linear layer with learnable gates for dynamic weight pruning.
    
    Each weight has an associated gate that controls whether it's active.
    Gates are learned during training via sigmoid(gate_scores).
    Pruned weights (gates ≈ 0) contribute 0 to the computation.
    """
    
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Weight parameter (learnable)
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Bias parameter (learnable)
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores parameter (learnable)
        # These will be passed through sigmoid to get gate values in [0, 1]
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Initialize parameters
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        """Initialize weight, bias, and gate_scores."""
        # Xavier uniform initialization for weights
        nn.init.xavier_uniform_(self.weight)
        
        # Zero initialization for bias
        nn.init.zeros_(self.bias)
        
        # CRITICAL FIX: Initialize gate_scores to NEGATIVE values
        # sigmoid(-1.5) ≈ 0.18, giving room for pruning from the start
        # This allows the sparsity loss to have immediate effect
        nn.init.constant_(self.gate_scores, -1.5)
    
    def forward(self, x):
        """
        Forward pass with gated weights.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
        
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        # Compute gates: sigmoid(gate_scores) ∈ (0, 1)
        # Values close to 0 = pruned weights
        # Values close to 1 = active weights
        gates = torch.sigmoid(self.gate_scores)
        
        # Apply gates to weights element-wise: pruned_weights = weight * gates
        pruned_weights = self.weight * gates
        
        # Linear transformation: output = input @ pruned_weights^T + bias
        output = torch.nn.functional.linear(x, pruned_weights, self.bias)
        
        return output
    
    def get_sparsity(self, threshold=1e-2):
        """
        Compute sparsity level (proportion of gates below threshold).
        
        Args:
            threshold: Gate value below which weights are considered pruned
        
        Returns:
            Sparsity percentage (0-100)
        """
        gates = torch.sigmoid(self.gate_scores)
        pruned_count = (gates < threshold).sum().item()
        total_count = gates.numel()
        sparsity = 100.0 * pruned_count / total_count
        return sparsity
    
    def get_gate_values(self):
        """Return gate values for visualization."""
        return torch.sigmoid(self.gate_scores).detach()


# ============================================================================
# 2. PRUNABLE NEURAL NETWORK
# ============================================================================

class PrunableNet(nn.Module):
    """
    Neural network using PrunableLinear layers.
    Architecture: Input -> FC1 -> ReLU -> FC2 -> ReLU -> FC3 -> Output
    """
    
    def __init__(self, input_dim=3072, hidden_dim1=512, hidden_dim2=256, num_classes=10):
        super(PrunableNet, self).__init__()
        
        self.fc1 = PrunableLinear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        
        self.fc2 = PrunableLinear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        
        self.fc3 = PrunableLinear(hidden_dim2, num_classes)
    
    def forward(self, x):
        """Forward pass through the network."""
        # Flatten image to 1D
        x = x.view(x.size(0), -1)
        
        # First hidden layer
        x = self.fc1(x)
        x = self.relu1(x)
        
        # Second hidden layer
        x = self.fc2(x)
        x = self.relu2(x)
        
        # Output layer
        x = self.fc3(x)
        
        return x
    
    def compute_sparsity_loss(self):
        """
        Compute sparsity loss.
        
        CRITICAL FIX: Scale the loss by dividing by total gates
        This ensures consistent loss magnitude across networks and prevents
        the sparsity loss from overwhelming the classification loss.
        
        Minimizing this loss encourages gate_scores to become negative,
        which makes gates (sigmoid values) approach 0.
        """
        sparsity_loss = 0.0
        total_gates = 0
        
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                sparsity_loss += gates.sum()
                total_gates += gates.numel()
        
        # Normalize by total number of gates for stable training
        if total_gates > 0:
            sparsity_loss = sparsity_loss / total_gates
        
        return sparsity_loss
    
    def get_overall_sparsity(self, threshold=1e-2):
        """
        Compute overall network sparsity.
        
        Sparsity = fraction of weights that are pruned (gates < threshold)
        """
        total_pruned = 0
        total_weights = 0
        
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_pruned += (gates < threshold).sum().item()
                total_weights += gates.numel()
        
        sparsity = 100.0 * total_pruned / total_weights if total_weights > 0 else 0.0
        return sparsity
    
    def get_gate_histograms(self):
        """Collect all gate values from all layers for visualization."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().flatten()
                all_gates.extend(gates)
        return np.array(all_gates)


# ============================================================================
# 3. DATA LOADING
# ============================================================================

def get_cifar10_loaders(batch_size=256, num_workers=0, use_subset=True, subset_size=5000):
    """
    Load CIFAR-10 dataset with standard normalization.
    
    Args:
        batch_size: Batch size for training and testing
        num_workers: Number of workers for data loading
        use_subset: Use subset for faster training (demo mode)
        subset_size: Size of training subset
    
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Normalization statistics for CIFAR-10
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    
    # Training transforms (with augmentation)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    
    # Load datasets
    train_dataset = datasets.CIFAR10(root='./data', train=True, 
                                     transform=train_transform, download=True)
    test_dataset = datasets.CIFAR10(root='./data', train=False, 
                                    transform=test_transform, download=True)
    
    # Use subset for faster training (demo mode)
    if use_subset:
        train_dataset = Subset(train_dataset, range(subset_size))
        test_dataset = Subset(test_dataset, range(subset_size // 5))
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader


# ============================================================================
# 4. TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model, train_loader, optimizer, criterion, lambda_sparsity, device):
    """
    Train for one epoch with classification + sparsity loss.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer (Adam)
        criterion: Loss function (CrossEntropyLoss)
        lambda_sparsity: Weight for sparsity loss term
        device: torch.device (cuda or cpu)
    
    Returns:
        Average training loss per sample
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Compute classification loss
        ce_loss = criterion(outputs, labels)
        
        # Compute sparsity loss (scaled to be comparable to CE loss)
        sparsity_loss = model.compute_sparsity_loss()
        
        # Total loss: classification + lambda * sparsity
        # With normalized sparsity_loss, lambda values like 0.1, 1.0 have clear effect
        total_loss_batch = ce_loss + lambda_sparsity * sparsity_loss
        
        # Backward pass and optimization
        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()
        
        # Accumulate loss
        total_loss += total_loss_batch.item() * images.size(0)
        total_samples += images.size(0)
    
    return total_loss / total_samples


def evaluate(model, test_loader, device):
    """
    Evaluate model on test set.
    
    Args:
        model: Neural network model
        test_loader: Test data loader
        device: torch.device (cuda or cpu)
    
    Returns:
        Accuracy percentage (0-100)
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100.0 * correct / total
    return accuracy


def train_model(model, train_loader, test_loader, lambda_sparsity, 
                num_epochs=5, learning_rate=0.001, device='cpu'):
    """
    Train model for multiple epochs.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        test_loader: Test data loader
        lambda_sparsity: Weight for sparsity loss
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: torch.device (cuda or cpu)
    
    Returns:
        Dictionary with training history and final metrics
    """
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    history = {
        'train_loss': [],
        'test_accuracy': [],
        'sparsity': []
    }
    
    print(f"\nTraining with lambda_sparsity = {lambda_sparsity}")
    print("-" * 50)
    
    for epoch in range(num_epochs):
        # Train one epoch
        train_loss = train_epoch(model, train_loader, optimizer, criterion, 
                                lambda_sparsity, device)
        
        # Evaluate on test set
        test_acc = evaluate(model, test_loader, device)
        sparsity = model.get_overall_sparsity()
        
        history['train_loss'].append(train_loss)
        history['test_accuracy'].append(test_acc)
        history['sparsity'].append(sparsity)
        
        print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, "
              f"Accuracy={test_acc:.2f}%, Sparsity={sparsity:.2f}%")
    
    print(f"Final: Accuracy={history['test_accuracy'][-1]:.2f}%, "
          f"Sparsity={history['sparsity'][-1]:.2f}%")
    
    return history


# ============================================================================
# 5. VISUALIZATION
# ============================================================================

def plot_gate_histogram(model, lambda_val, save_path=None):
    """Plot histogram of gate values."""
    gates = model.get_gate_histograms()
    
    plt.figure(figsize=(10, 6))
    plt.hist(gates, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Gate Value')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Gate Values (λ = {lambda_val})')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def plot_experiment_results(results_dict, save_path=None):
    """Plot accuracy and sparsity vs lambda."""
    lambdas = list(results_dict.keys())
    accuracies = [results_dict[l]['final_accuracy'] for l in lambdas]
    sparsities = [results_dict[l]['final_sparsity'] for l in lambdas]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy vs Lambda
    ax1.plot(lambdas, accuracies, marker='o', linewidth=2, markersize=8, color='blue')
    ax1.set_xlabel('Lambda (Sparsity Weight)')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy vs Lambda')
    ax1.grid(True, alpha=0.3)
    
    # Sparsity vs Lambda
    ax2.plot(lambdas, sparsities, marker='s', linewidth=2, markersize=8, color='red')
    ax2.set_xlabel('Lambda (Sparsity Weight)')
    ax2.set_ylabel('Network Sparsity (%)')
    ax2.set_title('Sparsity vs Lambda')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def print_results_table(results_dict):
    """Print results in a formatted table."""
    print("\n" + "="*70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*70)
    print(f"{'Lambda':<15} {'Accuracy (%)':<20} {'Sparsity (%)':<20}")
    print("-"*70)
    
    for lambda_val in sorted(results_dict.keys()):
        accuracy = results_dict[lambda_val]['final_accuracy']
        sparsity = results_dict[lambda_val]['final_sparsity']
        print(f"{lambda_val:<15.5f} {accuracy:<20.2f} {sparsity:<20.2f}")
    
    print("="*70)
    
    # Find best model
    best_lambda = max(results_dict.keys(), 
                      key=lambda x: results_dict[x]['final_accuracy'])
    print(f"\nBest model found with lambda = {best_lambda}")
    print(f"Best Accuracy: {results_dict[best_lambda]['final_accuracy']:.2f}%")
    print(f"Best Sparsity: {results_dict[best_lambda]['final_sparsity']:.2f}%")


# ============================================================================
# 6. MAIN EXPERIMENTS
# ============================================================================

def run_experiments(num_epochs=5, learning_rate=0.001, use_subset=True, 
                    subset_size=5000, lambda_values=None):
    """
    Run experiments with different lambda values.
    
    Args:
        num_epochs: Number of training epochs per experiment
        learning_rate: Learning rate for optimizer
        use_subset: Use subset for faster training
        subset_size: Size of training subset
        lambda_values: List of lambda values to experiment with
    
    Returns:
        Dictionary with results for each lambda value
    """
    if lambda_values is None:
        # CRITICAL FIX: Use larger lambda values to see visible sparsity
        # With normalized sparsity_loss, these values have stronger effect
        lambda_values = [0.1, 1.0, 10.0]
    
    # Device selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print(f"\nLoading CIFAR-10 dataset (using subset for faster training)...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=256, 
        use_subset=use_subset, 
        subset_size=subset_size
    )
    print(f"Train samples: {len(train_loader.dataset)}, "
          f"Test samples: {len(test_loader.dataset)}")
    
    results = {}
    
    print("\n" + "="*70)
    print("STARTING EXPERIMENTS WITH DIFFERENT SPARSITY WEIGHTS")
    print("="*70)
    
    for lambda_val in lambda_values:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT: lambda = {lambda_val}")
        print(f"{'='*70}")
        
        # Create fresh model
        model = PrunableNet()
        
        # Train model
        history = train_model(model, train_loader, test_loader, lambda_val,
                            num_epochs=num_epochs, learning_rate=learning_rate,
                            device=device)
        
        # Store results
        results[lambda_val] = {
            'final_accuracy': history['test_accuracy'][-1],
            'final_sparsity': history['sparsity'][-1],
            'history': history,
            'model': model
        }
        
        # Visualize gates for this experiment
        plot_gate_histogram(model, lambda_val)
    
    # Print results table
    print_results_table(results)
    
    # Plot comparison
    print("\nGenerating comparison plots...")
    plot_experiment_results(results)
    print("✓ Experiment results plot displayed")
    
    print("\n✅ All experiments completed successfully!")
    print("\nKey observations:")
    print("- Sparsity should INCREASE as lambda increases")
    print("- There should be an accuracy-sparsity tradeoff")
    print("- Higher lambda → more pruning → lower weights involved")
    
    return results


# ============================================================================
# 7. MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("Self-Pruning Neural Network - Fixed Version")
    print("=" * 70)
    
    # Run experiments with corrected implementation
    results = run_experiments(
        num_epochs=10,           # More epochs to see sparsity emerge
        learning_rate=0.001,
        use_subset=True,
        subset_size=5000,
        lambda_values=[0.1, 1.0, 10.0]  # Larger lambdas for visible effect
    )
