"""
Self-Pruning Neural Network with Learnable Gates on CIFAR-10
DEMO VERSION - Reduced epochs for faster execution
Implementation of dynamic weight pruning during training using learnable gates.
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
    """
    
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Weight parameter
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Bias parameter
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores parameter (initialized to encourage initial activity)
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        # Initialize parameters
        self._initialize_parameters()
    
    def _initialize_parameters(self):
        """Initialize weight, bias, and gate_scores."""
        # Xavier uniform initialization for weights
        nn.init.xavier_uniform_(self.weight)
        
        # Zero initialization for bias
        nn.init.zeros_(self.bias)
        
        # Initialize gate_scores to high positive values (gates initially active)
        nn.init.constant_(self.gate_scores, 2.0)
    
    def forward(self, x):
        """
        Forward pass with gated weights.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
        
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        # Compute gates: sigmoid(gate_scores) ∈ (0, 1)
        gates = torch.sigmoid(self.gate_scores)
        
        # Apply gates to weights: pruned_weights = weight * gates
        pruned_weights = self.weight * gates
        
        # Linear transformation: y = x @ pruned_weights.T + bias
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
        return 100.0 * pruned_count / total_count
    
    def get_gate_values(self):
        """Return gate values for visualization."""
        return torch.sigmoid(self.gate_scores).detach()


# ============================================================================
# 2. PRUNABLE NEURAL NETWORK
# ============================================================================

class PrunableNet(nn.Module):
    """
    Simple neural network using PrunableLinear layers.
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
        # Flatten image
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
        Compute sparsity loss = sum of all gate activations.
        Encourages gates to be small (near 0), which promotes pruning.
        """
        sparsity_loss = 0.0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                sparsity_loss += gates.sum()
        return sparsity_loss
    
    def get_overall_sparsity(self, threshold=1e-2):
        """Compute overall network sparsity."""
        total_pruned = 0
        total_weights = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                total_pruned += (gates < threshold).sum().item()
                total_weights += gates.numel()
        return 100.0 * total_pruned / total_weights if total_weights > 0 else 0.0
    
    def get_gate_histograms(self):
        """Collect all gate values from all layers."""
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().flatten()
                all_gates.extend(gates)
        return np.array(all_gates)


# ============================================================================
# 3. DATA LOADING (Demo: Use subset for faster training)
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
    Train for one epoch.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer (Adam)
        criterion: Loss function (CrossEntropyLoss)
        lambda_sparsity: Weight for sparsity loss
        device: torch.device (cuda or cpu)
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Compute loss
        ce_loss = criterion(outputs, labels)
        sparsity_loss = model.compute_sparsity_loss()
        total_loss_batch = ce_loss + lambda_sparsity * sparsity_loss
        
        # Backward pass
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
        Accuracy percentage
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
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, 
                                lambda_sparsity, device)
        
        # Evaluate
        test_acc = evaluate(model, test_loader, device)
        sparsity = model.get_overall_sparsity()
        
        history['train_loss'].append(train_loss)
        history['test_accuracy'].append(test_acc)
        history['sparsity'].append(sparsity)
        
        print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, "
              f"Accuracy={test_acc:.2f}%, Sparsity={sparsity:.2f}%")
    
    # Final metrics
    final_accuracy = history['test_accuracy'][-1]
    final_sparsity = history['sparsity'][-1]
    
    print(f"Final: Accuracy={final_accuracy:.2f}%, Sparsity={final_sparsity:.2f}%")
    
    return history, final_accuracy, final_sparsity


# ============================================================================
# 5. EXPERIMENTS WITH DIFFERENT LAMBDA VALUES
# ============================================================================

def run_experiments(train_loader, test_loader, lambda_values, 
                   num_epochs=5, device='cpu'):
    """
    Run training experiments with different lambda sparsity values.
    
    Args:
        train_loader: Training data loader
        test_loader: Test data loader
        lambda_values: List of lambda values to experiment with
        num_epochs: Number of epochs per experiment
        device: torch.device (cuda or cpu)
    
    Returns:
        Dictionary with results for each lambda
    """
    results = {}
    
    for lambda_val in lambda_values:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: lambda = {lambda_val}")
        print(f"{'='*60}")
        
        # Create fresh model
        model = PrunableNet()
        
        # Train
        history, final_accuracy, final_sparsity = train_model(
            model, train_loader, test_loader, 
            lambda_sparsity=lambda_val, num_epochs=num_epochs, device=device
        )
        
        results[lambda_val] = {
            'model': model,
            'history': history,
            'final_accuracy': final_accuracy,
            'final_sparsity': final_sparsity
        }
    
    return results


# ============================================================================
# 6. VISUALIZATION
# ============================================================================

def plot_gate_histogram(model, lambda_val, save_path=None):
    """
    Plot histogram of gate values for the model.
    
    Args:
        model: Trained model
        lambda_val: Lambda value used for training
        save_path: Optional path to save figure
    """
    gates = model.get_gate_histograms()
    
    plt.figure(figsize=(10, 6))
    plt.hist(gates, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    plt.xlabel('Gate Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distribution of Gate Values (λ={lambda_val})', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    print("\n✓ Gate value histogram displayed")
    plt.show()


def plot_experiment_results(results, save_path=None):
    """
    Plot comparison of accuracies and sparsities across different lambda values.
    
    Args:
        results: Dictionary with results from all experiments
        save_path: Optional path to save figure
    """
    lambdas = sorted(results.keys())
    accuracies = [results[lam]['final_accuracy'] for lam in lambdas]
    sparsities = [results[lam]['final_sparsity'] for lam in lambdas]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    ax1.plot(lambdas, accuracies, 'o-', linewidth=2, markersize=8, color='steelblue')
    ax1.set_xlabel('Lambda (Sparsity Weight)', fontsize=12)
    ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy vs Sparsity Weight', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    # Sparsity plot
    ax2.plot(lambdas, sparsities, 's-', linewidth=2, markersize=8, color='coral')
    ax2.set_xlabel('Lambda (Sparsity Weight)', fontsize=12)
    ax2.set_ylabel('Network Sparsity (%)', fontsize=12)
    ax2.set_title('Network Sparsity vs Sparsity Weight', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    print("\n✓ Experiment results plot displayed")
    plt.show()


def print_results_table(results):
    """
    Print results in a nicely formatted table.
    
    Args:
        results: Dictionary with results from all experiments
    """
    print("\n" + "="*70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*70)
    print(f"{'Lambda':<15} {'Accuracy (%)':<20} {'Sparsity (%)':<20}")
    print("-"*70)
    
    for lambda_val in sorted(results.keys()):
        acc = results[lambda_val]['final_accuracy']
        sparsity = results[lambda_val]['final_sparsity']
        print(f"{lambda_val:<15.5f} {acc:<20.2f} {sparsity:<20.2f}")
    
    print("="*70)


# ============================================================================
# 7. MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data (using subset for faster demo)
    print("\nLoading CIFAR-10 dataset (using subset for faster training)...")
    train_loader, test_loader = get_cifar10_loaders(batch_size=256, use_subset=True, subset_size=5000)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Define lambda values for experiments
    lambda_values = [0.001, 0.01, 0.1]
    
    # Run experiments (5 epochs each for demo)
    print("\n" + "="*70)
    print("STARTING EXPERIMENTS WITH DIFFERENT SPARSITY WEIGHTS")
    print("="*70)
    
    results = run_experiments(train_loader, test_loader, lambda_values, 
                            num_epochs=5, device=device)
    
    # Print results table
    print_results_table(results)
    
    # Find best model (highest accuracy)
    best_lambda = max(results.keys(), 
                     key=lambda x: results[x]['final_accuracy'])
    best_model = results[best_lambda]['model']
    
    print(f"\nBest model found with lambda = {best_lambda}")
    print(f"Best Accuracy: {results[best_lambda]['final_accuracy']:.2f}%")
    print(f"Best Sparsity: {results[best_lambda]['final_sparsity']:.2f}%")
    
    # Visualization
    print("\nGenerating visualizations...")
    
    # Plot experiment results
    plot_experiment_results(results)
    
    # Plot gate histogram for best model
    plot_gate_histogram(best_model, best_lambda)
    
    print("\n✅ All experiments completed successfully!")
    print("\nNOTE: This is a DEMO version with reduced dataset and epochs.")
    print("For full training, use self_pruning_network.py with full CIFAR-10 dataset.")


if __name__ == '__main__':
    main()
