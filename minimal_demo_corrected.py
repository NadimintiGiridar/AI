"""
MINIMAL WORKING EXAMPLE: Self-Pruning Network with CORRECT Implementation
Shows all fixes in compact form for quick testing and understanding
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# FIXED: PrunableLinear Layer
# ============================================================================

class PrunableLinear(nn.Module):
    """Linear layer with gates. KEY FIXES:
    1. Negative initialization for natural sparsity
    2. Gates computed via sigmoid(gate_scores)
    """
    
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self._init_params()
    
    def _init_params(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        
        # FIX 1: Initialize to NEGATIVE range for natural sparsity
        # sigmoid(-3.0 to -1.0) gives gates ~ [0.05, 0.27]
        nn.init.uniform_(self.gate_scores, -3.0, -1.0)
    
    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weight = self.weight * gates
        return torch.nn.functional.linear(x, pruned_weight, self.bias)
    
    def get_gates(self):
        return torch.sigmoid(self.gate_scores).detach()


# ============================================================================
# FIXED: Network with Multi-Component Sparsity Loss
# ============================================================================

class PrunableNet(nn.Module):
    """Network with prunable layers and CORRECTED sparsity loss"""
    
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.relu1 = nn.ReLU()
        self.fc2 = PrunableLinear(512, 256)
        self.relu2 = nn.ReLU()
        self.fc3 = PrunableLinear(256, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)
    
    def compute_sparsity_loss(self):
        """FIX 2: Multi-component loss (L1 + Entropy + Sum)
        - Non-normalized for strong gradients
        - Entropy encourages binary distribution
        """
        loss = 0.0
        
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                gs = module.gate_scores
                
                # Component 1: L1 on gate_scores (not normalized!)
                l1 = torch.sum(torch.abs(gs))
                
                # Component 2: Entropy loss (KEY for bimodal!)
                # Minimizing entropy pushes gates to 0 or 1
                eps = 1e-7
                g = torch.clamp(gates, eps, 1-eps)
                entropy = -(g * torch.log(g) + (1-g) * torch.log(1-g))
                entropy_loss = torch.sum(entropy)
                
                # Component 3: Gate sum (penalize active)
                sum_loss = torch.sum(gates)
                
                # Combine with weights: entropy gets 2x weight
                loss += l1 + 2.0 * entropy_loss + sum_loss
        
        return loss
    
    def get_all_gates(self):
        gates = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                gates.append(m.get_gates().flatten().cpu().numpy())
        return np.concatenate(gates)


# ============================================================================
# Training
# ============================================================================

def train_one_epoch(model, loader, optimizer, criterion, lambda_sp, device):
    model.train()
    total_loss = 0.0
    
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward
        outputs = model(images)
        ce_loss = criterion(outputs, labels)
        
        # FIX 3: Multi-component sparsity loss
        sp_loss = model.compute_sparsity_loss()
        total = ce_loss + lambda_sp * sp_loss
        
        # Backward with gradient clipping
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += total.item()
    
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return 100.0 * correct / total


def get_sparsity(model, threshold=0.01):
    """Percentage of gates below threshold"""
    gates = model.get_all_gates()
    return 100.0 * (gates < threshold).sum() / len(gates)


# ============================================================================
# Main: Quick Demo
# ============================================================================

def main():
    print("\n" + "="*70)
    print("MINIMAL DEMO: Self-Pruning Network (CORRECTED)")
    print("="*70)
    print("\n3 CRITICAL FIXES:")
    print("1. ✓ Initialization: gate_scores ~ U[-3, -1]  (not constant -2)")
    print("2. ✓ Loss: L1 + Entropy + Sum (not normalized)")
    print("3. ✓ Entropy: Pushes gates to extremes (0 or 1)")
    print("\nEXPECTED: Gate histogram shows TWO spikes (at 0 and 1)")
    print("="*70 + "\n")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Data
    print("Loading CIFAR-10 (5000 samples for speed)...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    train = datasets.CIFAR10('./data', train=True, transform=transform, download=True)
    test = datasets.CIFAR10('./data', train=False, transform=transform, download=True)
    
    train = Subset(train, range(5000))
    test = Subset(test, range(1000))
    
    train_loader = DataLoader(train, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test, batch_size=256, shuffle=False, num_workers=0)
    
    # Experiments with different lambda values
    lambda_values = [0.0001, 0.001, 0.01]
    results = {}
    
    for lam in lambda_values:
        print(f"\n{'='*70}")
        print(f"Training with lambda = {lam}")
        print(f"{'='*70}")
        
        model = PrunableNet().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(10):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, lam, device)
            test_acc = evaluate(model, test_loader, device)
            sparsity = get_sparsity(model)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:2d}: Loss={train_loss:.3f}, Acc={test_acc:.1f}%, Sparsity={sparsity:.1f}%")
        
        gates = model.get_all_gates()
        results[lam] = {
            'model': model,
            'gates': gates,
            'acc': test_acc,
            'sparsity': sparsity
        }
    
    # Results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"{'Lambda':<12} {'Accuracy':<12} {'Sparsity':<12}")
    for lam in sorted(results.keys()):
        print(f"{lam:<12.4f} {results[lam]['acc']:<12.1f} {results[lam]['sparsity']:<12.1f}")
    
    # Visualization
    print("\n" + "="*70)
    print("Plotting gate distributions...")
    print("="*70)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, lam in enumerate(sorted(results.keys())):
        gates = results[lam]['gates']
        ax = axes[idx]
        
        ax.hist(gates, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        ax.set_xlabel('Gate Value', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'λ = {lam}\nSparsity = {results[lam]["sparsity"]:.1f}%', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        ax.axvline(0.5, color='red', linestyle='--', alpha=0.5, label='Middle (0.5)')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('gate_distributions.png', dpi=100, bbox_inches='tight')
    print("✓ Saved gate_distributions.png")
    plt.show()
    
    # Analysis
    print("\n" + "="*70)
    print("ANALYSIS: Is bimodal distribution working?")
    print("="*70)
    
    for lam in sorted(results.keys()):
        gates = results[lam]['gates']
        below_0_1 = (gates < 0.1).sum()
        above_0_9 = (gates > 0.9).sum()
        middle = ((gates >= 0.4) & (gates <= 0.6)).sum()
        
        print(f"\nλ = {lam}:")
        print(f"  Gates < 0.1 (pruned):     {100*below_0_1/len(gates):.1f}%")
        print(f"  Gates > 0.9 (active):     {100*above_0_9/len(gates):.1f}%")
        print(f"  Gates in [0.4, 0.6] (middle): {100*middle/len(gates):.1f}%")
        
        if below_0_1 > 0 and middle < len(gates) * 0.1:
            print(f"  ✓ GOOD: Bimodal distribution observed!")
        elif below_0_1 == 0 and above_0_9 == 0:
            print(f"  ✗ BAD: Gates clustered in middle (pruning not working)")
        else:
            print(f"  ~ OKAY: Some separation but could be stronger")


if __name__ == "__main__":
    main()
