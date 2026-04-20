"""
QUICK REFERENCE & USAGE GUIDE
Self-Pruning Neural Network Project
"""

# ==============================================================================
# QUICK START
# ==============================================================================

# 1. Fast Demo (5 epochs, 5K samples, ~3-5 min)
#    python self_pruning_network_demo.py

# 2. Full Training (20 epochs, 50K samples, ~1-2 hours on CPU)
#    python self_pruning_network.py

# 3. Custom Training Script
#    See examples below ↓


# ==============================================================================
# EXAMPLE 1: Basic Usage
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet, get_cifar10_loaders, train_model

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create model
model = PrunableNet()

# Load data
train_loader, test_loader = get_cifar10_loaders(batch_size=128)

# Train with custom settings
history, accuracy, sparsity = train_model(
    model,
    train_loader,
    test_loader,
    lambda_sparsity=0.01,
    num_epochs=10,
    learning_rate=0.001,
    device=device
)

print(f"Final Accuracy: {accuracy:.2f}%")
print(f"Final Sparsity: {sparsity:.2f}%")


# ==============================================================================
# EXAMPLE 2: Custom Experiments with Multiple Lambda Values
# ==============================================================================

import torch.optim as optim
import torch.nn as nn
from self_pruning_network_demo import PrunableNet, train_epoch, evaluate

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train_loader, test_loader = get_cifar10_loaders(batch_size=256)

lambda_values = [0.0001, 0.001, 0.01, 0.1, 1.0]
results = {}

for lam in lambda_values:
    print(f"\n{'='*60}")
    print(f"Training with λ = {lam}")
    print(f"{'='*60}")
    
    model = PrunableNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(15):
        loss = train_epoch(model, train_loader, optimizer, criterion, lam, device)
        acc = evaluate(model, test_loader, device)
        sparsity = model.get_overall_sparsity()
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:2d}: Loss={loss:.4f}, Acc={acc:.1f}%, Sparsity={sparsity:.1f}%")
    
    results[lam] = {
        'accuracy': acc,
        'sparsity': sparsity,
        'model': model
    }


# ==============================================================================
# EXAMPLE 3: Analyzing Gate Distributions
# ==============================================================================

from self_pruning_network_demo import PrunableNet
import matplotlib.pyplot as plt
import numpy as np

model = PrunableNet()
# ... train model ...

# Get gate values
gates = model.get_gate_histograms()

# Analyze
print(f"Gate statistics:")
print(f"  Min: {gates.min():.4f}")
print(f"  Max: {gates.max():.4f}")
print(f"  Mean: {gates.mean():.4f}")
print(f"  Std: {gates.std():.4f}")

# Percentage of pruned weights (gate < 0.01)
pruning_percentage = 100 * (gates < 0.01).sum() / len(gates)
print(f"  Pruned weights (< 0.01): {pruning_percentage:.1f}%")

# Visualize
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(gates, bins=50, alpha=0.7)
plt.xlabel('Gate Value')
plt.ylabel('Frequency')
plt.title('Gate Value Distribution')
plt.axvline(0.01, color='r', linestyle='--', label='Pruning threshold (0.01)')
plt.legend()

plt.subplot(1, 2, 2)
cumsum = np.cumsum(np.sort(gates))
cumsum = cumsum / cumsum[-1]
plt.plot(np.sort(gates), cumsum)
plt.xlabel('Gate Value')
plt.ylabel('Cumulative Proportion')
plt.title('Cumulative Gate Distribution')
plt.axvline(0.01, color='r', linestyle='--', label='Pruning threshold')
plt.axhline(0.5, color='g', linestyle='--', alpha=0.5)
plt.legend()

plt.tight_layout()
plt.show()


# ==============================================================================
# EXAMPLE 4: Layer-wise Sparsity Analysis
# ==============================================================================

from self_pruning_network_demo import PrunableNet, PrunableLinear

model = PrunableNet()
# ... train model ...

print("\nLayer-wise Sparsity Analysis:")
print("-" * 50)

for name, module in model.named_modules():
    if isinstance(module, PrunableLinear):
        sparsity = module.get_sparsity(threshold=0.01)
        gates = module.get_gate_values()
        
        print(f"\n{name}:")
        print(f"  Sparsity: {sparsity:.2f}%")
        print(f"  Active weights: {(gates >= 0.01).sum().item()}/{gates.numel()}")
        print(f"  Gate range: [{gates.min():.4f}, {gates.max():.4f}]")


# ==============================================================================
# EXAMPLE 5: Save and Load Model
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet

# Save
model = PrunableNet()
# ... train model ...
torch.save(model.state_dict(), 'pruned_model.pth')

# Load
model = PrunableNet()
model.load_state_dict(torch.load('pruned_model.pth'))
model.eval()

# Evaluate
# ... run inference ...


# ==============================================================================
# EXAMPLE 6: Fine-tune Pruned Model
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet, get_cifar10_loaders, train_model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load pretrained model
model = PrunableNet().to(device)
model.load_state_dict(torch.load('pruned_model.pth'))

# Fine-tune with DIFFERENT lambda (e.g., 0.001 for stability)
train_loader, test_loader = get_cifar10_loaders()

history, acc, sparsity = train_model(
    model,
    train_loader,
    test_loader,
    lambda_sparsity=0.001,  # Smaller value for fine-tuning
    num_epochs=5,           # Just a few more epochs
    learning_rate=0.0001,   # Lower learning rate
    device=device
)

print(f"Fine-tuned Accuracy: {acc:.2f}%")


# ==============================================================================
# EXAMPLE 7: Batch Prediction on New Data
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet
from torchvision import datasets, transforms

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = PrunableNet().to(device)
model.load_state_dict(torch.load('pruned_model.pth'))
model.eval()

# Load test data
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])
test_dataset = datasets.CIFAR10(root='./data', train=False, 
                               transform=test_transform, download=True)

# Make predictions
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

with torch.no_grad():
    for i in range(5):  # First 5 samples
        image, label = test_dataset[i]
        image = image.unsqueeze(0).to(device)
        
        output = model(image)
        predicted = output.argmax(1).item()
        
        print(f"True: {classes[label]}, Predicted: {classes[predicted]}")


# ==============================================================================
# EXAMPLE 8: Compare Pruned vs Non-pruned Model Size
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet

model = PrunableNet()

def count_parameters(model):
    """Count total parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_active_parameters(model, threshold=0.01):
    """Count effectively active parameters (gates > threshold)"""
    active = 0
    for module in model.modules():
        if hasattr(module, 'gate_scores'):
            gates = torch.sigmoid(module.gate_scores)
            active += (gates >= threshold).sum().item()
    return active

total_params = count_parameters(model)
active_params = count_active_parameters(model)

print(f"Total parameters: {total_params:,}")
print(f"Active parameters: {active_params:,}")
print(f"Compression: {100 * (1 - active_params/total_params):.1f}%")


# ==============================================================================
# EXAMPLE 9: Hardware-specific Optimization
# ==============================================================================

import torch
from self_pruning_network_demo import PrunableNet, get_cifar10_loaders

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Optimize for device
if device.type == 'cuda':
    # GPU settings
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    batch_size = 256
    num_workers = 4
else:
    # CPU settings
    batch_size = 64
    num_workers = 0

train_loader, test_loader = get_cifar10_loaders(
    batch_size=batch_size,
    num_workers=num_workers
)

model = PrunableNet().to(device)

if device.type == 'cuda':
    model = torch.nn.DataParallel(model)  # Multi-GPU training

# ... train model ...


# ==============================================================================
# EXAMPLE 10: Profiling Training Performance
# ==============================================================================

import torch
import time
from self_pruning_network_demo import PrunableNet, get_cifar10_loaders, train_epoch
import torch.nn as nn
import torch.optim as optim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = PrunableNet().to(device)
train_loader, _ = get_cifar10_loaders(batch_size=128)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# Profile
print("Profiling training performance...")
start = time.time()

for epoch in range(5):
    epoch_start = time.time()
    loss = train_epoch(model, train_loader, optimizer, criterion, 0.01, device)
    epoch_time = time.time() - epoch_start
    
    print(f"Epoch {epoch+1}: {epoch_time:.2f}s, Loss={loss:.4f}")

total_time = time.time() - start
print(f"Total time: {total_time:.2f}s")
print(f"Average per epoch: {total_time/5:.2f}s")

# Calculate throughput
total_samples = 5 * len(train_loader.dataset)
throughput = total_samples / total_time
print(f"Throughput: {throughput:.0f} samples/sec")


# ==============================================================================
# TIPS & TRICKS
# ==============================================================================

"""
1. DEBUGGING TRAINING
   - Print loss components separately to debug:
     ce_loss = criterion(outputs, labels)
     sparsity_loss = model.compute_sparsity_loss()
     print(f"CE Loss: {ce_loss.item():.4f}, Sparsity Loss: {sparsity_loss.item():.4f}")

2. VISUALIZATION DURING TRAINING
   - Plot loss and accuracy after each epoch:
     import matplotlib.pyplot as plt
     plt.plot(history['train_loss'])
     plt.xlabel('Epoch')
     plt.ylabel('Loss')
     plt.show()

3. REPRODUCIBILITY
   - Set random seeds everywhere:
     torch.manual_seed(42)
     np.random.seed(42)
     torch.backends.cudnn.deterministic = True

4. MEMORY EFFICIENCY
   - Gradient checkpointing for large models:
     from torch.utils.checkpoint import checkpoint
     x = checkpoint(layer, x)

5. MIXED PRECISION TRAINING (faster on modern GPUs)
   - from torch.cuda.amp import autocast
     with autocast():
         output = model(x)
         loss = criterion(output, y)

6. LEARNING RATE SCHEDULING
   - scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
     train_loss = train_epoch(...)
     scheduler.step()

7. EARLY STOPPING
   - best_acc = 0
     patience = 10
     for epoch in range(num_epochs):
         train_epoch(...)
         acc = evaluate(...)
         if acc > best_acc:
             best_acc = acc
             patience = 10
         else:
             patience -= 1
             if patience == 0:
                 break

8. DISTRIBUTED TRAINING (Multi-GPU)
   - model = nn.DataParallel(model)  # Simple multi-GPU
   - Or use torch.distributed for better performance

9. MODEL QUANTIZATION
   - torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

10. ONNX EXPORT FOR DEPLOYMENT
    - torch.onnx.export(model, dummy_input, "model.onnx")
"""

# ==============================================================================
# COMMON HYPERPARAMETERS TO TUNE
# ==============================================================================

"""
SPARSITY WEIGHT (λ)
├── Too small (0.0001)    → No pruning effect
├── Good (0.001-0.1)      → Balanced pruning
└── Too large (1.0+)      → Excessive pruning, hurts accuracy

LEARNING RATE
├── Too large (0.1)       → Unstable training
├── Good (0.001-0.01)     → Stable convergence
└── Too small (0.00001)   → Very slow training

BATCH SIZE
├── Small (32)            → High noise, slower training
├── Good (128-256)        → Good balance
└── Large (512+)          → GPU-efficient but less gradient noise

NUM EPOCHS
├── Too few (5)           → Underfitting
├── Good (15-30)          → Most networks converge
└── Too many (100+)       → Overfitting, computational waste

GATE INITIALIZATION
├── Low (0.0)             → Immediate pruning, may miss learning
├── Good (2.0)            → sigmoid(2.0) ≈ 0.88, gradual pruning
└── High (5.0)            → sigmoid(5.0) ≈ 0.99, very slow pruning
"""
