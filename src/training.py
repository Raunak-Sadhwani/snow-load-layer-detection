# Training pipeline: pretrain on synthetic data, fine-tune on real

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

class RadarDataset(Dataset):
    """PyTorch Dataset for radar traces and labels."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        
        # Add channel dimension if needed
        if self.X.ndim == 2:
            self.X = self.X.unsqueeze(1)  # (N, 1, depth)
        
        assert self.X.shape[0] == self.y.shape[0]
    
    def __len__(self):
        return self.X.shape[0]
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class Trainer:
    """Training manager for U-Net on radar data."""
    
    def __init__(self, model: nn.Module, device: str = 'cuda',
                 num_classes: int = 6):
        self.model = model.to(device)
        self.device = device
        self.num_classes = num_classes
        
        # Loss with class weights for imbalanced data
        class_weights = torch.tensor([0.5, 1.5, 1.5, 2.0, 2.5, 3.0],
                                    device=device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        self.training_history = {
            'loss': [],
            'val_loss': [],
            'accuracy': [],
            'val_accuracy': []
        }
    
    def train_epoch(self, train_loader: DataLoader, 
                   optimizer: optim.Optimizer) -> float:
        """Train for one epoch, return average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc='Training')
        
        for X_batch, y_batch in pbar:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            logits = self.model(X_batch)
            loss = self.criterion(logits, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate model, return (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            
            for X_batch, y_batch in pbar:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                
                predictions = torch.argmax(logits, dim=1)
                correct = (predictions == y_batch).sum().item()
                
                total_loss += loss.item()
                total_correct += correct
                total_samples += y_batch.numel()
                num_batches += 1
                
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        accuracy = total_correct / total_samples
        
        return avg_loss, accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
             num_epochs: int = 50, learning_rate: float = 1e-3,
             weight_decay: float = 1e-4) -> Dict:
        """Full training loop with early stopping."""
        optimizer = optim.Adam(self.model.parameters(), 
                              lr=learning_rate,
                              weight_decay=weight_decay)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        max_patience = 7
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss, val_accuracy = self.validate(val_loader)
            
            self.training_history['loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_accuracy'].append(val_accuracy)
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}  |  Val Loss: {val_loss:.4f}  |  Val Acc: {val_accuracy:.4f}")
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
                print("  -> best model updated")
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"\nEarly stopping after {epoch + 1} epochs")
                    self.model.load_state_dict(best_model_state)
                    break
        
        return self.training_history
    
    def plot_training_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        axes[0].plot(self.training_history['loss'], label='Train', marker='o')
        axes[0].plot(self.training_history['val_loss'], label='Validation', marker='s')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1].plot(self.training_history['val_accuracy'], 
                    label='Validation', marker='o')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'training_history': self.training_history
        }, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint['training_history']
        print(f"Checkpoint loaded from {filepath}")


def pretrain_finetune_workflow(X_synthetic: np.ndarray, y_synthetic: np.ndarray,
                              X_real: np.ndarray, y_real: np.ndarray,
                              model: nn.Module,
                              device: str = 'cuda',
                              save_dir: str = './checkpoints'):
    """Pretrain on synthetic data, then fine-tune on real SnowEx data."""
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize trainer
    trainer = Trainer(model, device=device, num_classes=6)
    
    print("\nPretraining on synthetic data...")
    
    dataset_synthetic = RadarDataset(X_synthetic, y_synthetic)
    
    # 80-20 split
    train_size = int(0.8 * len(dataset_synthetic))
    val_size = len(dataset_synthetic) - train_size
    train_set, val_set = random_split(dataset_synthetic, 
                                      [train_size, val_size])
    
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
    
    history_pretrain = trainer.train(
        train_loader, val_loader,
        num_epochs=30,
        learning_rate=1e-3
    )
    
    trainer.save_checkpoint(f'{save_dir}/model_pretrained_synthetic.pt')
    
    print("\nFine-tuning on real data...")
    
    dataset_real = RadarDataset(X_real, y_real)
    
    train_size_real = int(0.8 * len(dataset_real))
    val_size_real = len(dataset_real) - train_size_real
    train_set_real, val_set_real = random_split(dataset_real,
                                               [train_size_real, val_size_real])
    
    train_loader_real = DataLoader(train_set_real, batch_size=16, shuffle=True)
    val_loader_real = DataLoader(val_set_real, batch_size=16, shuffle=False)
    
    history_finetune = trainer.train(
        train_loader_real, val_loader_real,
        num_epochs=20,
        learning_rate=1e-4
    )
    
    trainer.save_checkpoint(f'{save_dir}/model_finetuned_real.pt')
    
    trainer.plot_training_history()
    return trainer, trainer.model


def example_training():
    from model import UNet1D
    from synthetic_generator import SyntheticRadarGenerator
    
    generator = SyntheticRadarGenerator(num_depth_samples=256)
    X_synthetic, y_synthetic = generator.generate_training_dataset(num_samples=1000)
    
    X_real = np.random.randn(100, 256).astype(np.float32) * 0.1
    for i in range(100):
        X_real[i, 50:80] += np.random.uniform(0.5, 1.5)
        X_real[i, 100:150] += np.random.uniform(0.3, 1.0)
    y_real = np.random.randint(0, 6, (100, 256))
    
    model = UNet1D(in_channels=1, num_classes=6, init_features=32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer, trained_model = pretrain_finetune_workflow(
        X_synthetic, y_synthetic,
        X_real, y_real,
        model,
        device=device
    )


if __name__ == '__main__':
    example_training()
