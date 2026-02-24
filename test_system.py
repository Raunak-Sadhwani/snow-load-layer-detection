"""Quick test script to verify installation and basic functionality."""

import sys
import traceback

def test_imports():
    """Test all required imports."""
    print("\nChecking package imports...")
    
    packages = {
        'numpy': 'np',
        'pandas': 'pd',
        'matplotlib.pyplot': 'plt',
        'torch': 'torch',
        'scipy': 'scipy',
        'sklearn': 'sklearn',
        'tqdm': 'tqdm'
    }
    
    failed = []
    
    for package, alias in packages.items():
        try:
            __import__(package)
            print(f"  {package} ... ok")
        except ImportError as e:
            print(f"  {package} ... missing")
            failed.append(package)
    
    if failed:
        print(f"\nMissing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("\nAll packages installed.")
        return True


def test_modules():
    """Test custom module imports."""
    print("\nChecking custom modules...")
    
    modules = [
        'src.data_loader',
        'src.synthetic_generator',
        'src.model',
        'src.training',
        'src.evaluation'
    ]
    
    failed = []
    
    for module in modules:
        try:
            __import__(module)
            print(f"  {module} ... ok")
        except Exception as e:
            print(f"  {module} ... failed: {e}")
            failed.append(module)
    
    if failed:
        print(f"\nFailed modules: {', '.join(failed)}")
        print("Check that you're running from the project root directory")
        return False
    else:
        print("\nAll custom modules loaded.")
        return True


def test_synthetic_generation():
    """Test synthetic data generation."""
    print("\nSynthetic data generation...")
    
    try:
        from src.synthetic_generator import SyntheticRadarGenerator
        import numpy as np
        
        print("Generating 10 synthetic samples...")
        generator = SyntheticRadarGenerator(num_depth_samples=256)
        X, y = generator.generate_training_dataset(num_samples=10)
        
        print(f"  Generated data shape: X={X.shape}, y={y.shape}")
        print(f"  X range: [{X.min():.3f}, {X.max():.3f}]")
        print(f"  Unique classes in y: {np.unique(y)}")
        
        print("\nSynthetic data generation works.")
        return True
        
    except Exception as e:
        print(f"\nSynthetic generation failed: {e}")
        traceback.print_exc()
        return False


def test_model_creation():
    """Test model instantiation."""
    print("\nModel creation...")
    
    try:
        from src.model import UNet1D
        import torch
        
        print("Creating 1D U-Net model...")
        model = UNet1D(in_channels=1, num_classes=6, init_features=32)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model created with {total_params:,} parameters")
        
        # Test forward pass
        x = torch.randn(2, 1, 256)
        y = model(x)
        print(f"  Forward pass: input {x.shape} -> output {y.shape}")
        
        print("\nModel creation and forward pass OK.")
        return True
        
    except Exception as e:
        print(f"\nModel creation failed: {e}")
        traceback.print_exc()
        return False


def test_training_pipeline():
    """Test basic training setup."""
    print("\nTraining pipeline...")
    
    try:
        from src.model import UNet1D
        from src.training import Trainer, RadarDataset
        from torch.utils.data import DataLoader
        import numpy as np
        
        print("Creating small training dataset...")
        X = np.random.randn(20, 256).astype(np.float32)
        y = np.random.randint(0, 6, (20, 256))
        
        dataset = RadarDataset(X, y)
        train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
        
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Batch size: 4")
        
        X_batch, y_batch = next(iter(train_loader))
        print(f"  Batch shapes: X={X_batch.shape}, y={y_batch.shape}")
        
        # Create trainer (don't actually train)
        model = UNet1D(in_channels=1, num_classes=6)
        device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
        trainer = Trainer(model, device=device)
        print(f"  Trainer created on device: {device}")
        
        print("\nTraining pipeline setup OK.")
        return True
        
    except Exception as e:
        print(f"\nTraining pipeline test failed: {e}")
        traceback.print_exc()
        return False


def test_evaluation():
    """Test evaluation functions."""
    print("\nEvaluation functions...")
    
    try:
        from src.model import UNet1D
        from src.evaluation import LayerDetector
        import numpy as np
        
        model = UNet1D(in_channels=1, num_classes=6)
        device = 'cpu'
        evaluator = LayerDetector(model, device=device)
        
        # Create test data
        X_test = np.random.randn(5, 256).astype(np.float32)
        y_test = np.random.randint(0, 6, (5, 256))
        
        print("Making predictions...")
        predictions = evaluator.predict(X_test)
        print(f"  Predictions shape: {predictions.shape}")
        
        print("Computing metrics...")
        metrics = evaluator.compute_metrics(y_test, predictions)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Mean IoU: {metrics['mean_iou']:.4f}")
        
        print("Estimating snow load...")
        load_info = evaluator.estimate_snow_load(
            predictions[0],
            depth_per_sample=0.01,
            roof_area_m2=1.0
        )
        print(f"  Load: {load_info['load_kN_m2']:.3f} kN/m2")
        
        print("\nEvaluation functions OK.")
        return True
        
    except Exception as e:
        print(f"\nEvaluation test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\nSystem test")
    
    tests = [
        ("Package Imports", test_imports),
        ("Custom Modules", test_modules),
        ("Synthetic Generation", test_synthetic_generation),
        ("Model Creation", test_model_creation),
        ("Training Pipeline", test_training_pipeline),
        ("Evaluation", test_evaluation)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\nTest '{name}' crashed: {e}")
            traceback.print_exc()
            results.append((name, False))
    
    # Summary
    print("\nTest Summary")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for name, success in results:
        status = "PASS" if success else "FAIL"
        print(f"  {status} - {name}")
    
    print(f"\n{passed}/{total} tests passed")
    
    if passed == total:
        print("Ready.")
    else:
        print("Some tests failed.")
    
    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
