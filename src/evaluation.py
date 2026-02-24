# Layer detection and roof load estimation

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
from scipy import signal
import pandas as pd

class LayerDetector:
    """Detect snow layers from model predictions and estimate roof load."""
    
    def __init__(self, model: torch.nn.Module, 
                 device: str = 'cuda',
                 num_depth_samples: int = 256):
        self.model = model.to(device)
        self.device = device
        self.num_depth_samples = num_depth_samples
        
        # Material properties
        self.material_names = ['air', 'fresh_snow', 'compacted_snow', 
                              'wet_snow', 'ice', 'roof']
        
        self.material_densities = {
            'fresh_snow': 100,      # kg/m³
            'compacted_snow': 300,
            'wet_snow': 400,
            'ice': 900
        }
        
        # Radar wave velocity in snow (m/s)
        self.wave_velocity = 1.6e8
    
    def predict(self, radar_trace: np.ndarray) -> np.ndarray:
        """Predict layer segmentation for single trace or batch."""
        self.model.eval()
        
        # Handle both 1D and 2D inputs
        is_single = radar_trace.ndim == 1
        
        # Prepare input
        x = torch.from_numpy(radar_trace).float()
        if is_single:
            x = x.unsqueeze(0).unsqueeze(0)  # (1, 1, depth)
        else:
            x = x.unsqueeze(1)  # (batch, 1, depth)
        x = x.to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(x)
            predictions = torch.argmax(logits, dim=1)
        
        result = predictions.cpu().numpy()
        return result[0] if is_single else result
    
    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Compute accuracy and per-class IoU."""
        # Flatten for metrics
        y_true_flat = y_true.flatten()
        y_pred_flat = y_pred.flatten()
        
        # Overall accuracy
        accuracy = np.mean(y_true_flat == y_pred_flat)
        
        # Per-class IoU
        num_classes = 6
        iou_scores = {}
        class_names = ['Air', 'Fresh Snow', 'Compacted Snow', 'Wet Snow', 'Ice', 'Roof']
        
        for class_id in range(num_classes):
            true_mask = y_true_flat == class_id
            pred_mask = y_pred_flat == class_id
            
            intersection = np.logical_and(true_mask, pred_mask).sum()
            union = np.logical_or(true_mask, pred_mask).sum()
            
            if union > 0:
                iou = intersection / union
                iou_scores[class_names[class_id]] = iou
        
        # Mean IoU
        mean_iou = np.mean(list(iou_scores.values())) if iou_scores else 0.0
        
        return {
            'accuracy': accuracy,
            'mean_iou': mean_iou,
            'iou_scores': iou_scores
        }
    
    def compute_thickness_metrics(self, 
                                   predicted_thickness: np.ndarray,
                                   ground_truth_thickness: np.ndarray) -> Dict:
        """Compute thickness accuracy: MAE, RMSE, R², MAPE."""
        # Ensure arrays
        pred = np.asarray(predicted_thickness).flatten()
        true = np.asarray(ground_truth_thickness).flatten()
        
        # Filter out invalid values
        valid_mask = (true > 0) & np.isfinite(pred) & np.isfinite(true)
        pred = pred[valid_mask]
        true = true[valid_mask]
        
        if len(pred) == 0:
            return {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'mape': np.nan}
        
        mae = np.mean(np.abs(pred - true))
        
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        
        ss_res = np.sum((true - pred) ** 2)
        ss_tot = np.sum((true - np.mean(true)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        
        mape = np.mean(np.abs((true - pred) / true)) * 100
        
        return {
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'mape': float(mape),
            'num_samples': len(pred)
        }
    
    def detect_layer_boundaries(self, predictions: np.ndarray) -> List[Dict]:
        """Find layer boundaries from class predictions."""
        layers = []
        
        current_class = predictions[0]
        current_start = 0
        
        for i in range(1, len(predictions)):
            if predictions[i] != current_class:
                # Layer boundary detected
                layer_dict = {
                    'start_sample': current_start,
                    'end_sample': i,
                    'thickness_samples': i - current_start,
                    'class_id': int(current_class),
                    'material': self.material_names[current_class]
                }
                
                if current_class != 0 and current_class != 5:  # Skip air and roof
                    layers.append(layer_dict)
                
                current_class = predictions[i]
                current_start = i
        
        # Add final layer
        if current_class != 0 and current_class != 5:
            layer_dict = {
                'start_sample': current_start,
                'end_sample': len(predictions),
                'thickness_samples': len(predictions) - current_start,
                'class_id': int(current_class),
                'material': self.material_names[current_class]
            }
            layers.append(layer_dict)
        
        return layers
    
    def find_roof_boundary(self, predictions: np.ndarray) -> int:
        """Find roof surface location (class 5) in predictions."""
        roof_indices = np.where(predictions == 5)[0]
        
        if len(roof_indices) > 0:
            # Roof is contiguous; use first occurrence
            roof_sample = roof_indices[0]
        else:
            roof_sample = len(predictions) - 1
        
        return roof_sample
    
    def estimate_snow_load(self, radar_trace: np.ndarray, 
                          depth_per_sample: float = 0.01,
                          roof_area_m2: float = 1.0) -> Dict:
        """Detect layers and estimate total roof snow load (kPa)."""
        # Check if input is predictions or raw trace
        if radar_trace.max() <= 10 and radar_trace.min() >= 0:
            # Likely already predictions (class indices 0-5)
            predictions = radar_trace.astype(int)
        else:
            # Raw radar trace, need to predict
            predictions = self.predict(radar_trace)
        
        layers = self.detect_layer_boundaries(predictions)
        roof_sample = self.find_roof_boundary(predictions)
        
        total_weight = 0.0
        total_thickness = 0.0
        
        layer_results = []
        
        for layer in layers:
            thickness_m = layer['thickness_samples'] * depth_per_sample
            material = layer['material']
            
            density = self.material_densities.get(material, 300)
            
            # Weight per unit area = density * thickness * g
            # For 1 m² area: weight = density * thickness
            weight_per_m2 = density * thickness_m  # kg/m²
            
            layer_results.append({
                'material': material,
                'thickness_m': thickness_m,
                'thickness_cm': thickness_m * 100,
                'density_kg_m3': density,
                'weight_kg_m2': weight_per_m2
            })
            
            total_weight += weight_per_m2
            total_thickness += thickness_m
        
        # Roof boundary depth
        roof_depth_m = roof_sample * depth_per_sample
        
        # Calculate total load for the specified roof area
        total_load_kN = (total_weight * roof_area_m2 * 9.81) / 1000  # kN
        load_per_m2_kN = total_load_kN / roof_area_m2  # kN/m²
        
        results = {
            'layers': layer_results,
            'total_thickness_m': total_thickness,
            'total_thickness_cm': total_thickness * 100,
            'total_weight_kg_m2': total_weight,
            'total_weight_kPa': total_weight * 9.81 / 1000,  # Convert to kPa
            'load_kN_m2': load_per_m2_kN,  # Added for test compatibility
            'total_load_kN': total_load_kN,  # Total load for roof area
            'roof_depth_m': roof_depth_m,
            'predictions': predictions
        }
        
        return results
    
    def visualize_predictions(self, radar_trace: np.ndarray, 
                            results: Dict, figsize: Tuple = (14, 8)):
        """Visualize radar trace with predicted layers and load estimate."""
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        # Subplot 1: Raw radar trace
        ax1 = fig.add_subplot(gs[0, 0])
        depth_samples = np.arange(len(radar_trace))
        ax1.fill_betweenx(depth_samples, 0, radar_trace, alpha=0.6)
        ax1.plot(radar_trace, depth_samples, 'b-', linewidth=1)
        ax1.invert_yaxis()
        ax1.set_xlabel('Amplitude')
        ax1.set_ylabel('Depth Sample')
        ax1.set_title('Raw Radar Trace')
        ax1.grid(True, alpha=0.3)
        
        # Subplot 2: Predicted segmentation
        ax2 = fig.add_subplot(gs[0, 1])
        predictions = results['predictions']
        colors = ['white', 'lightblue', 'blue', 'cyan', 'white', 'brown']
        
        for i in range(len(predictions) - 1):
            color = colors[min(predictions[i], len(colors) - 1)]
            ax2.fill_between([0, 1], i, i + 1, color=color, alpha=0.7, 
                            edgecolor='black', linewidth=0.5)
        
        ax2.set_xlim(-0.5, 1.5)
        ax2.set_ylim(len(predictions), 0)
        ax2.set_xlabel('')
        ax2.set_ylabel('Depth Sample')
        ax2.set_title('Predicted Layer Segmentation')
        ax2.set_xticks([])
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='black', label='Fresh Snow'),
            Patch(facecolor='blue', edgecolor='black', label='Compacted Snow'),
            Patch(facecolor='cyan', edgecolor='black', label='Wet Snow'),
            Patch(facecolor='white', edgecolor='black', label='Ice'),
            Patch(facecolor='brown', edgecolor='black', label='Roof')
        ]
        ax2.legend(handles=legend_elements, loc='upper left', fontsize=8)
        
        # Subplot 3: Layer breakdown
        ax3 = fig.add_subplot(gs[1, 0])
        layers = results['layers']
        
        if layers:
            materials = [l['material'] for l in layers]
            thicknesses = [l['thickness_cm'] for l in layers]
            weights = [l['weight_kg_m2'] for l in layers]
            
            x_pos = np.arange(len(materials))
            bars = ax3.bar(x_pos, thicknesses, color='steelblue', alpha=0.7)
            ax3.set_xlabel('Layer')
            ax3.set_ylabel('Thickness (cm)')
            ax3.set_title('Snow Layer Thicknesses')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(materials, rotation=45)
            ax3.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for i, (bar, thickness) in enumerate(zip(bars, thicknesses)):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{thickness:.1f}',
                        ha='center', va='bottom', fontsize=9)
        
        # Subplot 4: Load estimate
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.axis('off')
        
        # Text summary
        summary_text = f"""ROOF LOAD ESTIMATE
Total Snow Depth: {results['total_thickness_cm']:.1f} cm
Total Load: {results['total_weight_kg_m2']:.1f} kg/m²
Total Load: {results['total_weight_kPa']:.2f} kPa

LAYER BREAKDOWN:
"""
        
        for layer in layers:
            summary_text += f"\n{layer['material'].upper()}:\n"
            summary_text += f"  Thickness: {layer['thickness_cm']:.1f} cm\n"
            summary_text += f"  Density: {layer['density_kg_m3']} kg/m³\n"
            summary_text += f"  Load: {layer['weight_kg_m2']:.1f} kg/m²\n"
        
        ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes,
                fontfamily='monospace', fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Snow Layer Detection and Roof Load Estimation', 
                    fontsize=14, fontweight='bold')
        
        plt.show()
    
    def export_results_csv(self, radar_traces: np.ndarray,
                          results_list: List[Dict], 
                          output_file: str = 'roof_load_estimates.csv'):
        """Export layer detection results to CSV."""
        rows = []
        
        for trace_idx, results in enumerate(results_list):
            for layer_idx, layer in enumerate(results['layers']):
                rows.append({
                    'trace_id': trace_idx,
                    'layer_id': layer_idx,
                    'material': layer['material'],
                    'thickness_cm': layer['thickness_cm'],
                    'density_kg_m3': layer['density_kg_m3'],
                    'weight_kg_m2': layer['weight_kg_m2']
                })
            
            rows.append({
                'trace_id': trace_idx,
                'layer_id': 'TOTAL',
                'material': 'ALL_LAYERS',
                'thickness_cm': results['total_thickness_cm'],
                'density_kg_m3': None,
                'weight_kg_m2': results['total_weight_kg_m2']
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False)
        print(f"Results exported to {output_file}")


def example_inference():
    from model import UNet1D
    
    model = UNet1D(in_channels=1, num_classes=6, init_features=32)
    detector = LayerDetector(model, device='cpu')
    
    test_trace = np.random.randn(256) * 0.1
    test_trace[50:80] += 0.8
    test_trace[100:150] += 0.5
    test_trace[200:] += 0.3
    
    results = detector.estimate_snow_load(test_trace)
    detector.visualize_predictions(test_trace, results)


if __name__ == '__main__':
    example_inference()

