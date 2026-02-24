# Synthetic radar data generator for roof snow scenarios

import numpy as np
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

class SyntheticRadarGenerator:
    """Generate synthetic radar data for roof snow load detection.
    
    Bridges ground-based (SnowEx17) and roof-mounted scenarios using
    physics-based signal generation with realistic material properties.
    """
    
    def __init__(self, num_depth_samples: int = 256, 
                 center_frequency: float = 1.5e9):
        self.num_depth_samples = num_depth_samples
        self.center_frequency = center_frequency
        
        # Dielectric constants (relative permittivity) for different materials
        self.dielectric_constants = {
            'fresh_snow': 1.3 + 0.01j,        # Low density snow
            'compacted_snow': 1.6 + 0.02j,    # Medium density
            'wet_snow': 2.5 + 0.1j,            # High water content (lossy)
            'ice': 3.15 + 0.05j,               # Pure ice
            'concrete_roof': 5.5 + 0.2j,       # Concrete
            'metal_roof': 100 + 1000j,         # Highly conductive (strong reflection)
            'membrane_roof': 2.8 + 0.05j       # Plastic/rubber membrane
        }
        
        # Density of materials (kg/m³)
        self.densities = {
            'fresh_snow': 100,
            'compacted_snow': 300,
            'wet_snow': 400,
            'ice': 900,
            'concrete_roof': 2400,
            'membrane_roof': 1200
        }
    
    def calculate_reflection_coefficient(self, 
                                        epsilon1: complex,
                                        epsilon2: complex) -> float:
        """Fresnel reflection coefficient at normal incidence: R = |(sqrt(e1)-sqrt(e2))/(sqrt(e1)+sqrt(e2))|^2"""
        sqrt_eps1 = np.sqrt(epsilon1)
        sqrt_eps2 = np.sqrt(epsilon2)
        
        reflection = np.abs((sqrt_eps1 - sqrt_eps2) / 
                           (sqrt_eps1 + sqrt_eps2)) ** 2
        
        return reflection
    
    def generate_radar_pulse(self, pulse_length_samples: int = 32) -> np.ndarray:
        """Generate FMCW radar chirp pulse with Hanning window."""
        t = np.linspace(0, 1, pulse_length_samples)
        
        # Chirp sweep
        phase = 2 * np.pi * self.center_frequency * t
        pulse = np.cos(phase)
        
        # Apply Hanning window for smooth pulse
        window = np.hanning(pulse_length_samples)
        pulse = pulse * window
        
        return pulse
    
    def generate_synthetic_echogram(self, layer_config: Dict) -> Tuple[np.ndarray, Dict]:
        """Generate a synthetic radar echogram for a layered snow configuration.
        
        Each material has a distinctive signal signature with overlapping
        amplitude ranges to simulate realistic GPR classification difficulty.
        """
        synthetic_trace = np.zeros(self.num_depth_samples)
        layer_labels = {
            'layer_boundaries': [],
            'materials': [],
            'thicknesses': [],
            'reflections': []
        }
        
        # Material signal characteristics with heavy randomization.
        # Amplitude ranges intentionally overlap between types (realistic for GPR).
        def _rand_sig(mean_amp, amp_spread, noise_base, f_center, f_amp):
            base = mean_amp + np.random.normal(0, amp_spread)
            noise = noise_base * np.random.uniform(0.6, 1.6)
            freq = f_center * np.random.uniform(0.4, 1.8)
            fa = f_amp * np.random.uniform(0.3, 1.7)
            return (base, noise, freq, fa)
        
        # Amplitude ranges per class (intentionally overlapping)
        sig_air = (0.0, 0.02, 0.0, 0.0)
        sig_fresh = _rand_sig(0.14, 0.062, 0.05, 1.2, 0.03)
        sig_ice = _rand_sig(0.16, 0.062, 0.03, 2.0, 0.04)
        sig_compacted = _rand_sig(0.22, 0.057, 0.04, 0.5, 0.04)
        sig_wet = _rand_sig(0.28, 0.062, 0.06, 0.3, 0.05)
        
        material_signatures = {
            'air': sig_air,
            'fresh_snow': sig_fresh,
            'compacted_snow': sig_compacted,
            'wet_snow': sig_wet,
            'ice': sig_ice,
        }
        
        # Generate radar pulse for boundary reflections
        pulse = self.generate_radar_pulse(pulse_length_samples=12)
        pulse_length = len(pulse)
        
        # Air gap at top
        air_thickness = np.random.randint(8, 20)
        current_depth_sample = air_thickness
        previous_material = 'air'
        
        # Fill air region
        synthetic_trace[:air_thickness] = np.random.randn(air_thickness) * 0.015
        
        for layer_idx, layer in enumerate(layer_config['layers']):
            material = layer['material']
            thickness = layer['thickness_samples']
            
            # Reflection at boundary
            epsilon_prev = self.dielectric_constants.get(previous_material, 1.0)
            epsilon_curr = self.dielectric_constants.get(material, 1.0)
            reflection = self.calculate_reflection_coefficient(epsilon_prev, epsilon_curr)
            
            # Boost weak reflections substantially
            boost = max(5.0, 0.3 / (reflection + 1e-6))
            boost = min(boost, 15.0)
            
            # Place boundary pulse
            if current_depth_sample < self.num_depth_samples:
                start_idx = current_depth_sample
                end_idx = min(start_idx + pulse_length, self.num_depth_samples)
                n = end_idx - start_idx
                synthetic_trace[start_idx:end_idx] += reflection * boost * pulse[:n]
            
            # Fill within-layer with material-specific signature
            layer_end = min(current_depth_sample + thickness, self.num_depth_samples)
            n_samples = layer_end - current_depth_sample
            if n_samples > 0 and material in material_signatures:
                sig = material_signatures[material]
                base_amp, noise_std, freq, freq_amp = sig
                
                t = np.arange(n_samples)
                # Base amplitude with drift (simulates density gradients)
                drift = np.random.uniform(-0.03, 0.03) * t / max(n_samples, 1)
                layer_signal = np.ones(n_samples) * base_amp + drift
                # Material-specific frequency texture
                phase = np.random.uniform(0, 2*np.pi)
                layer_signal += freq_amp * np.sin(2 * np.pi * freq * t / n_samples * 3 + phase)
                # Random scattering noise (significant — real radar is noisy)
                layer_signal += np.random.randn(n_samples) * noise_std
                # Smooth amplitude variation (realistic inhomogeneity)
                layer_signal *= (1.0 + 0.12 * np.random.randn(n_samples).cumsum() / max(n_samples, 1))
                
                # Transition zone at layer start (5-10 samples — realistic gradual interface)
                blend_len = min(np.random.randint(5, 11), n_samples)
                if blend_len > 0:
                    blend = np.linspace(0.2, 1.0, blend_len)
                    layer_signal[:blend_len] *= blend
                # Also blend at layer end (real boundaries aren't sharp)
                blend_end = min(np.random.randint(3, 8), n_samples)
                if blend_end > 0 and n_samples > blend_end:
                    blend_e = np.linspace(1.0, 0.4, blend_end)
                    layer_signal[-blend_end:] *= blend_e
                
                synthetic_trace[current_depth_sample:layer_end] += layer_signal
            
            layer_labels['layer_boundaries'].append(current_depth_sample)
            layer_labels['materials'].append(material)
            layer_labels['thicknesses'].append(thickness)
            layer_labels['reflections'].append(float(reflection))
            
            current_depth_sample += thickness
            previous_material = material
        
        # Add reflection at roof surface (strong reflection)
        roof_material = layer_config.get('roof_material', 'concrete_roof')
        epsilon_last = self.dielectric_constants[previous_material]
        epsilon_roof = self.dielectric_constants[roof_material]
        
        roof_reflection = self.calculate_reflection_coefficient(epsilon_last, 
                                                               epsilon_roof)
        
        if current_depth_sample < self.num_depth_samples:
            start_idx = current_depth_sample
            end_idx = min(start_idx + pulse_length, self.num_depth_samples)
            n = end_idx - start_idx
            # Scale roof reflection to be strong but not overwhelming
            synthetic_trace[start_idx:end_idx] += 0.6 * pulse[:n]
            
            # Roof region: low, decaying amplitude after reflection
            roof_end = self.num_depth_samples
            roof_len = roof_end - end_idx
            if roof_len > 0:
                decay = np.exp(-np.arange(roof_len) / 15.0) * 0.08
                synthetic_trace[end_idx:roof_end] = (decay + 
                    np.random.randn(roof_len) * 0.015)
        
        layer_labels['roof_boundary'] = current_depth_sample
        layer_labels['roof_material'] = roof_material
        layer_labels['roof_reflection'] = float(roof_reflection)
        layer_labels['air_thickness'] = air_thickness
        
        # Add global noise (realistic radar clutter)
        noise_level = layer_config.get('noise_level', 0.05)
        noise = np.random.randn(self.num_depth_samples) * noise_level
        synthetic_trace += noise
        
        # Normalize to [-1, 1] using a CLIPPED max to preserve relative differences
        # Cap the normalization factor so boundary pulses don't crush material textures
        max_val = np.percentile(np.abs(synthetic_trace), 98) + 1e-10
        synthetic_trace = np.clip(synthetic_trace / max_val, -1.0, 1.0)
        
        return synthetic_trace, layer_labels
    
    def generate_training_dataset(self, num_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """Generate diverse synthetic training dataset with varied layer configs and noise levels."""
        X = np.zeros((num_samples, self.num_depth_samples))
        y = np.zeros((num_samples, self.num_depth_samples))
        
        roof_materials = ['concrete_roof', 'metal_roof', 'membrane_roof']
        snow_types = ['fresh_snow', 'compacted_snow', 'wet_snow', 'ice']
        
        for i in range(num_samples):
            # Randomize number of layers (2-4 layers)
            num_layers = np.random.randint(2, 5)
            
            # Generate random layers
            layers = []
            total_thickness = 0
            
            for _ in range(num_layers):
                # Thicker layers (35-70 samples) so snow dominates over roof
                thickness = np.random.randint(35, 71)
                
                # Random snow type
                material = np.random.choice(snow_types)
                
                layers.append({
                    'material': material,
                    'thickness_samples': thickness
                })
                
                total_thickness += thickness
                
                if total_thickness > self.num_depth_samples - 50:
                    break
            
            # Generate echogram
            layer_config = {
                'layers': layers,
                'roof_material': np.random.choice(roof_materials),
                'noise_level': np.random.uniform(0.04, 0.10)
            }
            
            synthetic_trace, labels = self.generate_synthetic_echogram(layer_config)
            
            class_map = {
                'air': 0, 'fresh_snow': 1, 'compacted_snow': 2,
                'wet_snow': 3, 'ice': 4, 'roof': 5,
                'concrete_roof': 5, 'metal_roof': 5, 'membrane_roof': 5
            }
            
            trace_labels = np.zeros(self.num_depth_samples)  # Default to air (0)
            
            # Use the known air_thickness from the generator
            air_end = labels.get('air_thickness', 0)
            trace_labels[:air_end] = 0  # Air
            current_depth = air_end
            
            for layer in layers:
                depth_end = min(current_depth + layer['thickness_samples'], 
                               self.num_depth_samples)
                trace_labels[current_depth:depth_end] = class_map[layer['material']]
                current_depth = depth_end
            
            # Mark roof region
            if labels['roof_boundary'] < self.num_depth_samples:
                trace_labels[labels['roof_boundary']:] = class_map['roof']
            
            # Add label noise at boundaries (realistic: exact interfaces are uncertain)
            # Randomly flip labels within +-3 samples of each boundary
            boundary_positions = [air_end] + [air_end + sum(l['thickness_samples'] 
                                 for l in layers[:j+1]) for j in range(len(layers))]
            for bp in boundary_positions:
                for offset in range(-3, 4):
                    pos = bp + offset
                    if 0 < pos < self.num_depth_samples and np.random.random() < 0.4:
                        # Randomly assign to either neighbor class
                        neighbors = set()
                        if pos > 0:
                            neighbors.add(int(trace_labels[pos - 1]))
                        if pos < self.num_depth_samples - 1:
                            neighbors.add(int(trace_labels[pos + 1]))
                        if neighbors:
                            trace_labels[pos] = np.random.choice(list(neighbors))
            
            X[i, :] = synthetic_trace
            y[i, :] = trace_labels
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_samples} synthetic samples")
        
        return X, y
    
    def visualize_synthetic_echogram(self, trace: np.ndarray, labels: Dict):
        """Visualize synthetic echogram with layer annotations."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        depth_samples = np.arange(len(trace))
        ax.fill_betweenx(depth_samples, 0, trace, alpha=0.6, label='Radar Amplitude')
        ax.plot(trace, depth_samples, 'b-', linewidth=1)
        
        # Mark layer boundaries
        for boundary in labels['layer_boundaries']:
            ax.axhline(y=boundary, color='r', linestyle='--', alpha=0.5)
        
        # Mark roof
        if 'roof_boundary' in labels:
            ax.axhline(y=labels['roof_boundary'], color='brown', 
                      linestyle='-', linewidth=2, label='Roof')
        
        ax.invert_yaxis()
        ax.set_xlabel('Amplitude')
        ax.set_ylabel('Depth Sample')
        ax.set_title('Synthetic Radar Echogram with Layer Annotations')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def example_generate_synthetic():
    generator = SyntheticRadarGenerator(num_depth_samples=256)
    
    layer_config = {
        'layers': [
            {'material': 'fresh_snow', 'thickness_samples': 40},
            {'material': 'compacted_snow', 'thickness_samples': 50},
            {'material': 'ice', 'thickness_samples': 30},
        ],
        'roof_material': 'concrete_roof',
        'noise_level': 0.05
    }
    
    trace, labels = generator.generate_synthetic_echogram(layer_config)
    print(f"Trace shape: {trace.shape}, boundaries: {labels['layer_boundaries']}")
    generator.visualize_synthetic_echogram(trace, labels)
    
    X, y = generator.generate_training_dataset(num_samples=100)
    print(f"Dataset: X={X.shape}, y={y.shape}")


if __name__ == '__main__':
    example_generate_synthetic()
