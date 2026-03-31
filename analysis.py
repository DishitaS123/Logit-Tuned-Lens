"""
Analysis and visualization utilities for logit lens and tuned lens
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches


class LensAnalyzer:
    """Analyze and visualize lens predictions"""
    
    def __init__(self, tokenizer):
        """
        Args:
            tokenizer: HuggingFace tokenizer
        """
        self.tokenizer = tokenizer
    
    def compute_prediction_accuracy(self,
                                   predictions: Dict[int, torch.Tensor],
                                   target_ids: torch.Tensor) -> Dict[int, float]:
        """
        Compute top-1 accuracy at each layer
        
        Args:
            predictions: Dict[layer_idx -> (batch, seq_len, vocab_size)]
            target_ids: (batch, seq_len) target token IDs
            
        Returns:
            Dict[layer_idx -> accuracy]
        """
        accuracies = {}
        
        for layer_idx, probs in predictions.items():
            if isinstance(probs, np.ndarray):
                probs = torch.from_numpy(probs)
            
            # Get target length
            target_len = target_ids.size(1)
            
            # Trim predictions to match target length
            probs_trimmed = probs[:, :target_len]
            target_flat = target_ids.reshape(-1)
            
            probs_flat = probs_trimmed.view(-1, probs_trimmed.size(-1))
            pred_ids = torch.argmax(probs_flat, dim=-1)
            
            correct = (pred_ids == target_flat).float().mean()
            accuracies[layer_idx] = correct.item()
        
        return accuracies
    
    def compute_rank_of_target(self,
                              predictions: Dict[int, torch.Tensor],
                              target_ids: torch.Tensor) -> Dict[int, np.ndarray]:
        """
        Compute rank of target token in predicted distribution at each layer
        
        Args:
            predictions: Dict[layer_idx -> (batch, seq_len, vocab_size)]
            target_ids: (batch, seq_len) target token IDs
            
        Returns:
            Dict[layer_idx -> (batch*seq_len,) ranks]
        """
        ranks = {}
        
        for layer_idx, probs in predictions.items():
            if isinstance(probs, np.ndarray):
                probs = torch.from_numpy(probs)
            
            # Get target length
            target_len = target_ids.size(1)
            
            # Trim predictions to match target length
            probs_trimmed = probs[:, :target_len]
            target_flat = target_ids.reshape(-1)
            
            probs_flat = probs_trimmed.view(-1, probs_trimmed.size(-1))
            
            # Get rank of target in each position
            sorted_indices = torch.argsort(probs_flat, dim=-1, descending=True)
            target_expanded = target_flat.unsqueeze(1).expand_as(sorted_indices)
            
            # Find position of target in sorted list
            matches = (sorted_indices == target_expanded)
            target_ranks = torch.argmax(matches.int(), dim=-1)
            
            # Handle case where target is not in top-k (max rank)
            target_ranks = target_ranks + 1  # Rank 1 for top prediction
            target_ranks[~matches.any(dim=-1)] = len(sorted_indices) + 1
            
            ranks[layer_idx] = target_ranks.cpu().numpy()
        
        return ranks
    
    def compute_kl_divergence(self,
                             predictions: Dict[int, torch.Tensor],
                             reference_layer: Optional[int] = None) -> Dict[int, np.ndarray]:
        """
        Compute KL divergence at each layer vs. reference layer
        
        Args:
            predictions: Dict[layer_idx -> (batch, seq_len, vocab_size)]
            reference_layer: Layer to use as reference (default: max layer)
            
        Returns:
            Dict[layer_idx -> (batch*seq_len,) KL divergences]
        """
        if reference_layer is None:
            reference_layer = max(predictions.keys())
        
        ref_probs = predictions[reference_layer]
        if isinstance(ref_probs, np.ndarray):
            ref_probs = torch.from_numpy(ref_probs)
        ref_probs = ref_probs.view(-1, ref_probs.size(-1))
        
        kl_divs = {}
        eps = 1e-10
        
        for layer_idx, probs in predictions.items():
            if isinstance(probs, np.ndarray):
                probs = torch.from_numpy(probs)
            
            # Get the sequence length from predictions
            seq_len = probs.size(1)
            ref_seq_len = predictions[reference_layer].shape[1] if isinstance(predictions[reference_layer], torch.Tensor) else predictions[reference_layer].shape[1]
            
            # Trim to match reference layer
            min_len = min(seq_len, ref_seq_len)
            probs_trimmed = probs[:, :min_len, :]
            ref_probs_trimmed = ref_probs[:min_len, :] if ref_probs.dim() == 2 else ref_probs
            
            probs_flat = probs_trimmed.view(-1, probs_trimmed.size(-1))
            
            # KL(p || q) = sum(p * log(p/q))
            kl = torch.sum(
                probs_flat * (torch.log(probs_flat + eps) - torch.log(ref_probs_trimmed + eps)),
                dim=-1
            )
            
            kl_divs[layer_idx] = kl.cpu().numpy()
        
        return kl_divs
    
    def compute_entropy(self, predictions: Dict[int, torch.Tensor]) -> Dict[int, np.ndarray]:
        """
        Compute entropy of predictions at each layer
        
        Args:
            predictions: Dict[layer_idx -> (batch, seq_len, vocab_size)]
            
        Returns:
            Dict[layer_idx -> (batch*seq_len,) entropies]
        """
        entropies = {}
        eps = 1e-10
        
        for layer_idx, probs in predictions.items():
            if isinstance(probs, np.ndarray):
                probs = torch.from_numpy(probs)
            
            # Reshape to (total_positions, vocab_size)
            probs_flat = probs.view(-1, probs.size(-1))
            entropy = -torch.sum(
                probs_flat * torch.log(probs_flat + eps),
                dim=-1
            )
            
            entropies[layer_idx] = entropy.cpu().numpy()
        
        return entropies
    
    def get_token_predictions(self,
                             predictions: Dict[int, torch.Tensor],
                             input_ids: torch.Tensor,
                             position: int,
                             top_k: int = 5) -> Dict[int, List[Tuple[str, float]]]:
        """
        Get top-k predictions for a specific position across layers
        
        Args:
            predictions: Dict[layer_idx -> (batch, seq_len, vocab_size)]
            input_ids: Input token IDs
            position: Position in sequence
            top_k: Number of top predictions to return
            
        Returns:
            Dict[layer_idx -> [(token_str, prob), ...]]
        """
        token_preds = {}
        
        for layer_idx in sorted(predictions.keys()):
            probs = predictions[layer_idx]
            if isinstance(probs, np.ndarray):
                probs = torch.from_numpy(probs)
            
            pos_probs = probs[0, position]  # Assume batch_size=1
            
            top_probs, top_indices = torch.topk(pos_probs, top_k)
            
            preds = []
            for prob, idx in zip(top_probs, top_indices):
                token = self.tokenizer.decode([idx.item()]).strip()
                preds.append((token, prob.item()))
            
            token_preds[layer_idx] = preds
        
        return token_preds


class LensVisualizer:
    """Create visualizations for lens analysis"""
    
    def __init__(self, analyzer: LensAnalyzer):
        """
        Args:
            analyzer: LensAnalyzer instance
        """
        self.analyzer = analyzer
    
    def plot_accuracy_progression(self,
                                 accuracies: Dict[int, float],
                                 title: str = "Prediction Accuracy by Layer",
                                 figsize: Tuple[int, int] = (10, 6)):
        """Plot accuracy progression across layers"""
        fig, ax = plt.subplots(figsize=figsize)
        
        layers = sorted(accuracies.keys())
        accs = [accuracies[l] for l in layers]
        
        ax.plot(layers, accs, marker='o', linewidth=2, markersize=6, color='#2E86AB')
        ax.fill_between(layers, accs, alpha=0.3, color='#2E86AB')
        
        ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        return fig
    
    def plot_kl_divergence(self,
                          kl_divs: Dict[int, np.ndarray],
                          title: str = "KL Divergence from Final Layer",
                          figsize: Tuple[int, int] = (10, 6)):
        """Plot KL divergence progression"""
        fig, ax = plt.subplots(figsize=figsize)
        
        layers = sorted(kl_divs.keys())
        mean_kls = [kl_divs[l].mean() for l in layers]
        std_kls = [kl_divs[l].std() for l in layers]
        
        ax.errorbar(layers, mean_kls, yerr=std_kls, 
                   marker='o', linewidth=2, markersize=6, 
                   color='#A23B72', capsize=5, capthick=2)
        ax.fill_between(layers, 
                       np.array(mean_kls) - np.array(std_kls),
                       np.array(mean_kls) + np.array(std_kls),
                       alpha=0.2, color='#A23B72')
        
        ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
        ax.set_ylabel('KL Divergence', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_rank_progression(self,
                            ranks: Dict[int, np.ndarray],
                            title: str = "Rank of Target Token by Layer",
                            figsize: Tuple[int, int] = (10, 6)):
        """Plot rank progression (lower is better)"""
        fig, ax = plt.subplots(figsize=figsize)
        
        layers = sorted(ranks.keys())
        median_ranks = [np.median(ranks[l]) for l in layers]
        percentile_25 = [np.percentile(ranks[l], 25) for l in layers]
        percentile_75 = [np.percentile(ranks[l], 75) for l in layers]
        
        ax.semilogy(layers, median_ranks, marker='o', linewidth=2, 
                   markersize=6, color='#F18F01', label='Median')
        ax.fill_between(layers, percentile_25, percentile_75,
                       alpha=0.2, color='#F18F01', label='25-75 percentile')
        
        ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
        ax.set_ylabel('Rank of Target Token', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend()
        
        plt.tight_layout()
        return fig
    
    def plot_entropy_progression(self,
                                entropies: Dict[int, np.ndarray],
                                title: str = "Entropy of Predictions by Layer",
                                figsize: Tuple[int, int] = (10, 6)):
        """Plot entropy progression across layers"""
        fig, ax = plt.subplots(figsize=figsize)
        
        layers = sorted(entropies.keys())
        mean_ents = [entropies[l].mean() for l in layers]
        std_ents = [entropies[l].std() for l in layers]
        
        ax.errorbar(layers, mean_ents, yerr=std_ents,
                   marker='s', linewidth=2, markersize=6,
                   color='#06A77D', capsize=5, capthick=2)
        ax.fill_between(layers,
                       np.array(mean_ents) - np.array(std_ents),
                       np.array(mean_ents) + np.array(std_ents),
                       alpha=0.2, color='#06A77D')
        
        ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
        ax.set_ylabel('Entropy (bits)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_token_trajectory(self,
                            token_preds: Dict[int, List[Tuple[str, float]]],
                            max_tokens: int = 8,
                            figsize: Tuple[int, int] = (14, 8)):
        """
        Create heatmap of top token predictions across layers
        
        Args:
            token_preds: Dict[layer_idx -> [(token, prob), ...]]
            max_tokens: Maximum tokens to show
            figsize: Figure size
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        layers = sorted(token_preds.keys())
        
        # Build matrix: layers x tokens, values are probabilities
        prob_matrix = []
        token_names = []
        
        for layer in layers:
            preds = token_preds[layer][:max_tokens]
            
            if layer == layers[0]:
                token_names = [t[0] for t in preds]
            
            probs = [p[1] for p in preds]
            prob_matrix.append(probs)
        
        prob_matrix = np.array(prob_matrix)
        
        # Create heatmap
        im = ax.imshow(prob_matrix, cmap='YlOrRd', aspect='auto')
        
        ax.set_xticks(range(len(token_names)))
        ax.set_xticklabels(token_names, rotation=45, ha='right')
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers)
        
        ax.set_xlabel('Token Rank', fontsize=12, fontweight='bold')
        ax.set_ylabel('Layer', fontsize=12, fontweight='bold')
        ax.set_title('Token Prediction Probabilities Across Layers', fontsize=14, fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Probability', fontsize=11, fontweight='bold')
        
        # Add text annotations
        for i in range(len(layers)):
            for j in range(len(token_names)):
                text = ax.text(j, i, f'{prob_matrix[i, j]:.2f}',
                            ha="center", va="center", color="black", fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_comparison_metrics(self,
                               metrics_dict: Dict[str, Dict[int, float]],
                               title: str = "Lens Comparison",
                               figsize: Tuple[int, int] = (12, 6)):
        """
        Compare multiple metrics across layers
        
        Args:
            metrics_dict: Dict[metric_name -> Dict[layer_idx -> value]]
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = ['#2E86AB', '#A23B72', '#F18F01', '#06A77D']
        
        for idx, (metric_name, values) in enumerate(metrics_dict.items()):
            layers = sorted(values.keys())
            vals = [values[l] for l in layers]
            ax.plot(layers, vals, marker='o', label=metric_name,
                   linewidth=2, markersize=6, color=colors[idx % len(colors)])
        
        ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
        ax.set_ylabel('Value', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig