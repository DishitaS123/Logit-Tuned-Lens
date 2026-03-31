"""
Logit Lens and Tuned Lens Implementations

Based on:
- "Interpreting GPT: The Logit Lens" (nostalgebraist, 2020)
- "Eliciting Latent Predictions from Transformers with the Tuned Lens" 
  (Belrose et al., 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class LensConfig:
    """Configuration for lens extraction"""
    layer_indices: Optional[List[int]] = None  # which layers to extract from
    normalize_logits: bool = True
    temperature: float = 1.0
    

class LogitLens:
    """
    Logit Lens: Extract predictions at intermediate layers
    
    The logit lens applies the language model's unembedding matrix
    to intermediate layer activations to see what the model "believes"
    at each layer.
    
    Formally: For layer l with activation h_l, we compute:
        logits_l = h_l @ W_unembedding^T
        pred_l = softmax(logits_l / temperature)
    """
    
    def __init__(self, model, config: Optional[LensConfig] = None):
        """
        Args:
            model: HuggingFace language model (e.g., GPT-2)
            config: LensConfig object
        """
        self.model = model
        self.config = config or LensConfig()
        
        # Get unembedding matrix
        if hasattr(model, 'lm_head'):
            self.unembedding = model.lm_head.weight  # (vocab_size, hidden_dim)
        elif hasattr(model, 'get_output_embeddings'):
            self.unembedding = model.get_output_embeddings().weight
        else:
            raise ValueError("Could not find unembedding matrix in model")
        
        # Get number of layers
        if hasattr(model, 'transformer'):
            self.num_layers = len(model.transformer.h)
        elif hasattr(model, 'gpt_neox'):
            self.num_layers = len(model.gpt_neox.layers)
        else:
            self.num_layers = len(model.model.layers) if hasattr(model, 'model') else None
        
        self.layer_indices = (self.config.layer_indices or 
                            list(range(self.num_layers)))
        
    def get_predictions(self, 
                       hidden_states: torch.Tensor,
                       layer_idx: int,
                       temperature: float = 1.0) -> torch.Tensor:
        """
        Get probability distribution over vocabulary from layer activations
        
        Args:
            hidden_states: (batch, seq_len, hidden_dim)
            layer_idx: which layer this came from
            temperature: temperature for softmax
            
        Returns:
            (batch, seq_len, vocab_size) probability distribution
        """
        # Compute logits
        logits = hidden_states @ self.unembedding.T
        
        if self.config.normalize_logits:
            logits = logits - logits.mean(dim=-1, keepdim=True)
        
        # Apply temperature and softmax
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        
        return probs
    
    def extract_predictions(self, 
                          input_ids: torch.Tensor,
                          attention_mask: Optional[torch.Tensor] = None,
                          return_all_layers: bool = True) -> Dict[int, torch.Tensor]:
        """
        Extract predictions from all intermediate layers
        
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            return_all_layers: if True, return predictions from all layers
            
        Returns:
            Dict mapping layer_idx -> (batch, seq_len, vocab_size) probabilities
        """
        predictions = {}
        
        # Hook function to capture hidden states
        def hook_fn(name):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                else:
                    hidden = output
                
                # Get layer index from hook name
                layer_idx = int(name.split('.')[-2]) if '.' in name else 0
                
                if layer_idx in self.layer_indices:
                    probs = self.get_predictions(
                        hidden, 
                        layer_idx,
                        self.config.temperature
                    )
                    predictions[layer_idx] = probs.detach().cpu()
            
            return hook
        
        # Register hooks
        handles = []
        model = self.model
        
        if hasattr(model, 'transformer'):
            for idx, layer in enumerate(model.transformer.h):
                handle = layer.register_forward_hook(hook_fn(f'layer_{idx}'))
                handles.append(handle)
        elif hasattr(model, 'model'):
            for idx, layer in enumerate(model.model.layers):
                handle = layer.register_forward_hook(hook_fn(f'layer_{idx}'))
                handles.append(handle)
        
        try:
            # Forward pass
            with torch.no_grad():
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )
            
            # Get final layer predictions
            if hasattr(outputs, 'logits'):
                final_logits = outputs.logits
                final_probs = F.softmax(final_logits / self.config.temperature, dim=-1)
                predictions[self.num_layers - 1] = final_probs.cpu()
        
        finally:
            # Remove hooks
            for handle in handles:
                handle.remove()
        
        return predictions


class TunedLens(nn.Module):
    """
    Tuned Lens: Learned affine probes for each layer
    
    Rather than using the fixed unembedding matrix, the tuned lens trains
    a separate affine probe (Wx + b) for each layer to decode activations
    into vocabulary predictions. This is more flexible and typically more
    accurate than the logit lens.
    
    The probes are trained to minimize cross-entropy between predicted and
    actual next tokens.
    """
    
    def __init__(self, model, num_layers: int, hidden_dim: int, vocab_size: int):
        """
        Args:
            model: Reference model (for unembedding initialization)
            num_layers: Number of transformer layers
            hidden_dim: Hidden dimension size
            vocab_size: Vocabulary size
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        
        # Create affine probes for each layer
        self.probes = nn.ModuleList([
            nn.Linear(hidden_dim, vocab_size) 
            for _ in range(num_layers)
        ])
        
        # Initialize probes with unembedding matrix
        if hasattr(model, 'lm_head'):
            unembedding = model.lm_head.weight.data
        elif hasattr(model, 'get_output_embeddings'):
            unembedding = model.get_output_embeddings().weight.data
        else:
            unembedding = None
        
        if unembedding is not None:
            for probe in self.probes:
                with torch.no_grad():
                    probe.weight.copy_(unembedding)
                    probe.bias.zero_()
    
    def forward(self, 
                hidden_states: torch.Tensor,
                layer_idx: int,
                temperature: float = 1.0) -> torch.Tensor:
        """
        Decode hidden states using the tuned probe for a specific layer
        
        Args:
            hidden_states: (batch, seq_len, hidden_dim)
            layer_idx: Which layer index
            temperature: Temperature for softmax
            
        Returns:
            (batch, seq_len, vocab_size) probability distribution
        """
        logits = self.probes[layer_idx](hidden_states)
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return probs
    
    def get_all_predictions(self, 
                           hidden_states_list: List[torch.Tensor],
                           temperature: float = 1.0) -> List[torch.Tensor]:
        """
        Get predictions from all layers at once
        
        Args:
            hidden_states_list: List of (batch, seq_len, hidden_dim) tensors
            temperature: Temperature for softmax
            
        Returns:
            List of (batch, seq_len, vocab_size) probability distributions
        """
        return [
            self.forward(h, i, temperature)
            for i, h in enumerate(hidden_states_list)
        ]


class TunedLensTrainer:
    """Train tuned lens probes on a dataset"""
    
    def __init__(self, model, tuned_lens: TunedLens, device: str = 'cuda'):
        """
        Args:
            model: Reference language model
            tuned_lens: TunedLens module to train
            device: Device to train on
        """
        self.model = model.to(device)
        self.tuned_lens = tuned_lens.to(device)
        self.device = device
        self.num_layers = tuned_lens.num_layers
        
        # Freeze model weights
        for param in self.model.parameters():
            param.requires_grad = False
    
    def train_epoch(self, 
                   dataloader: DataLoader,
                   optimizer: torch.optim.Optimizer,
                   layer_idx: Optional[int] = None) -> float:
        """
        Train for one epoch
        
        Args:
            dataloader: DataLoader with input_ids
            optimizer: Optimizer
            layer_idx: If specified, only train this layer's probe
            
        Returns:
            Average loss
        """
        self.tuned_lens.train()
        total_loss = 0.0
        
        for batch in dataloader:
            input_ids = batch.to(self.device)
            
            # Forward pass through model to get hidden states
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    output_hidden_states=True
                )
                hidden_states = outputs.hidden_states  # List of (batch, seq_len, hidden_dim)
            
            # Get target next tokens
            target_ids = input_ids[:, 1:]  # Shift by 1
            target_ids = target_ids.contiguous().view(-1)
            
            # Compute loss for specified layer(s)
            loss = 0.0
            if layer_idx is not None:
                layers_to_train = [layer_idx + 1]
            else:
                layers_to_train = range(1, len(hidden_states))
            
            for l in layers_to_train:
                probe_idx = l - 1
                if probe_idx < self.num_layers:
                    h = hidden_states[l][:, :-1]  # Remove last position
                    h_flat = h.reshape(-1, h.size(-1))  # (batch*seq_len, hidden_dim)
                    
                    # Get predictions from tuned probe
                    logits = self.tuned_lens.probes[probe_idx](h_flat)
                    
                    # Cross entropy loss
                    loss += F.cross_entropy(logits, target_ids, reduction='mean')
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.tuned_lens.parameters(), 
                max_norm=1.0
            )
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def extract_predictions(self, 
                           input_ids: torch.Tensor,
                           attention_mask: Optional[torch.Tensor] = None) -> Dict[int, torch.Tensor]:
        """
        Extract predictions from all trained probes
        
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            
        Returns:
            Dict mapping layer_idx -> (batch, seq_len, vocab_size) probabilities
        """
        predictions = {}
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device) if attention_mask is not None else None,
                output_hidden_states=True
            )
            hidden_states = outputs.hidden_states
        
        for l in range(1, len(hidden_states)):
            probe_idx = l - 1
            if probe_idx < self.num_layers:
                probs = self.tuned_lens(hidden_states[l], probe_idx)
                predictions[probe_idx] = probs.cpu()
        
        return predictions


# Analysis utilities
def get_top_k_predictions(probs: torch.Tensor, k: int = 5) -> List[List[str]]:
    """Get top-k predictions from probability distributions"""
    values, indices = torch.topk(probs, k, dim=-1)
    return indices.cpu().numpy()


def compute_kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Compute KL(p || q)"""
    p = p + eps
    q = q + eps
    return torch.sum(p * (torch.log(p) - torch.log(q)), dim=-1)


def compute_entropy(probs: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Compute entropy of probability distribution"""
    probs = probs + eps
    return -torch.sum(probs * torch.log(probs), dim=-1)
