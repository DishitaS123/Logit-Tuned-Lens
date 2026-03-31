"""
Example usage of Logit Lens and Tuned Lens implementations

This script demonstrates:
1. Loading a pretrained language model
2. Running the logit lens
3. Analyzing predictions at intermediate layers
4. Creating visualizations
"""

import torch
import torch.optim as optim
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

from lenses import LogitLens, TunedLens, TunedLensTrainer, LensConfig
from analysis import LensAnalyzer, LensVisualizer


def example_logit_lens():
    """Example: Apply logit lens to GPT-2"""
    print("=" * 80)
    print("LOGIT LENS EXAMPLE")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model and tokenizer
    print("\n1. Loading GPT-2 model and tokenizer...")
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    model.eval()
    
    # Example text
    text = "The quick brown fox jumps over the lazy"
    print(f"   Text: {text}")
    
    # Tokenize
    input_ids = tokenizer.encode(text, return_tensors='pt').to(device)
    print(f"   Input shape: {input_ids.shape}")
    
    # Create logit lens
    print("\n2. Creating and applying logit lens...")
    config = LensConfig(
        normalize_logits=True,
        temperature=1.0
    )
    lens = LogitLens(model, config)
    
    # Extract predictions from all layers
    predictions = lens.extract_predictions(input_ids)
    print(f"   Extracted predictions from {len(predictions)} layers")
    
    # Analyze predictions
    print("\n3. Analyzing predictions...")
    analyzer = LensAnalyzer(tokenizer)
    
    # Get target (next token)
    target_ids = input_ids[:, 1:]
    
    # Compute metrics
    accuracies = analyzer.compute_prediction_accuracy(predictions, target_ids)
    ranks = analyzer.compute_rank_of_target(predictions, target_ids)
    kl_divs = analyzer.compute_kl_divergence(predictions)
    entropies = analyzer.compute_entropy(predictions)
    
    print("   Accuracy progression:")
    for layer in sorted(accuracies.keys()):
        print(f"      Layer {layer}: {accuracies[layer]:.3f}")
    
    print("\n   KL divergence from final layer:")
    for layer in sorted(kl_divs.keys())[:5]:  # Show first 5
        print(f"      Layer {layer}: {kl_divs[layer].mean():.3f} ± {kl_divs[layer].std():.3f}")
    
    # Create visualizations
    print("\n4. Creating visualizations...")
    visualizer = LensVisualizer(analyzer)
    
    fig1 = visualizer.plot_accuracy_progression(accuracies)
    fig1.savefig('logit_lens_accuracy.png', dpi=150, bbox_inches='tight')
    print("   Saved: logit_lens_accuracy.png")
    
    fig2 = visualizer.plot_kl_divergence(kl_divs)
    fig2.savefig('logit_lens_kl_divergence.png', dpi=150, bbox_inches='tight')
    print("   Saved: logit_lens_kl_divergence.png")
    
    fig3 = visualizer.plot_rank_progression(ranks)
    fig3.savefig('logit_lens_rank.png', dpi=150, bbox_inches='tight')
    print("   Saved: logit_lens_rank.png")
    
    fig4 = visualizer.plot_entropy_progression(entropies)
    fig4.savefig('logit_lens_entropy.png', dpi=150, bbox_inches='tight')
    print("   Saved: logit_lens_entropy.png")
    
    # Show example predictions at different layers
    print("\n5. Example predictions at different positions:")
    position = 2  # "brown"
    token_preds = analyzer.get_token_predictions(predictions, input_ids, position, top_k=5)
    
    print(f"\n   Position {position} (token: {tokenizer.decode([input_ids[0, position].item()])})")
    for layer in [0, 6, 12]:
        if layer in token_preds:
            print(f"      Layer {layer}: {token_preds[layer][:3]}")
    
    return model, tokenizer, predictions


def example_tuned_lens(model=None, tokenizer=None):
    """Example: Train and apply tuned lens"""
    print("\n" + "=" * 80)
    print("TUNED LENS EXAMPLE")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Use provided model or load new one
    if model is None:
        print("\n1. Loading GPT-2 model...")
        model_name = "gpt2"
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
    
    model.eval()
    
    # Get model dimensions
    hidden_dim = model.config.n_embd
    vocab_size = model.config.vocab_size
    num_layers = model.config.n_layer
    
    print(f"   Model: hidden_dim={hidden_dim}, vocab_size={vocab_size}, num_layers={num_layers}")
    
    # Create tuned lens
    print("\n2. Creating tuned lens...")
    tuned_lens = TunedLens(model, num_layers, hidden_dim, vocab_size)
    tuned_lens = tuned_lens.to(device)
    
    # Create dummy training data (in practice, use real data)
    print("\n3. Preparing training data...")
    
    # Ensure tokenizer has pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is a fascinating field of study",
        "Transformers have revolutionized natural language processing",
        "Large language models exhibit emergent capabilities",
        "Interpretability is crucial for understanding neural networks"
    ]
    
    all_input_ids = []
    for text in texts:
        ids = tokenizer.encode(text, return_tensors='pt')[0, :50]  # Truncate to 50 tokens
        all_input_ids.append(ids)
    
    # Pad to same length
    max_len = max(len(ids) for ids in all_input_ids)
    padded_ids = []
    for ids in all_input_ids:
        padded = torch.cat([ids, torch.full((max_len - len(ids),), tokenizer.pad_token_id)])
        padded_ids.append(padded)
    
    input_tensor = torch.stack(padded_ids)
    dataset = padded_ids
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    print(f"   Created dataset with {len(dataset)} examples")
    
    # Train tuned lens
    print("\n4. Training tuned lens probes...")
    optimizer = optim.Adam(tuned_lens.parameters(), lr=1e-3)
    trainer = TunedLensTrainer(model, tuned_lens, device)
    
    num_epochs = 3
    for epoch in range(num_epochs):
        loss = trainer.train_epoch(dataloader, optimizer)
        print(f"   Epoch {epoch+1}/{num_epochs}: Loss = {loss:.4f}")
    
    # Evaluate tuned lens
    print("\n5. Evaluating tuned lens...")
    model.eval()
    tuned_lens.eval()
    
    # Get predictions with tuned lens
    with torch.no_grad():
        test_text = "The quick brown fox"
        test_ids = tokenizer.encode(test_text, return_tensors='pt').to(device)
        outputs = model(test_ids, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        
        # Get tuned lens predictions
        tuned_predictions = {}
        for l in range(1, len(hidden_states)):
            layer_idx = l - 1
            h = hidden_states[l]
            probs = tuned_lens.forward(h, layer_idx)
            tuned_predictions[layer_idx] = probs.detach().cpu()
        
        print(f"   Got predictions from {len(tuned_predictions)} layers")
    
    # Compare with logit lens
    print("\n6. Comparing with logit lens...")
    lens = LogitLens(model)
    logit_predictions = lens.extract_predictions(test_ids)
    
    analyzer = LensAnalyzer(tokenizer)
    visualizer = LensVisualizer(analyzer)
    
    # Extract accuracies for comparison
    target_ids = test_ids[:, 1:]
    
    logit_acc = analyzer.compute_prediction_accuracy(logit_predictions, target_ids)
    tuned_acc = analyzer.compute_prediction_accuracy(tuned_predictions, target_ids)
    
    # Compute average accuracy
    print(f"   Logit Lens average accuracy: {np.mean(list(logit_acc.values())):.4f}")
    print(f"   Tuned Lens average accuracy: {np.mean(list(tuned_acc.values())):.4f}")
    
    # Visualize comparison
    metrics_dict = {
        'Logit Lens': logit_acc,
        'Tuned Lens': tuned_acc
    }
    fig = visualizer.plot_comparison_metrics(metrics_dict, 
                                            title="Logit Lens vs. Tuned Lens Accuracy")
    fig.savefig('lens_comparison.png', dpi=150, bbox_inches='tight')
    print("   Saved: lens_comparison.png")
    
    return tuned_lens, tuned_predictions


def example_detailed_analysis():
    """Run detailed analysis with multiple examples"""
    print("\n" + "=" * 80)
    print("DETAILED ANALYSIS")
    print("=" * 80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    print("\nLoading model...")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model.eval()
    
    # Test texts with different characteristics
    test_texts = [
        "The capital of France is",  # Straightforward
        "In machine learning, we often use",  # Common pattern
        "The weather today is",  # Variable
    ]
    
    analyzer = LensAnalyzer(tokenizer)
    visualizer = LensVisualizer(analyzer)
    
    all_accuracies = []
    
    for text in test_texts:
        print(f"\n  Analyzing: '{text}'")
        
        input_ids = tokenizer.encode(text, return_tensors='pt').to(device)
        lens = LogitLens(model)
        predictions = lens.extract_predictions(input_ids)
        
        target_ids = input_ids[:, 1:]
        accuracies = analyzer.compute_prediction_accuracy(predictions, target_ids)
        
        avg_acc = np.mean(list(accuracies.values()))
        print(f"    Average accuracy: {avg_acc:.4f}")
        
        all_accuracies.append(accuracies)
    
    # Visualize multiple examples
    if all_accuracies:
        print("\n  Creating comparison visualization...")
        metrics = {
            f"Example {i+1}": acc 
            for i, acc in enumerate(all_accuracies)
        }
        fig = visualizer.plot_comparison_metrics(metrics)
        fig.savefig('multiple_examples.png', dpi=150, bbox_inches='tight')
        print("  Saved: multiple_examples.png")


if __name__ == "__main__":
    print("\nLogit Lens & Tuned Lens Examples\n")
    
    # Run examples
    model, tokenizer, predictions = example_logit_lens()
    tuned_lens, tuned_preds = example_tuned_lens(model, tokenizer)
    example_detailed_analysis()
    
    print("\n" + "=" * 80)
    print("Examples completed! Check output PNG files for visualizations.")
    print("=" * 80)
