#!/usr/bin/env python3
# Shebang for direct script execution

# Import training components from our custom training module
from src.train import TrainingConfig, train_gpt2

def train_advanced_qa():
    """Execute advanced training with optimized hyperparameters for Q&A learning"""
    # Advanced configuration optimized for complex question-answer patterns
    config = TrainingConfig(
        model_name="gpt2",                              # Base GPT-2 model (117M parameters)
        train_file="data/training_data.txt",            # Comprehensive Q&A training dataset
        output_dir="./models/gpt2-custom",              # Output directory for fine-tuned model
        max_length=64,                                  # Longer sequences for complex Q&A patterns
        num_train_epochs=25,                            # More epochs for better pattern learning
        per_device_train_batch_size=1,                  # Single sample batches for stability
        warmup_steps=20,                                # Extended warmup for stable learning rate
        logging_steps=25,                               # Log every 25 steps for monitoring
        save_steps=100,                                 # Checkpoint every 100 steps
        save_total_limit=3,                             # Keep 3 most recent checkpoints
        seed=42,                                        # Fixed seed for reproducible results
    )
    
    print("🧠 Training advanced Q&A model with comprehensive patterns...")
    train_gpt2(config)                                  # Execute training with advanced config

if __name__ == "__main__":                                # Direct script execution entry point
    train_advanced_qa()                                 # Run advanced training