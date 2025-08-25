#!/usr/bin/env python3
# Shebang for direct script execution
"""
GPT-2 Fine-tuning Script

This script fine-tunes a GPT-2 model on custom text data using HuggingFace Transformers.
Implements best practices for training including proper error handling, logging,
configuration management, and device handling.
"""

# Standard library imports for system operations
import logging                          # For training progress and error tracking
import os                              # Operating system interface
from dataclasses import dataclass      # For structured configuration objects
from pathlib import Path               # Modern path handling
from typing import List, Optional      # Type hints for better code clarity

# PyTorch for deep learning operations
import torch                           # Core PyTorch tensor operations
# HuggingFace ecosystem for transformer models
from datasets import Dataset           # Dataset wrapper for efficient data handling
from transformers import (             # Transformer model components
    GPT2LMHeadModel,                   # GPT-2 language model with head for text generation
    GPT2Tokenizer,                     # Text-to-token converter for GPT-2
    DataCollatorForLanguageModeling,   # Batching utility for language modeling
    Trainer,                           # High-level training orchestrator
    TrainingArguments,                 # Training configuration wrapper
    set_seed,                          # Reproducibility utility
)

# Configure dual logging system for training monitoring
logging.basicConfig(
    level=logging.INFO,                                      # Log INFO level and above
    format='%(asctime)s - %(levelname)s - %(message)s',     # Timestamp and message format
    handlers=[
        logging.StreamHandler(),                             # Output to console for real-time monitoring
        logging.FileHandler('training.log')                 # Output to file for persistent logs
    ]
)
logger = logging.getLogger(__name__)                         # Create logger instance for this module

@dataclass                                                  # Decorator for automatic constructor generation
class TrainingConfig:
    """Training configuration dataclass with all hyperparameters"""
    model_name: str = "gpt2"                              # Base model to fine-tune (gpt2, gpt2-medium, etc.)
    train_file: str = "data/training_data.txt"            # Path to training text file
    output_dir: str = "./models/gpt2-custom"              # Directory to save fine-tuned model
    max_length: int = 128                                 # Maximum token sequence length for training
    num_train_epochs: int = 10                            # Number of complete passes through dataset
    per_device_train_batch_size: int = 1                  # Batch size per GPU/device (kept low for stability)
    warmup_steps: int = 10                                # Steps for learning rate warmup
    logging_steps: int = 1                                # Frequency of logging training metrics
    save_steps: int = 10                                  # Frequency of model checkpointing
    save_total_limit: int = 2                             # Maximum number of checkpoints to keep
    seed: int = 42                                        # Random seed for reproducible training
    
class GPT2Trainer:
    """GPT-2 fine-tuning trainer with best practices and comprehensive error handling"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config                              # Store configuration for use across methods
        self.device = self._get_device()                  # Auto-detect best available hardware
        logger.info(f"Using device: {self.device}")
        
        # Set random seeds for reproducible training across runs
        set_seed(config.seed)                             # HuggingFace transformers seed
        torch.manual_seed(config.seed)                    # PyTorch operations seed
        
    def _get_device(self) -> torch.device:
        """Auto-detect best available computing device with priority order"""
        if torch.cuda.is_available():                     # NVIDIA GPU with CUDA support (highest priority)
            return torch.device("cuda")
        elif torch.backends.mps.is_available():           # Apple Silicon GPU via Metal Performance Shaders
            return torch.device("mps")
        else:                                             # CPU fallback (slowest but universal)
            return torch.device("cpu")
    
    def _load_model_and_tokenizer(self) -> tuple[GPT2LMHeadModel, GPT2Tokenizer]:
        """Load pre-trained GPT-2 model and tokenizer from HuggingFace Hub"""
        try:
            logger.info(f"Loading model: {self.config.model_name}")
            # Load tokenizer first (converts text to tokens GPT-2 understands)
            tokenizer = GPT2Tokenizer.from_pretrained(self.config.model_name)
            # Load the actual neural network model with language modeling head
            model = GPT2LMHeadModel.from_pretrained(self.config.model_name)
            
            # Configure tokenizer for proper padding (GPT-2 doesn't have native pad token)
            tokenizer.pad_token = tokenizer.eos_token      # Use end-of-sequence token for padding
            
            # Move computational graph to selected device (GPU/MPS/CPU)
            model.to(self.device)
            
            logger.info("Model and tokenizer loaded successfully")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e    # Re-raise with context
    
    def _load_training_data(self) -> List[str]:
        """Load and validate training data from text file"""
        train_file = Path(self.config.train_file)          # Convert to Path object for better handling
        
        # Validate file existence before attempting to read
        if not train_file.exists():
            raise FileNotFoundError(f"Training file not found: {train_file}")
        
        try:
            # Read file with UTF-8 encoding to handle international characters
            with open(train_file, 'r', encoding='utf-8') as f:
                # Load lines, strip whitespace, filter empty lines
                texts = [line.strip() for line in f.readlines() if line.strip()]
            
            # Validate that we have actual training data
            if not texts:
                raise ValueError("Training file is empty or contains no valid text")
            
            logger.info(f"Loaded {len(texts)} training examples")
            return texts
            
        except Exception as e:
            logger.error(f"Failed to load training data: {e}")
            raise RuntimeError(f"Data loading failed: {e}") from e    # Chain exceptions for debugging
    
    def _create_dataset(self, texts: List[str], tokenizer: GPT2Tokenizer) -> Dataset:
        """Transform text data into tokenized dataset for model training"""
        try:
            # Create HuggingFace Dataset from raw text list
            dataset = Dataset.from_dict({"text": texts})
            
            def tokenize_function(examples):
                """Convert text to tokens the model can process"""
                tokenized = tokenizer(
                    examples["text"],                     # Input text to tokenize
                    truncation=True,                      # Cut off sequences longer than max_length
                    padding=False,                        # Don't pad sequences (done later by collator)
                    max_length=self.config.max_length     # Maximum sequence length
                )
                # For language modeling, labels are same as input tokens (predict next token)
                tokenized["labels"] = tokenized["input_ids"].copy()
                return tokenized
            
            # Apply tokenization to all examples in parallel batches
            train_dataset = dataset.map(
                tokenize_function,                        # Function to apply to each batch
                batched=True,                             # Process multiple examples at once
                remove_columns=["text"]                   # Remove original text column
            )
            
            logger.info(f"Dataset created with {len(train_dataset)} examples")
            return train_dataset
            
        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            raise RuntimeError(f"Dataset creation failed: {e}") from e    # Preserve error context
    
    def train(self) -> None:
        """Execute the complete training pipeline with error handling"""
        try:
            logger.info("Starting GPT-2 fine-tuning")
            
            # Phase 1: Load pre-trained model and tokenizer from HuggingFace
            model, tokenizer = self._load_model_and_tokenizer()
            
            # Phase 2: Load and prepare training data
            texts = self._load_training_data()              # Read text file
            train_dataset = self._create_dataset(texts, tokenizer)  # Convert to tokenized dataset
            
            # Phase 3: Create data collator for batching sequences
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer,                       # Tokenizer for padding
                mlm=False,                                 # Causal LM (not masked LM)
                pad_to_multiple_of=8,                      # Pad sequences to multiples of 8 for efficiency
            )
            
            # Phase 4: Prepare output directory for model saves
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)   # Create directory if it doesn't exist
            
            # Phase 5: Configure comprehensive training settings
            training_args = TrainingArguments(
                output_dir=str(output_dir),                # Where to save model checkpoints
                overwrite_output_dir=True,                 # Overwrite existing files
                num_train_epochs=self.config.num_train_epochs,        # Training iterations
                per_device_train_batch_size=self.config.per_device_train_batch_size,  # Batch size
                warmup_steps=self.config.warmup_steps,     # Learning rate warmup
                logging_steps=self.config.logging_steps,   # How often to log metrics
                save_steps=self.config.save_steps,         # How often to save checkpoints
                save_total_limit=self.config.save_total_limit,        # Max checkpoints to keep
                prediction_loss_only=True,                # Only compute language modeling loss
                remove_unused_columns=False,               # Keep all dataset columns
                dataloader_num_workers=0,                 # Single-threaded data loading
                seed=self.config.seed,                     # Reproducibility
            )
            
            # Phase 6: Initialize HuggingFace Trainer with all components
            trainer = Trainer(
                model=model,                               # The GPT-2 model to train
                args=training_args,                        # Training configuration
                data_collator=data_collator,               # Batching strategy
                train_dataset=train_dataset,               # Tokenized training data
            )
            
            # Phase 7: Execute training loop
            logger.info("Starting training...")
            trainer.train()                                # Run the actual training
            
            # Phase 8: Save the fine-tuned model
            logger.info("Saving model...")
            trainer.save_model()                           # Save model weights and config
            tokenizer.save_pretrained(str(output_dir))     # Save tokenizer separately
            
            logger.info("Training completed successfully!")
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise                                          # Re-raise exception for caller handling

def train_gpt2(config: Optional[TrainingConfig] = None) -> None:
    """Public API function for GPT-2 training with default configuration"""
    if config is None:                                    # Use default settings if none provided
        config = TrainingConfig()
    
    trainer = GPT2Trainer(config)                         # Initialize trainer with config
    trainer.train()                                       # Execute training pipeline

if __name__ == "__main__":                                # Direct script execution entry point
    train_gpt2()                                          # Run training with default settings
