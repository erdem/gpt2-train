#!/usr/bin/env python3
# Shebang for direct script execution
"""
GPT-2 Inference Script

This script provides inference capabilities for fine-tuned GPT-2 models.
Implements best practices including proper error handling, logging, 
configuration management, and device handling.
"""

# Standard library imports for system operations
import logging                                         # For inference monitoring and debugging
from dataclasses import dataclass                      # For structured configuration objects
from pathlib import Path                               # Modern path handling utilities
from typing import Optional, Tuple                     # Type hints for better code clarity

# PyTorch for tensor operations and model loading
import torch                                           # Core tensor computation library
# HuggingFace transformers for pre-trained models
from transformers import GPT2LMHeadModel, GPT2Tokenizer  # GPT-2 model and tokenizer components

# Configure logging for inference monitoring
logging.basicConfig(
    level=logging.INFO,                                      # Log INFO level and above
    format='%(asctime)s - %(levelname)s - %(message)s'     # Timestamp and message format
)
logger = logging.getLogger(__name__)                         # Create logger instance for this module

@dataclass                                                  # Decorator for automatic constructor generation
class InferenceConfig:
    """Inference configuration with generation parameters"""
    model_path: str = "./models/gpt2-custom"              # Path to fine-tuned model
    fallback_model: str = "gpt2"                          # Base model if custom model fails
    max_new_tokens: int = 20                              # Maximum tokens to generate in response
    temperature: float = 0.7                              # Randomness control (0.0=deterministic, 1.0=random)
    do_sample: bool = True                                # Enable probabilistic sampling
    top_k: int = 50                                       # Limit sampling to top K probable tokens
    top_p: float = 0.9                                    # Nucleus sampling threshold
    repetition_penalty: float = 1.0                       # Penalty for repeating tokens (1.0=no penalty)
    
class GPT2Inferencer:
    """GPT-2 model inference handler with comprehensive error handling and fallback"""
    
    def __init__(self, config: InferenceConfig):
        self.config = config                              # Store configuration for generation parameters
        self.device = self._get_device()                  # Auto-detect best available hardware
        self.model: Optional[GPT2LMHeadModel] = None      # Will hold loaded model instance
        self.tokenizer: Optional[GPT2Tokenizer] = None    # Will hold tokenizer instance
        
        logger.info(f"Initialized GPT2Inferencer with device: {self.device}")
        
    def _get_device(self) -> torch.device:
        """Auto-detect optimal computing device with priority order"""
        if torch.cuda.is_available():                     # NVIDIA GPU with CUDA (fastest)
            return torch.device("cuda")
        elif torch.backends.mps.is_available():           # Apple Silicon GPU via Metal (fast on Mac)
            return torch.device("mps")
        else:                                             # CPU fallback (slowest but universal)
            return torch.device("cpu")
    
    def _validate_model_path(self, model_path: str) -> bool:
        """Check if model directory contains all required files for loading"""
        path = Path(model_path)                           # Convert to Path object
        required_files = ["config.json", "tokenizer_config.json"]  # Essential model files
        
        if not path.exists():                            # Directory must exist
            return False
            
        # Check that all required files are present in the directory
        return all((path / file).exists() for file in required_files)
    
    def load_model(self) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
        """Load model with fallback strategy: custom model first, then base model"""
        # Strategy 1: Try loading fine-tuned custom model first
        if self._validate_model_path(self.config.model_path):
            try:
                logger.info(f"Loading custom model from: {self.config.model_path}")
                # Load fine-tuned model weights and architecture
                model = GPT2LMHeadModel.from_pretrained(self.config.model_path)
                # Load associated tokenizer (vocabulary and encoding rules)
                tokenizer = GPT2Tokenizer.from_pretrained(self.config.model_path)
                
                # Configure tokenizer (GPT-2 lacks native padding token)
                tokenizer.pad_token = tokenizer.eos_token    # Use EOS token for padding
                
                # Move model to selected hardware device
                model.to(self.device)
                model.eval()                                 # Set to evaluation mode (disable dropout)
                
                # Store references for later use
                self.model = model
                self.tokenizer = tokenizer
                
                logger.info("Custom model loaded successfully")
                return model, tokenizer
                
            except Exception as e:
                logger.warning(f"Failed to load custom model: {e}")
                logger.info(f"Falling back to base model: {self.config.fallback_model}")
        else:
            logger.warning(f"Custom model not found at: {self.config.model_path}")
            logger.info(f"Loading base model: {self.config.fallback_model}")
        
        # Strategy 2: Load fallback base model from HuggingFace Hub
        try:
            # Download and load base GPT-2 model
            model = GPT2LMHeadModel.from_pretrained(self.config.fallback_model)
            tokenizer = GPT2Tokenizer.from_pretrained(self.config.fallback_model)
            
            # Apply same configuration as custom model
            tokenizer.pad_token = tokenizer.eos_token      # Configure padding token
            model.to(self.device)                          # Move to hardware device
            model.eval()                                   # Set evaluation mode
            
            # Store references
            self.model = model
            self.tokenizer = tokenizer
            
            logger.info("Base model loaded successfully")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Failed to load any model: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e    # Critical failure
    
    def _validate_input(self, prompt: str) -> str:
        """Validate and sanitize user input prompt"""
        # Type validation
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string")
        
        # Clean whitespace
        prompt = prompt.strip()                           # Remove leading/trailing whitespace
        if not prompt:                                    # Check for empty string
            raise ValueError("Prompt cannot be empty")
        
        # Prevent memory issues with very long prompts
        max_prompt_length = 512                          # Reasonable limit for input length
        if len(prompt) > max_prompt_length:
            logger.warning(f"Prompt truncated from {len(prompt)} to {max_prompt_length} characters")
            prompt = prompt[:max_prompt_length]           # Truncate to limit
        
        return prompt
    
    def generate_response(self, prompt: str) -> str:
        """Generate text response using loaded model with comprehensive parameters"""
        # Ensure model is loaded before generation
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            # Phase 1: Validate and clean input prompt
            prompt = self._validate_input(prompt)
            
            # Phase 2: Convert text to tokens the model understands
            inputs = self.tokenizer(
                prompt,                                    # Input text to tokenize
                return_tensors="pt",                       # Return PyTorch tensors
                padding=False,                             # Don't pad (single sequence)
                truncation=False                           # Don't truncate (already validated length)
            )
            
            # Move token tensors to the same device as model
            input_ids = inputs['input_ids'].to(self.device)         # Token IDs
            attention_mask = torch.ones_like(input_ids).to(self.device)  # Attention mask for all tokens
            
            # Phase 3: Generate response using model
            with torch.no_grad():                          # Disable gradient computation for inference
                outputs = self.model.generate(
                    input_ids,                             # Input token sequence
                    attention_mask=attention_mask,         # Which tokens to attend to
                    max_new_tokens=self.config.max_new_tokens,        # Max additional tokens
                    num_return_sequences=1,                # Generate single response
                    temperature=self.config.temperature,   # Sampling randomness
                    do_sample=self.config.do_sample,       # Enable probabilistic sampling
                    top_k=self.config.top_k,               # Top-K filtering
                    top_p=self.config.top_p,               # Nucleus sampling threshold
                    repetition_penalty=self.config.repetition_penalty,  # Reduce repetition
                    pad_token_id=self.tokenizer.eos_token_id,         # Padding token ID
                    eos_token_id=self.tokenizer.eos_token_id,         # End-of-sequence token ID
                )
            
            # Phase 4: Convert generated tokens back to human-readable text
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            return response
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise RuntimeError(f"Response generation failed: {e}") from e    # Preserve error context

def load_model(config: Optional[InferenceConfig] = None) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """Convenience function to load model with default configuration"""
    if config is None:                                    # Use default settings if none provided
        config = InferenceConfig()
    
    inferencer = GPT2Inferencer(config)                   # Create inferencer instance
    return inferencer.load_model()                        # Load and return model components

def generate_response(
    model: GPT2LMHeadModel,                               # Pre-loaded GPT-2 model
    tokenizer: GPT2Tokenizer,                             # Pre-loaded tokenizer
    prompt: str,                                          # Input text prompt
    config: Optional[InferenceConfig] = None              # Optional generation config
) -> str:
    """Convenience function for generation with pre-loaded model and tokenizer"""
    if config is None:                                    # Use default generation parameters
        config = InferenceConfig()
    
    # Create temporary inferencer instance with existing components
    inferencer = GPT2Inferencer(config)
    inferencer.model = model                              # Use provided model
    inferencer.tokenizer = tokenizer                      # Use provided tokenizer
    
    return inferencer.generate_response(prompt)           # Generate and return response

def main(config: Optional[InferenceConfig] = None) -> None:
    """Interactive command-line interface for chatting with the model"""
    if config is None:                                    # Use default configuration
        config = InferenceConfig()
    
    try:
        # Phase 1: Initialize inference system
        inferencer = GPT2Inferencer(config)
        
        print("Loading model...")
        inferencer.load_model()                           # Load model with fallback strategy
        
        # Phase 2: Start interactive chat loop
        print("✅ Model loaded successfully!")
        print("💬 Interactive GPT-2 Chat (type 'quit' to exit)")
        print("-" * 50)
        
        while True:                                       # Continuous interaction loop
            try:
                # Get user input
                question = input("\n🔹 Question: ").strip()
                
                # Check for exit commands
                if question.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                # Validate input
                if not question:
                    print("❌ Please enter a question.")
                    continue
                
                # Generate and display response
                response = inferencer.generate_response(question)
                print(f"🤖 Answer: {response}")
                
            except KeyboardInterrupt:                     # Handle Ctrl+C gracefully
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:                        # Handle inference errors
                logger.error(f"Error during inference: {e}")
                print(f"❌ Error: {e}")
                
    except Exception as e:                                # Handle initialization errors
        logger.error(f"Failed to start interactive session: {e}")
        print(f"❌ Failed to load model: {e}")

if __name__ == "__main__":                                # Direct script execution entry point
    main()                                               # Start interactive session