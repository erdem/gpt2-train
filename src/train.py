#!/usr/bin/env python3

import os
import torch
from datasets import Dataset
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

def train_gpt2():
    # Load pre-trained GPT-2 model and tokenizer
    model_name = "gpt2"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    # Add padding token
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load training data
    train_file = "data/training_data.txt"
    with open(train_file, 'r') as f:
        texts = f.read().strip().split('\n')
    
    # Create dataset
    dataset = Dataset.from_dict({"text": texts})
    
    def tokenize_function(examples):
        tokenized = tokenizer(examples["text"], truncation=True, padding=False, max_length=128)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    train_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./models/gpt2-custom",
        overwrite_output_dir=True,
        num_train_epochs=10,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        warmup_steps=10,
        logging_steps=1,
        save_steps=10,
        save_total_limit=2,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )
    
    # Train the model
    print("Starting training...")
    trainer.train()
    
    # Save the model
    print("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained("./models/gpt2-custom")
    
    print("Training completed!")

if __name__ == "__main__":
    train_gpt2()