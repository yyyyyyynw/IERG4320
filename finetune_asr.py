# finetune_asr.py
import os
import argparse
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    Trainer,
    TrainingArguments
)
import librosa
from dataclasses import dataclass
from typing import Dict, List, Union

# 1. Define Data Collator
@dataclass
class DataCollatorForCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(
                label_features,
                padding=self.padding,
                return_tensors="pt",
            )

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels

        return batch

# 2. Define Dataset Preparation Function
def prepare_dataset(batch, processor, target_sampling_rate=16000):
    audio_path = batch["path"]
    try:
        speech_array, _ = librosa.load(audio_path, sr=target_sampling_rate)
        processed_batch = processor(speech_array, sampling_rate=target_sampling_rate, text=batch["sentence"])
        
        batch["input_values"] = processed_batch.input_values[0]
        batch["labels"] = processed_batch.labels
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        batch["input_values"] = []
        batch["labels"] = []

    return batch

# 3. Main Finetuning Logic
def main(args):
    # Setup paths
    output_dir = "./models/my_finetuned_model"
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset from CSV
    print(f"Loading metadata from: {args.dataset_path}")
    df = pd.read_csv(args.dataset_path)
    dataset_dir = os.path.dirname(os.path.abspath(args.dataset_path))
    df['path'] = df['file_name'].apply(lambda x: os.path.join(dataset_dir, x))
    
    df = df[df['path'].apply(os.path.exists)]
    print(f"Found {len(df)} existing audio files.")
    custom_dataset = Dataset.from_pandas(df)

    # Load pretrained model and processor
    model_name = "facebook/wav2vec2-base-960h"
    print(f"Loading pre-trained components: {model_name}")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    
    # Freeze the feature encoder
    model.freeze_feature_encoder()

    # Preprocess the dataset
    print("Preprocessing dataset...")
    custom_dataset = custom_dataset.map(
        lambda batch: prepare_dataset(batch, processor),
        num_proc=1 # Use a single process to avoid potential issues on Windows
    )
    
    original_size = len(custom_dataset)
    custom_dataset = custom_dataset.filter(lambda example: len(example['input_values']) > 0)
    if len(custom_dataset) < original_size:
        print(f"Filtered out {original_size - len(custom_dataset)} corrupted samples.")

    # Instantiate data collator
    data_collator = DataCollatorForCTCWithPadding(processor=processor, padding=True)

    # Define training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        group_by_length=True,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(),
        save_steps=500,
        logging_steps=50,
        learning_rate=1e-4,
        weight_decay=0.005,
        warmup_steps=1000,
        save_total_limit=2,
    )

    # Instantiate Trainer
    trainer = Trainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        train_dataset=custom_dataset,
        tokenizer=processor.feature_extractor,
    )

    # Start training
    print("\n" + "="*30 + "\n   STARTING MODEL FINETUNING   \n" + "="*30 + "\n")
    trainer.train()

    # Save final model and processor
    print("Training finished. Saving final components.")
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Model and processor saved to: {output_dir}")

# 4. Script Entry Point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune a Wav2Vec2 ASR model.")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the metadata.csv file.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size per device.")
    
    parsed_args = parser.parse_args()
    
    if torch.cuda.is_available():
        print(f"CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available. Training on CPU will be very slow.")

    main(parsed_args)