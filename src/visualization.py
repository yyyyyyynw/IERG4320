# src/visualization.py
import matplotlib.pyplot as plt
import librosa
import os

def plot_waveform(audio_path, output_path, title="Audio Waveform"):
    """
    Loads an audio file, plots its waveform, and saves it as an image.
    """
    print(f"Generating waveform plot for {audio_path}...")
    try:
        y, sr = librosa.load(audio_path, sr=None)
        
        plt.figure(figsize=(12, 4))
        librosa.display.waveshow(y, sr=sr, alpha=0.8)
        plt.title(title)
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close() # Important for web apps to free up memory
        print(f"Waveform plot saved to {output_path}")
    except Exception as e:
        print(f"Could not generate waveform for {audio_path}: {e}")

def plot_wer_comparison(base_wer, finetuned_wer, output_path):
    """
    Creates and saves a bar chart comparing model WERs.
    """
    print("Generating WER comparison plot...")
    models = ['Base Model', 'Fine-tuned Model']
    wers = [base_wer * 100, finetuned_wer * 100] # Convert to percentage

    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, wers, color=['skyblue', 'salmon'])
    
    plt.ylabel('Word Error Rate (%)')
    plt.title('Model Performance Comparison (Lower is Better)')
    plt.ylim(0, max(wers) * 1.2 if max(wers) > 0 else 10)

    # Add data labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, f'{yval:.2f}%', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close() # Important for web apps
    print(f"WER comparison plot saved to {output_path}")