# src/evaluation.py
import jiwer

def calculate_wer(reference, hypothesis):
    """
    Calculates the Word Error Rate (WER) between a reference and a hypothesis.
    """
    if not reference:
        print("Warning: Reference text is empty. WER will be inaccurate.")
        return 1.0 if hypothesis else 0.0
        
    # Define a standard text cleaning transformation
    transformation = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.RemovePunctuation(),
        jiwer.SentencesToListOfWords(word_delimiter=" ")
    ])

    # Calculate WER
    wer = jiwer.wer(
        reference,
        hypothesis,
        truth_transform=transformation,
        hypothesis_transform=transformation
    )
    return wer