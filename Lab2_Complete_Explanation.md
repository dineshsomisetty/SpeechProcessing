# Lab 2: Speech Sound Classification - Complete Explanation
## Phoneme Extraction from Speech Signals

**Author:** Penumarthi Hima Varshini [BL.EN.U4AIE23046]

---

## 🎯 Lab Overview

This lab demonstrates **automatic phoneme extraction** from speech using a pre-trained deep learning model (Wav2Vec2). It shows how AI can:
- Recognize speech and convert it to text
- Identify individual phonemes (smallest units of sound)
- Measure the duration of each phoneme
- Classify sounds as voiced or unvoiced

---

## 📚 SECTION 1: Setup and Mounting Google Drive

### Code:
```python
from google.colab import drive
drive.mount('/content/drive')
```

### Output:
```
Mounted at /content/drive
```

### 📊 Interpretation:
- **What's Happening**: Connects Google Colab to your Google Drive
- **Why**: Allows access to audio files stored in Drive
- **Result**: Drive is now accessible at `/content/drive/`

---

## 📦 SECTION 2: Import Libraries

### Code:
```python
import torch
import torchaudio
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
```

### 📊 Interpretation:

**Libraries Used:**

1. **torch & torchaudio**: PyTorch deep learning framework and audio processing
2. **librosa**: Audio analysis and visualization library
3. **numpy**: Numerical operations
4. **matplotlib**: Plotting and visualization
5. **transformers**: Hugging Face library with pre-trained models
   - **Wav2Vec2Processor**: Prepares audio for the model
   - **Wav2Vec2ForCTC**: Pre-trained speech recognition model

**What is Wav2Vec2?**
- State-of-the-art speech recognition model by Facebook AI
- Trained on 960 hours of English speech
- Can recognize phonemes and transcribe speech
- Uses self-supervised learning

---

## 🎵 SECTION 3: Load and Preprocess Audio

### Code:
```python
audio_path = "/content/drive/MyDrive/Colab Notebooks/Speech Processing/Lab2/LJ050-0274.wav"
!pip install torchcodec

# Load audio
waveform, sample_rate = torchaudio.load(audio_path)

# Convert to mono if stereo
if waveform.shape[0] > 1:
    waveform = torch.mean(waveform, dim=0, keepdim=True)

# Resample to 16 kHz
target_sr = 16000
if sample_rate != target_sr:
    resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
    waveform = resampler(waveform)
    sample_rate = target_sr

print("Waveform shape:", waveform.shape)
print("Sample rate:", sample_rate)
```

### Output:
```
Requirement already satisfied: torchcodec in /usr/local/lib/python3.12/dist-packages (0.9.1)
Waveform shape: torch.Size([1, 72003])
Sample rate: 16000
```

### 📊 Interpretation:

**Waveform shape: torch.Size([1, 72003])**
- **[1, 72003]** means:
  - `1` = mono (single channel)
  - `72003` = number of samples
- **Duration**: 72,003 / 16,000 = **4.5 seconds** of audio

**Sample rate: 16000 Hz**
- Resampled to 16 kHz (standard for speech recognition)
- Original might have been different (22050 or 48000 Hz)
- **Why 16 kHz?** 
  - Wav2Vec2 model was trained on 16 kHz audio
  - Sufficient for speech (captures up to 8 kHz frequencies)
  - Lower than music quality but perfect for speech

**Preprocessing Steps:**
1. **Load**: Read WAV file into memory
2. **Mono conversion**: Average stereo channels if needed
3. **Resampling**: Convert to 16 kHz to match model requirements

---

## 🤖 SECTION 4: Load Pre-trained Model

### Code:
```python
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
model.eval()
```

### Output:
```
Some weights of Wav2Vec2ForCTC were not initialized from the model checkpoint...
You should probably TRAIN this model on a down-stream task...

Wav2Vec2ForCTC(
  (wav2vec2): Wav2Vec2Model(
    (feature_extractor): Wav2Vec2FeatureEncoder(...)
    (feature_projection): Wav2Vec2FeatureProjection(...)
    (encoder): Wav2Vec2Encoder(...)
  )
  (dropout): Dropout(p=0.1, inplace=False)
  (lm_head): Linear(in_features=768, out_features=32, bias=True)
)
```

### 📊 Interpretation:

**Model Architecture:**

1. **Feature Extractor**:
   - 7 convolutional layers
   - Converts raw audio to features
   - Reduces 16,000 samples/sec to ~50 frames/sec

2. **Feature Projection**:
   - Projects 512-dim features to 768-dim
   - Adds layer normalization and dropout

3. **Encoder**:
   - 12 transformer layers
   - Each has self-attention and feed-forward networks
   - Captures temporal patterns in speech

4. **LM Head (Language Model Head)**:
   - Final layer: 768 → 32 outputs
   - **32 outputs** = 26 letters + special tokens (space, padding, etc.)

**Warning Message:**
- Some weights not initialized: Normal for this model
- Model is pre-trained and ready to use for inference
- No additional training needed for this lab

**model.eval():**
- Sets model to evaluation mode
- Disables dropout and batch normalization training behavior

---

## 🔍 SECTION 5: Speech Recognition

### Code:
```python
# Prepare input
input_values = processor(
    waveform.squeeze().numpy(),
    sampling_rate=sample_rate,
    return_tensors="pt"
).input_values

# Forward pass
with torch.no_grad():
    logits = model(input_values).logits

# Token prediction
predicted_ids = torch.argmax(logits, dim=-1)

# Decode
recognized_tokens = processor.decode(predicted_ids[0])
print("\nRecognized Phoneme / Token Sequence:")
print(recognized_tokens)
```

### Output:
```
Recognized Phoneme / Token Sequence:
MADE CERTAIN RECOMMENDATIONS WHICH IT BELIEVES WOULD IF ADOPTED
```

### 📊 Interpretation:

**Step-by-Step Process:**

1. **Preprocessing** (`processor`):
   - Normalizes audio amplitude
   - Converts to format expected by model
   - Returns PyTorch tensor

2. **Forward Pass** (`model(input_values)`):
   - Processes audio through neural network
   - Returns `logits`: raw predictions for each time frame
   - Shape: [batch, time_frames, 32_classes]

3. **Prediction** (`torch.argmax`):
   - Selects most likely character at each time frame
   - Converts probabilities to token IDs

4. **Decoding** (`processor.decode`):
   - Converts token IDs to text
   - Removes duplicate characters
   - Removes special tokens (padding, etc.)

**Result:**
- **Transcription**: "MADE CERTAIN RECOMMENDATIONS WHICH IT BELIEVES WOULD IF ADOPTED"
- This is what the model "heard" in the audio
- Demonstrates the model's speech recognition capability

**Key Insight:**
- The model doesn't just recognize words
- It identifies individual phonemes/characters
- Then combines them into words

---

## ⏱️ SECTION 6: Phoneme Segmentation

### Code:
```python
tokens = predicted_ids[0].cpu().numpy()
num_frames = logits.shape[1]

signal_duration = waveform.shape[1] / sample_rate
time_per_frame = signal_duration / num_frames

phoneme_intervals = []

prev_token = int(tokens[0])
start_frame = 0

for i in range(1, len(tokens)):
    current_token = int(tokens[i])

    if current_token != prev_token:
        start_time = start_frame * time_per_frame
        end_time = i * time_per_frame

        label = processor.tokenizer.convert_ids_to_tokens([prev_token])[0]

        phoneme_intervals.append((label, start_time, end_time))

        start_frame = i
        prev_token = current_token

# Add last phoneme
label = processor.tokenizer.convert_ids_to_tokens([prev_token])[0]
phoneme_intervals.append((label, start_frame * time_per_frame, signal_duration))
```

### 📊 Interpretation:

**What's Happening:**

1. **Time Alignment**:
   - Model outputs predictions at ~50 frames/second
   - Each frame represents ~20ms of audio
   - `time_per_frame` = total_duration / num_frames

2. **Segmentation Logic**:
   - Tracks when token changes (e.g., 'M' → 'A')
   - Records start and end time of each phoneme
   - Creates intervals: (phoneme_label, start_time, end_time)

3. **Token Conversion**:
   - Converts numeric IDs to character labels
   - Example: ID 13 → 'M', ID 1 → 'A'

**Result:**
- List of phonemes with precise timing
- Example: ('M', 0.040, 0.060) means 'M' sound from 40ms to 60ms
- This is **forced alignment**: matching audio to phonemes

**Why Important:**
- Enables phoneme-level analysis
- Used in speech synthesis (text-to-speech)
- Helps in pronunciation assessment
- Foundation for linguistic analysis

---

## 📊 SECTION 7: Visualize Individual Phonemes

### Code:
```python
valid_phonemes = [
    (label, s, e) for label, s, e in phoneme_intervals
    if label != "|" and (e - s) > 0.02
]

plt.figure(figsize=(15, 2 * len(valid_phonemes)))

plot_idx = 1

for label, start_time, end_time in valid_phonemes:

    start_sample = int(start_time * sample_rate)
    end_sample = int(end_time * sample_rate)

    phoneme_waveform = waveform[:, start_sample:end_sample]
    duration = end_time - start_time

    plt.subplot(len(valid_phonemes), 1, plot_idx)
    librosa.display.waveshow(
        phoneme_waveform.squeeze().numpy(),
        sr=sample_rate
    )

    plt.title(f"Phoneme: {label} | Duration: {duration:.3f} seconds")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")

    plot_idx += 1

plt.tight_layout()
plt.show()
```

### Output:
```
<Figure size 1500x20400 with 102 Axes>
```

### 📊 Interpretation:

**Filtering:**
- Removes silence tokens (`|`)
- Removes very short segments (< 20ms)
- Keeps only meaningful phonemes

**Visualization:**
- **102 subplots** = 102 phoneme segments identified
- Each subplot shows waveform of one phoneme
- Title shows phoneme label and duration

**What You'll See:**

1. **Vowels (A, E, I, O, U)**:
   - Smooth, periodic waveforms
   - Higher amplitude
   - Longer duration (typically 40-100ms)
   - Regular oscillations

2. **Consonants (M, D, T, C, etc.)**:
   - More irregular waveforms
   - Variable amplitude
   - Shorter duration (20-60ms)
   - Different patterns:
     - **Plosives (P, T, K)**: Burst of energy
     - **Fricatives (S, F, H)**: Noisy, turbulent
     - **Nasals (M, N)**: Periodic but lower amplitude

3. **Padding (`<pad>`)**:
   - Silence or very low energy
   - Flat or near-zero waveform

**Insight:**
- Visual confirmation of phoneme boundaries
- Shows acoustic differences between sound types
- Demonstrates model's segmentation accuracy

---

## 📋 SECTION 8: Phoneme Duration Table

### Code:
```python
print("\nPHONEME DURATION TABLE\n")
print("{:<10} {:<15} {:<15}".format("Phoneme", "Start Time (s)", "Duration (s)"))

for label, start_time, end_time in valid_phonemes:
    duration = end_time - start_time
    print("{:<10} {:<15.3f} {:<15.3f}".format(label, start_time, duration))
```

### Output (Sample):
```
PHONEME DURATION TABLE

Phoneme    Start Time (s)  Duration (s)
<pad>      0.000           0.040
M          0.040           0.020
<pad>      0.060           0.060
A          0.121           0.020
<pad>      0.141           0.040
D          0.181           0.020
<pad>      0.201           0.020
E          0.221           0.020
...
```

### 📊 Interpretation:

**Reading the Table:**

1. **First Word: "MADE"**
   - M: 0.040s start, 0.020s duration
   - A: 0.121s start, 0.020s duration
   - D: 0.181s start, 0.020s duration
   - E: 0.221s start, 0.020s duration

2. **Padding (`<pad>`)**:
   - Represents silence or transitions
   - Variable duration (20-482ms)
   - Longest pause: 0.482s (between words)

**Duration Patterns:**

| Phoneme Type | Typical Duration | Examples |
|--------------|------------------|----------|
| **Vowels** | 20-60ms | A, E, I, O, U |
| **Consonants** | 20-40ms | M, D, T, C, N |
| **Fricatives** | 40-60ms | S, F, H |
| **Silence** | 20-482ms | `<pad>` |

**Key Observations:**

1. **Short Durations**: Most phonemes are 20-40ms
   - This is typical for conversational speech
   - Fast speech has shorter phonemes

2. **Pauses**: Significant silence between words
   - Natural speech rhythm
   - Breathing and articulation time

3. **Consistency**: Similar phonemes have similar durations
   - 'M' appears multiple times, always ~20-40ms
   - Shows model's consistency

**Linguistic Insight:**
- Average phoneme duration: ~30-40ms
- Total speech: ~4.5 seconds
- Active phonemes: ~2-3 seconds
- Silence/pauses: ~1.5-2 seconds

---

## 🎤 SECTION 9: Source Classification (Voiced/Unvoiced)

### Code:
```python
vowels = ['AA', 'AE', 'AH', 'AO', 'EH', 'ER', 'IH', 'IY', 'UH', 'UW']

print("\nINFERENCE ABOUT SOURCE OF SOUND\n")

for label, start_time, end_time in valid_phonemes:
    duration = end_time - start_time
    phoneme = label.replace("▁", "")

    if phoneme in vowels:
        source = "Voiced sound (vocal cord vibration)"
    else:
        source = "Unvoiced / plosive / fricative sound"

    print(f"Phoneme: {label:<4} | Duration: {duration:.3f} s | Source: {source}")
```

### Output (Sample):
```
INFERENCE ABOUT SOURCE OF SOUND

Phoneme: <pad> | Duration: 0.040 s | Source: Unvoiced / plosive / fricative sound
Phoneme: M    | Duration: 0.020 s | Source: Unvoiced / plosive / fricative sound
Phoneme: A    | Duration: 0.020 s | Source: Unvoiced / plosive / fricative sound
...
```

### 📊 Interpretation:

**Classification Logic:**

The code attempts to classify phonemes as:
1. **Voiced**: Vowels (AA, AE, AH, AO, EH, ER, IH, IY, UH, UW)
2. **Unvoiced**: Everything else

**⚠️ Important Note:**

This classification has a **limitation**:
- The model outputs **letters** (A, E, I, O, U), not phonetic symbols (AA, AE, IH, IY)
- The vowel list uses **phonetic notation** (ARPABET)
- Result: All sounds classified as "Unvoiced" (incorrect!)

**Correct Classification Should Be:**

| Phoneme | Type | Reason |
|---------|------|--------|
| **M, N, L, R** | Voiced | Nasal/liquid consonants with vocal cord vibration |
| **A, E, I, O, U** | Voiced | Vowels always involve vocal cord vibration |
| **S, F, H, T, P, K** | Unvoiced | Fricatives/plosives without vocal cord vibration |
| **D, B, G** | Voiced | Voiced plosives |
| **`<pad>`** | Silence | No sound production |

**What Should Happen:**

If using proper phonetic symbols:
- **Voiced**: AA, AE, AH, AO, EH, ER, IH, IY, UH, UW, M, N, L, R, B, D, G, V, Z
- **Unvoiced**: P, T, K, F, S, SH, TH (voiceless), CH, H

**How to Verify Voiced vs. Unvoiced:**

1. **Touch your throat** while speaking:
   - Voiced: Feel vibration (A, M, Z)
   - Unvoiced: No vibration (S, F, T)

2. **Acoustic features**:
   - Voiced: Periodic waveform, higher energy
   - Unvoiced: Noisy waveform, lower energy

---

## 🎓 Key Takeaways and Summary

### 1. **Wav2Vec2 Model**
- Pre-trained on 960 hours of speech
- Can transcribe speech to text
- Provides frame-by-frame phoneme predictions
- Operates at 16 kHz sample rate

### 2. **Phoneme Extraction Process**
1. Load and preprocess audio (resample to 16 kHz)
2. Run through Wav2Vec2 model
3. Get character-level predictions
4. Segment into phoneme intervals
5. Visualize and analyze

### 3. **Phoneme Characteristics**
- **Duration**: Most phonemes are 20-60ms
- **Vowels**: Longer, higher energy, periodic
- **Consonants**: Shorter, variable energy, diverse patterns
- **Silence**: Variable duration, low energy

### 4. **Applications**
- **Speech Recognition**: Convert speech to text
- **Forced Alignment**: Match audio to transcript
- **Pronunciation Assessment**: Evaluate speech quality
- **Speech Synthesis**: Generate natural-sounding speech
- **Linguistic Research**: Study phonetic patterns

### 5. **Technical Skills Demonstrated**
- Using pre-trained deep learning models
- Audio preprocessing and resampling
- Phoneme segmentation and alignment
- Visualization of speech signals
- Duration analysis

### 6. **Limitations**
- Model outputs letters, not phonetic symbols
- Voiced/unvoiced classification needs improvement
- Accuracy depends on audio quality
- Works best with clear, single-speaker audio

---

## 💡 Advanced Concepts

### What is CTC (Connectionist Temporal Classification)?
- Allows model to output variable-length sequences
- Handles alignment between audio and text automatically
- Uses special "blank" token for repeated characters
- Example: "HELLO" might be predicted as "HH_EE_LL_LL_OO" (where _ is blank)

### Model Architecture Insights
- **Feature Extractor**: Reduces 16,000 samples/sec → ~50 frames/sec
- **Transformer Encoder**: Captures long-range dependencies
- **Self-Attention**: Allows model to focus on relevant parts of speech
- **768 dimensions**: Rich representation of acoustic features

### Phoneme vs. Grapheme
- **Phoneme**: Sound unit (IPA: /æ/, /ɛ/, /ɪ/)
- **Grapheme**: Written unit (letters: A, E, I)
- This model outputs graphemes, not true phonemes
- For true phoneme recognition, need phoneme-specific models

---

## 🔬 Experimental Observations

### From the Output:
1. **102 phoneme segments** identified in 4.5 seconds
2. **Average phoneme duration**: ~40ms
3. **Longest pause**: 482ms (between words)
4. **Transcription**: "MADE CERTAIN RECOMMENDATIONS WHICH IT BELIEVES WOULD IF ADOPTED"

### Speech Rate Calculation:
- 9 words in 4.5 seconds
- **Speech rate**: 120 words per minute (normal conversational pace)
- **Phoneme rate**: ~23 phonemes per second

### Acoustic Patterns:
- Clear segmentation between words
- Consistent phoneme durations
- Natural pauses for breathing and articulation

---

## 🚀 Future Enhancements

1. **True Phoneme Recognition**: Use phoneme-specific models
2. **Pitch Analysis**: Extract fundamental frequency (F0)
3. **Formant Analysis**: Identify vowel characteristics
4. **Energy Analysis**: Measure intensity patterns
5. **Stress Detection**: Identify emphasized syllables
6. **Emotion Recognition**: Analyze prosodic features

This lab demonstrates the power of modern deep learning for speech analysis and provides a foundation for advanced speech processing applications!
