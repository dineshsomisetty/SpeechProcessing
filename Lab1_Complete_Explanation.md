# Lab 1: Complete Code and Output Explanation
## Introduction to Speech Processing

**Author:** Somisetty Dinesh [BL.EN.U4AIE23030]

---

## 📚 SECTION 1: Setup and Installation

### Code:
```python
!apt-get update -qq && apt-get install -y portaudio19-dev > /dev/null
!pip install soundfile simpleaudio
!pip install librosa scipy

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import simpleaudio as sa
```

### What's Happening:
1. **System Dependencies**: Installs `portaudio19-dev` for audio I/O on Linux
2. **Python Libraries**:
   - `soundfile` & `simpleaudio`: Audio file handling and playback
   - `librosa`: Advanced audio/music analysis
   - `scipy`: Scientific computing (signal processing)
   - `numpy`: Numerical operations
   - `matplotlib`: Data visualization

### Output Interpretation:
- Libraries are successfully installed (some already present)
- `simpleaudio-1.0.4` was built and installed
- All dependencies satisfied

---

## 🎤 SECTION 2: Objective 1 - Audio Properties Analysis

### Code 1: Play Recording
```python
from IPython.display import Audio
Audio("my_recording.wav")
```

**What's Happening:**
- Creates an embedded audio player in the notebook
- Allows you to listen to the recorded voice

---

### Code 2: Extract Audio Parameters
```python
from scipy.io.wavfile import read
sampling_rate, audio_data = read("/content/my_recording.wav")
print("Sampling Rate:", sampling_rate, "Hz")
print("Bit Depth:", audio_data.dtype)
```

### Output:
```
Sampling Rate: 48000 Hz
Bit Depth: int16
```

### 📊 Interpretation:

**Sampling Rate: 48000 Hz**
- The audio is sampled **48,000 times per second**
- This is professional audio quality (higher than CD quality which is 44,100 Hz)
- Means the audio can accurately represent frequencies up to 24,000 Hz (Nyquist theorem: fs/2)
- Human hearing range is ~20 Hz to 20,000 Hz, so this captures all audible frequencies

**Bit Depth: int16**
- Each sample is stored as a **16-bit signed integer**
- Range: -32,768 to +32,767 (2^16 = 65,536 possible values)
- This is **CD quality** bit depth
- Provides a dynamic range of approximately 96 dB
- More bits = more precision in amplitude representation = less quantization noise

---

## 🔊 SECTION 3: Objective 2 - Basic Speech Operations

### Code 3: Load and Preprocess
```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import read

fs, signal = read("/content/speech.wav")

# Convert stereo to mono
if signal.ndim > 1:
    signal = signal[:, 0]

signal = signal.astype(np.float32)
```

**What's Happening:**
1. **Load audio**: `fs` = sampling frequency, `signal` = audio data
2. **Stereo to Mono**: 
   - Checks if audio has 2 dimensions (stereo)
   - Takes only first channel `[:, 0]` (left channel)
   - **Why?** Speech analysis typically doesn't need stereo information
3. **Convert to float32**: 
   - Changes from integer to floating-point
   - Allows mathematical operations without overflow
   - Standard practice in signal processing

---

### Code 4: Plot Waveform
```python
time = np.arange(len(signal)) / fs
plt.figure(figsize=(12,4))
plt.plot(time, signal)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Speech Signal – Time Domain")
plt.grid()
plt.show()
```

**What's Happening:**
- Creates time axis: `np.arange(len(signal)) / fs` converts sample indices to seconds
- Plots amplitude vs. time (waveform)

### 📊 Interpretation:
- **X-axis**: Time in seconds (shows duration of speech)
- **Y-axis**: Amplitude (loudness at each moment)
- **Pattern**: You'll see variations in amplitude
  - High amplitude regions = loud speech (vowels, stressed syllables)
  - Low amplitude regions = quiet speech (consonants, pauses)
  - Near-zero regions = silence
- This is the **time-domain representation** of speech

---

### Code 5: Audio File Information
```python
num_samples = len(signal)
duration = num_samples / fs

print("Sample Rate:", fs, "Hz")
print("Number of Samples:", num_samples)
print("Total Duration:", round(duration, 2), "seconds")

energy = signal**2
threshold = 0.01 * np.max(energy)
active_samples = energy > threshold
active_duration = np.sum(active_samples) / fs

print("Active Speech Duration:", round(active_duration, 2), "seconds")
```

### Output:
```
Sample Rate: 22050 Hz
Number of Samples: 167226
Total Duration: 7.58 seconds
Active Speech Duration: 1.34 seconds
```

### 📊 Interpretation:

**Sample Rate: 22050 Hz**
- This file has a lower sampling rate than the recording (48000 Hz)
- 22050 Hz is common for speech (telephone quality)
- Can represent frequencies up to 11,025 Hz (sufficient for speech)

**Number of Samples: 167,226**
- Total data points in the audio file
- Calculation check: 167,226 / 22,050 ≈ 7.58 seconds ✓

**Total Duration: 7.58 seconds**
- The complete audio file length

**Active Speech Duration: 1.34 seconds**
- Only **17.7%** of the file contains actual speech!
- The rest (6.24 seconds) is silence or very low energy
- **Energy calculation**: `signal**2` gives power at each sample
- **Threshold**: 1% of maximum energy distinguishes speech from silence
- **Insight**: Real speech has lots of pauses, breaths, and silence

---

## 🔧 SECTION 4: Basic Signal Operations

### Operation 1: Slicing (First 2 Seconds)
```python
slice_samples = int(2 * fs)
sliced_signal = signal[:slice_samples]

time_slice = np.arange(len(sliced_signal)) / fs

plt.figure(figsize=(12,4))
plt.plot(time_slice, sliced_signal)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Sliced Signal (First 2 Seconds)")
plt.grid()
plt.show()
```

**What's Happening:**
- `2 * fs` = 2 × 22,050 = 44,100 samples (2 seconds worth)
- `signal[:slice_samples]` extracts first 44,100 samples
- Creates a new time axis for the slice

### 📊 Interpretation:
- Shows only the first 2 seconds of the 7.58-second audio
- Useful for focusing on specific portions
- Common in speech analysis to work with shorter segments

---

### Operation 2: Normalization
```python
normalized_signal = sliced_signal / np.max(np.abs(sliced_signal))

plt.figure(figsize=(12,4))
plt.plot(time_slice, normalized_signal)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Normalized Speech Signal")
plt.grid()
plt.show()
```

**What's Happening:**
- Divides by the maximum absolute value
- Scales the signal to range [-1, 1]

### 📊 Interpretation:
- **Purpose**: Standardizes amplitude across different recordings
- **Result**: Peak amplitude is now exactly 1.0 (or -1.0)
- **Why important?**
  - Makes different recordings comparable
  - Prevents clipping in processing
  - Standard practice before feature extraction
- **Shape preserved**: Only amplitude changes, not the waveform pattern

---

### Operation 3: Amplification
```python
amplified = 2 * sliced_signal

plt.figure(figsize=(12,4))
plt.plot(time_slice, amplified)
plt.title("Amplified Speech Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
```

**What's Happening:**
- Multiplies every sample by 2
- Doubles the amplitude

### 📊 Interpretation:
- **Effect**: Makes the audio **twice as loud**
- **Visual**: Waveform is stretched vertically (2x taller)
- **Use case**: Boosting quiet recordings
- **Warning**: Can cause clipping if amplified signal exceeds maximum value
- **Shape preserved**: Waveform pattern identical, just scaled

---

### Operation 4: De-amplification (Attenuation)
```python
de_amplified = 0.5 * sliced_signal

plt.figure(figsize=(12,4))
plt.plot(time_slice, de_amplified)
plt.title("De-amplified Speech Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
```

**What's Happening:**
- Multiplies every sample by 0.5
- Halves the amplitude

### 📊 Interpretation:
- **Effect**: Makes the audio **half as loud**
- **Visual**: Waveform is compressed vertically (half the height)
- **Use case**: Reducing loud recordings, preventing distortion
- **Opposite of amplification**

---

### Operation 5: Up-sampling (Factor = 2)
```python
upsampled = np.repeat(sliced_signal, 2)
time_up = np.arange(len(upsampled)) / (2 * fs)

plt.figure(figsize=(12,4))
plt.plot(time_up, upsampled)
plt.title("Up-sampled Speech Signal (Factor 2)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
```

**What's Happening:**
- `np.repeat(signal, 2)` duplicates each sample
- Original: [a, b, c] → Upsampled: [a, a, b, b, c, c]
- New sampling rate: 2 × 22,050 = 44,100 Hz

### 📊 Interpretation:
- **Effect**: Increases sampling rate from 22,050 Hz to 44,100 Hz
- **Duration**: Remains 2 seconds (same time axis)
- **Number of samples**: Doubled (44,100 → 88,200)
- **Quality**: Doesn't add new information (simple repetition)
- **Use case**: 
  - Converting to higher sample rate format
  - Preparing for processing that requires specific sample rate
- **Note**: This is naive upsampling; professional methods use interpolation

---

### Operation 6: Down-sampling (Factor = 2)
```python
downsampled = sliced_signal[::2]
time_down = np.arange(len(downsampled)) / (fs / 2)

plt.figure(figsize=(12,4))
plt.plot(time_down, downsampled)
plt.title("Down-sampled Speech Signal (Factor 2)")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
```

**What's Happening:**
- `signal[::2]` takes every 2nd sample (skips alternate samples)
- Original: [a, b, c, d] → Downsampled: [a, c]
- New sampling rate: 22,050 / 2 = 11,025 Hz

### 📊 Interpretation:
- **Effect**: Reduces sampling rate from 22,050 Hz to 11,025 Hz
- **Duration**: Still 2 seconds
- **Number of samples**: Halved (44,100 → 22,050)
- **Quality**: Loses high-frequency information
- **Maximum frequency**: Now only 5,512 Hz (Nyquist limit)
- **Use case**:
  - Reducing file size
  - Matching lower sample rate requirements
  - Speech is still intelligible (most speech energy < 4000 Hz)
- **Warning**: Can cause aliasing if not done properly (should use anti-aliasing filter first)

---

## 🎯 SECTION 5: Voiced/Unvoiced/Silence Classification

### Code:
```python
energy_slice = sliced_signal**2

silence_th = 0.01 * np.max(energy_slice)
voiced_th = 0.1 * np.max(energy_slice)

labels = np.zeros(len(energy_slice))

labels[energy_slice < silence_th] = 0       # Silence
labels[(energy_slice >= silence_th) & (energy_slice < voiced_th)] = 1  # Unvoiced
labels[energy_slice >= voiced_th] = 2       # Voiced

plt.figure(figsize=(12,4))
plt.scatter(time_slice, sliced_signal, c=labels, cmap="viridis", s=1)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Voiced / Unvoiced / Silence Regions")
plt.grid()
plt.show()
```

**What's Happening:**
1. **Energy calculation**: `signal**2` gives power at each sample
2. **Thresholds**:
   - Silence: < 1% of max energy
   - Unvoiced: 1% to 10% of max energy
   - Voiced: > 10% of max energy
3. **Classification**: Assigns label (0, 1, or 2) to each sample
4. **Visualization**: Color-coded scatter plot

### 📊 Interpretation:

**Three Categories of Speech:**

1. **Silence (Label 0 - Dark color)**
   - Energy < 1% of maximum
   - Pauses between words
   - Background noise
   - Breathing

2. **Unvoiced (Label 1 - Medium color)**
   - Energy: 1% - 10% of maximum
   - Consonants like: /s/, /f/, /th/, /sh/, /h/
   - Noise-like, no vocal cord vibration
   - Examples: "ssss" in "snake", "fff" in "fish"

3. **Voiced (Label 2 - Bright color)**
   - Energy > 10% of maximum
   - Vowels: /a/, /e/, /i/, /o/, /u/
   - Voiced consonants: /m/, /n/, /l/, /r/, /z/
   - Periodic, vocal cords vibrating
   - Examples: "aaa" in "father", "mmm" in "mother"

**Visual Pattern:**
- **High amplitude + bright color** = Voiced sounds (vowels)
- **Low amplitude + medium color** = Unvoiced sounds (consonants)
- **Near zero + dark color** = Silence

**Importance:**
- Critical for speech recognition
- Used in speech coding/compression
- Helps in speech synthesis
- Different processing for voiced vs. unvoiced

---

## 🎓 Key Takeaways and Summary

### 1. **Audio Properties**
- **Sampling Rate**: How often we measure (48000 Hz = professional, 22050 Hz = speech)
- **Bit Depth**: Precision of each measurement (int16 = CD quality)
- Higher values = better quality but larger files

### 2. **Signal Operations**
| Operation | Effect | Use Case |
|-----------|--------|----------|
| **Slicing** | Extract portion | Focus on specific segment |
| **Normalization** | Scale to [-1, 1] | Standardize amplitude |
| **Amplification** | Increase volume | Boost quiet audio |
| **De-amplification** | Decrease volume | Reduce loud audio |
| **Up-sampling** | Increase sample rate | Format conversion |
| **Down-sampling** | Decrease sample rate | Reduce file size |

### 3. **Speech Characteristics**
- **Active speech**: Only 17.7% of the file (1.34 / 7.58 seconds)
- **Silence**: Majority of recording
- **Voiced**: High energy, periodic (vowels)
- **Unvoiced**: Low energy, noise-like (consonants)

### 4. **Energy-Based Analysis**
- Energy = signal²
- Thresholds distinguish silence/unvoiced/voiced
- Simple but effective classification method

### 5. **Practical Applications**
- Speech recognition systems
- Audio compression (MP3, AAC)
- Voice activity detection
- Speech synthesis
- Audio editing and enhancement

---

## 💡 Important Concepts Demonstrated

1. **Time-Domain Analysis**: Viewing signal as amplitude vs. time
2. **Energy-Based Processing**: Using signal power for classification
3. **Sampling Theory**: Relationship between sample rate and frequency content
4. **Signal Scaling**: Amplitude modifications preserve waveform shape
5. **Resampling**: Changing sample rate affects frequency representation

This lab provides the foundation for advanced speech processing techniques like:
- Frequency analysis (FFT, spectrograms)
- Feature extraction (MFCC, pitch)
- Speech recognition
- Speaker identification
- Audio effects and filtering
