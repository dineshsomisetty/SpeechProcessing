# Lab 1: Introduction to Speech Processing - Code Explanation

**Author:** Somisetty Dinesh [BL.EN.U4AIE23030]

## Overview
This lab introduces fundamental concepts in speech processing, including audio file handling, sampling rates, bit depth, and basic signal operations.

---

## Section 1: Library Installation and Import

### What's Happening:
```python
!apt-get update -qq && apt-get install -y portaudio19-dev > /dev/null
!pip install soundfile simpleaudio
!pip install librosa scipy

import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
import simpleaudio as sa
```

**Explanation:**
- **System Dependencies**: Installs `portaudio19-dev`, which is required for audio playback on Linux systems
- **Python Libraries**:
  - `soundfile`: For reading and writing audio files
  - `simpleaudio`: For playing audio directly in Python
  - `librosa`: Advanced audio analysis library
  - `scipy`: Scientific computing library (used for signal processing)
  - `numpy`: Numerical computing (array operations)
  - `matplotlib`: Plotting and visualization

---

## Section 2: Objective 1 - Analyzing Voice Recording Properties

### Playing the Audio
```python
from IPython.display import Audio
Audio("my_recording.wav")
```

**What's Happening:**
- Uses IPython's Audio widget to play the recorded audio file
- This creates an embedded audio player in the Jupyter notebook

### Extracting Audio Parameters
```python
from scipy.io.wavfile import read
sampling_rate, audio_data = read("/content/my_recording.wav")
print("Sampling Rate:", sampling_rate, "Hz")
print("Bit Depth:", audio_data.dtype)
```

**What's Happening:**
- `read()` function loads the WAV file and returns two values:
  - `sampling_rate`: Number of samples per second (48000 Hz in this case)
  - `audio_data`: The actual audio samples as a NumPy array
- `audio_data.dtype` shows the data type, which indicates bit depth
  - `int16` means 16-bit audio (standard CD quality)
  - This means each sample can have values from -32768 to 32767

**Key Concepts:**
- **Sampling Rate (48000 Hz)**: The audio is sampled 48,000 times per second
- **Bit Depth (int16)**: Each sample is stored as a 16-bit integer, providing 65,536 possible amplitude values

---

## Section 3: Objective 2 - Basic Speech Signal Operations

### Loading and Preprocessing Audio
```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import read

fs, signal = read("/content/speech.wav")

# Convert stereo to mono if necessary
if signal.ndim > 1:
    signal = signal[:, 0]

signal = signal.astype(np.float32)
```

**What's Happening:**

1. **Loading the File**:
   - `fs`: Sampling frequency (sample rate)
   - `signal`: Audio data array

2. **Stereo to Mono Conversion**:
   - `signal.ndim > 1` checks if the audio has multiple dimensions (stereo has 2 channels)
   - **Stereo**: Two channels (left and right) for spatial audio
   - **Mono**: Single channel audio
   - `signal[:, 0]` takes only the first channel (left channel) to convert to mono

3. **Data Type Conversion**:
   - `astype(np.float32)` converts integer samples to floating-point
   - This is necessary for mathematical operations and signal processing
   - Floating-point representation allows for more precise calculations

### Visualizing the Signal
```python
# (Visualization code would follow here)
```

**Expected Operations** (based on typical speech processing labs):
- Plotting the waveform (amplitude vs. time)
- Analyzing signal properties
- Performing basic transformations

---

## Key Takeaways

### 1. **Audio File Properties**
- Sampling rate determines how many times per second the audio is measured
- Bit depth determines the precision of each measurement
- Higher values = better quality but larger file sizes

### 2. **Stereo vs. Mono**
- **Stereo**: Two channels for spatial sound (left/right)
- **Mono**: Single channel, simpler but no spatial information
- Converting to mono simplifies processing for speech analysis

### 3. **Data Types**
- Audio files typically store data as integers (int16, int32)
- Processing requires floating-point conversion for mathematical operations
- NumPy arrays make these conversions and operations efficient

### 4. **Libraries Used**
- **scipy.io.wavfile**: Basic WAV file I/O
- **soundfile**: More advanced audio file handling
- **librosa**: Specialized for music and audio analysis
- **numpy**: Foundation for all numerical operations

---

## Common Speech Processing Workflow

1. **Load** audio file
2. **Preprocess** (convert to mono, normalize, etc.)
3. **Analyze** (extract features, visualize)
4. **Process** (filter, transform, enhance)
5. **Save/Play** results

This lab covers steps 1-2 and introduces the tools needed for steps 3-5.
