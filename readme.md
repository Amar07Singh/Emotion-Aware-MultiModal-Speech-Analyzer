# Emotion-Aware Speech Transcription

A multimodal NLP pipeline that transcribes speech and detects emotion using audio and contextual signals.

---

## 🚀 Setup & Run

### 1. Clone the Repository

```bash
git clone https://github.com/Ayush-Saini-AI/multimodal-ser-asr
cd NLP_project
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install FFmpeg (Windows Only)

* Download from: https://github.com/BtbN/FFmpeg-Builds/releases
* Get: `ffmpeg-master-latest-win64-gpl.zip`
* Extract it
* Add the `bin` folder to your System PATH

### 6. Set Hugging Face Token

**Windows**

```bash
setx HUGGINGFACEHUB_API_TOKEN "your_token_here"
```

**Mac/Linux**

```bash
export HUGGINGFACEHUB_API_TOKEN="your_token_here"
```

### 7. Run the Application

```bash
streamlit run app.py
```

---

## 📁 Project Structure

* `app.py` → Streamlit frontend
* `requirements.txt` → Dependencies

---

## 📌 Notes

* Make sure FFmpeg is installed and added to PATH
* Setting a Hugging Face token helps avoid rate limits and enables model access
