# AI and Machine Learning Experiments

A collection of small, independent Python projects exploring computer vision, speech recognition, natural-language processing, and sequence models.

This repository is intentionally organized as standalone experiments rather than one install-everything application. Install only the dependencies required by the script you want to run.

## Projects

| Script | Purpose | Main dependencies |
|---|---|---|
| `neural_style_transfer.py` | Neural style transfer using a pretrained VGG feature extractor | PyTorch, torchvision, Pillow, Matplotlib |
| `speech_to_text.py` | Transcribe a WAV audio file with SpeechRecognition's Google recognizer | SpeechRecognition |
| `text_generater.py` | Train a small next-word LSTM on an example corpus | TensorFlow, NumPy |
| `text_summarizer.py` | Summarize text with a pretrained BART model | Transformers, PyTorch |

## Requirements

- Python 3.10 or newer is recommended.
- Use a virtual environment for each experiment.
- Some models download pretrained weights the first time they run.
- Speech transcription uses an online Google recognition service; audio is not processed fully offline.

Create an environment:

```bash
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
# macOS / Linux
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install dependencies for the experiment you want:

```bash
python -m pip install -r requirements/neural-style-transfer.txt
python -m pip install -r requirements/speech-to-text.txt
python -m pip install -r requirements/text-generation.txt
python -m pip install -r requirements/text-summarization.txt
```

Install one requirements file at a time. PyTorch and TensorFlow are large packages, and installing all four environments together is unnecessary.

## Running the scripts

Run the text-generation and summarization examples from the repository root:

```bash
python text_generater.py
python text_summarizer.py
```

The speech-recognition and neural-style-transfer scripts currently contain example input configuration in their source files. Set those paths to files on your machine before running them. Speech recognition requires a supported audio file and an internet connection. Neural style transfer requires both a content image and a style image.

## Project status

These are experimental learning projects, not production services. Model quality depends on the input data, pretrained weights, and runtime environment. No performance or accuracy guarantees are implied.

## Contributing

Keep experiments independent, document external services and model downloads, avoid committing private datasets or credentials, and add a reproducible run example when introducing a new script.

## License

See [LICENSE](LICENSE).
