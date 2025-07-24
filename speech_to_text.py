# speech_to_text_basic.py

import speech_recognition as sr

def transcribe_audio(filename):
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio = recognizer.record(source)  # Read the entire audio file

    try:
        print("Transcription:")
        text = recognizer.recognize_google(audio)
        print(text)
        return text
    except sr.UnknownValueError:
        print("Google Speech Recognition could not understand audio.")
    except sr.RequestError as e:
        print(f"Request failed; {e}")

# Example usage
if __name__ == "__main__":
    audio_file = "sample.wav"  # Use a short .wav file
    transcribe_audio(audio_file)
