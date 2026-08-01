"""
Multimodal Media Processor for HackerRank Orchestrate
Transcribes voice notes using OpenAI Whisper + Librosa.
Enriches message text with voice transcripts.
"""

import os
import json
import pandas as pd
import librosa
import whisper

CACHE_FILE = os.path.join(os.path.dirname(__file__), "voice_transcripts_cache.json")

def get_voice_transcripts(dataset_dir):
    """
    Transcribes all voice notes in dataset/media/audio/ and returns a dict mapping voice_note_id -> transcript.
    Uses cache if available.
    """
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass

    voice_csv = os.path.join(dataset_dir, "voice_notes.csv")
    if not os.path.exists(voice_csv):
        return {}

    df_vn = pd.read_csv(voice_csv)
    whisper_model = whisper.load_model("tiny")
    transcripts = {}

    for _, row in df_vn.iterrows():
        vn_id = row["voice_note_id"]
        rel_path = row["file_path"]
        audio_path = os.path.join(dataset_dir, rel_path)

        if os.path.exists(audio_path):
            try:
                audio, sr = librosa.load(audio_path, sr=16000)
                res = whisper_model.transcribe(audio)
                transcripts[vn_id] = res["text"].strip()
            except Exception as e:
                print(f"Error transcribing {vn_id}: {e}")
                transcripts[vn_id] = ""
        else:
            transcripts[vn_id] = ""

    # Cache results
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(transcripts, f, indent=2)
    except Exception as e:
        print(f"Could not cache transcripts: {e}")

    return transcripts

def enrich_messages_with_media(messages_df, dataset_dir):
    """
    Adds a 'full_text' column to messages_df, combining message_text and transcribed voice note text.
    """
    df = messages_df.copy()
    voice_transcripts = get_voice_transcripts(dataset_dir)

    def resolve_text(row):
        msg_text = str(row["message_text"]) if pd.notna(row["message_text"]) else ""
        media_type = str(row["media_type"]) if pd.notna(row["media_type"]) else ""
        media_id = str(row["media_id"]) if pd.notna(row["media_id"]) else ""

        if media_type == "voice" and media_id in voice_transcripts:
            v_text = voice_transcripts[media_id]
            if msg_text:
                return f"{msg_text} [Voice Note: {v_text}]"
            return v_text
        return msg_text

    df["full_text"] = df.apply(resolve_text, axis=1)
    return df

if __name__ == "__main__":
    dataset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
    t = get_voice_transcripts(dataset_path)
    print("Voice Transcripts:", json.dumps(t, indent=2))
