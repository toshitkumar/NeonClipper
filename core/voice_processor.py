import asyncio
import subprocess
from pathlib import Path
from typing import Optional
import edge_tts

from core.downloader import get_ffmpeg_exe

VOICE_PRESETS = {
    "en-IN-PrabhatNeural": "Prabhat (Indian Male - English)",
    "en-IN-NeerjaNeural": "Neerja (Indian Female - English)",
    "hi-IN-MadhurNeural": "Madhur (Hindi Male)",
    "hi-IN-SwaraNeural": "Swara (Hindi Female)",
    "en-US-AndrewNeural": "Andrew (US Male - Gaming)",
    "en-US-JennyNeural": "Jenny (US Female)",
}

_CHATTERBOX_TTS = None
_CHATTERBOX_VC = None


def _get_torch_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _patch_perth_watermarker():
    """Fallback to DummyWatermarker when PerthImplicitWatermarker is unavailable on Python 3.14."""
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker


def get_voice_filter(voice_mode: str) -> Optional[str]:
    """
    Return an FFmpeg audio filter string for pitch/timbre voice changing
    while keeping original playback speed intact.
    """
    if voice_mode == "deep_male":
        return "asetrate=44100*0.84,aresample=44100,atempo=1.19"
    if voice_mode == "high_female":
        return "asetrate=44100*1.18,aresample=44100,atempo=0.847"
    if voice_mode == "gamer_crisp":
        return "asetrate=44100*0.95,aresample=44100,atempo=1.052,equalizer=f=120:t=q:w=1:g=3,equalizer=f=3500:t=q:w=1:g=2.5"
    if voice_mode == "robotic":
        return "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75"
    return None


async def _synth_edge_tts(text: str, voice: str, out_mp3: Path):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_mp3))


def _synth_windows_sapi(text: str, voice: str, out_wav: Path) -> Path:
    """Offline fallback using Windows System.Speech.Synthesis."""
    safe_text = text.replace("'", "''")
    gender_hint = "Female" if ("Neerja" in voice or "Swara" in voice or "Jenny" in voice) else "Male"
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"try {{ $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::{gender_hint}) }} catch {{}}; "
        f"$s.SetOutputToWaveFile('{str(out_wav)}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    return out_wav


def generate_ai_voiceover(text: str, voice: str, out_audio: Path) -> Path:
    """Generate AI voiceover using edge-tts, with offline Windows Speech fallback."""
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    chosen = voice if voice in VOICE_PRESETS else "en-IN-PrabhatNeural"
    try:
        asyncio.run(_synth_edge_tts(text.strip(), chosen, out_audio))
        return out_audio
    except Exception:
        wav_path = out_audio.with_suffix(".wav")
        return _synth_windows_sapi(text.strip(), chosen, wav_path)


def prepare_voice_sample(src_path: Path, out_wav: Path) -> Path:
    """Convert any uploaded audio/video sample into a clean 24kHz mono WAV (max 20s)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_path),
        "-t",
        "20",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size < 2000:
        raise ValueError("Could not extract valid audio from the uploaded voice sample.")
    return out_wav


def clone_voice_tts(text: str, sample_wav: Path, out_wav: Path) -> Path:
    """Zero-shot voice cloning: speak `text` in the voice of `sample_wav` using ChatterboxTTS."""
    global _CHATTERBOX_TTS
    import soundfile as sf
    from chatterbox.tts import ChatterboxTTS

    if _CHATTERBOX_TTS is None:
        _patch_perth_watermarker()
        _CHATTERBOX_TTS = ChatterboxTTS.from_pretrained(device=_get_torch_device())

    wav = _CHATTERBOX_TTS.generate(text.strip(), audio_prompt_path=str(sample_wav))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    audio_np = wav.squeeze().detach().cpu().numpy()
    sf.write(str(out_wav), audio_np, _CHATTERBOX_TTS.sr)
    return out_wav


def clone_voice_vc(
    video_path: Path,
    sample_wav: Path,
    out_wav: Path,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
) -> Path:
    """Zero-shot voice conversion: convert the video's original speech into `sample_wav`'s voice."""
    global _CHATTERBOX_VC
    import soundfile as sf
    from chatterbox.vc import ChatterboxVC

    src_wav = out_wav.with_suffix(".src.wav")
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-y"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    if end_sec is not None and end_sec > start_sec:
        cmd.extend(["-t", f"{(end_sec - start_sec):.3f}"])
    cmd.extend(["-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(src_wav)])
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0 or not src_wav.exists():
        raise ValueError("Video has no audio track to convert.")

    try:
        if _CHATTERBOX_VC is None:
            _patch_perth_watermarker()
            _CHATTERBOX_VC = ChatterboxVC.from_pretrained(device=_get_torch_device())
        wav = _CHATTERBOX_VC.generate(audio=str(src_wav), target_voice_path=str(sample_wav))
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        audio_np = wav.squeeze().detach().cpu().numpy()
        sf.write(str(out_wav), audio_np, _CHATTERBOX_VC.sr)
        return out_wav
    finally:
        src_wav.unlink(missing_ok=True)
