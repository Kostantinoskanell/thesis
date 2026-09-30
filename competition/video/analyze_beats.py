"""Beat / onset analysis of the song (step 1 of the build).

Decodes the mp3 with the bundled ffmpeg (same decoder that later muxes the
final audio, so both share one timeline), runs librosa onset + beat tracking,
fits a straight-line tempo grid to the tracked beats to measure drift, and
writes tmp/beats.json used by build_video.py.
"""
import json, os, subprocess
import numpy as np
import librosa

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, 'tmp')
FF = r"C:\Users\hapos\miniconda3\envs\nmc\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SONG = os.path.join(HERE, '..', '..', 'The Ronettes - Be My Baby (Official Audio).mp3')
WAV = os.path.join(TMP, 'song_mono.wav')
os.makedirs(TMP, exist_ok=True)
if not os.path.exists(WAV):
    subprocess.run([FF, '-y', '-v', 'error', '-i', SONG, '-ac', '1', '-ar', '22050', WAV], check=True)

y, sr = librosa.load(WAV, sr=22050)
hop = 256
dur = len(y) / sr
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, start_bpm=128, tightness=200, units='time')
tempo = float(np.atleast_1d(tempo)[0])
onsets = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, units='time', backtrack=False)
# percussive-only onset envelope for verification (drums)
yp = librosa.effects.percussive(y, margin=3.0)
penv = librosa.onset.onset_strength(y=yp, sr=sr, hop_length=hop)
ponsets = librosa.onset.onset_detect(onset_envelope=penv, sr=sr, hop_length=hop, units='time')

beats = np.asarray(beats)
ibi = np.diff(beats)
# linear fit of beat index -> time (tempo drift check)
k = np.arange(len(beats))
A = np.vstack([k, np.ones_like(k)]).T
(period, t0), *_ = np.linalg.lstsq(A, beats, rcond=None)
resid = beats - (period * k + t0)


def nearest(arr, t):
    arr = np.asarray(arr); i = int(np.argmin(abs(arr - t))); return float(arr[i]), i

# beat vs onset agreement
d = np.array([min(abs(ponsets - b)) for b in beats])
print(f"duration {dur:.2f}s  librosa tempo {tempo:.2f} BPM  fitted grid {60/period:.2f} BPM")
print(f"beats {len(beats)} first {beats[0]:.3f}  median IBI {np.median(ibi):.4f}s ({60/np.median(ibi):.2f} BPM)")
print(f"grid residual: max {abs(resid).max()*1000:.0f} ms, rms {np.sqrt((resid**2).mean())*1000:.0f} ms")
print(f"beat->nearest percussive onset: median {np.median(d)*1000:.0f} ms, 90% {np.percentile(d,90)*1000:.0f} ms")
for t in (9.0, 38.0):
    b, i = nearest(beats, t); o, _ = nearest(ponsets, b)
    print(f"target {t}: nearest beat #{i} at {b:.3f}s (onset {o:.3f}s)")
# local tempo per 10 s window
for s in range(0, int(dur), 10):
    m = (beats[:-1] >= s) & (beats[:-1] < s + 10)
    if m.sum() > 2:
        print(f"  {s:3d}-{s+10:3d}s: {60/np.median(ibi[m]):6.2f} BPM")
# RMS energy per 2 s for structure
rms = librosa.feature.rms(y=y, hop_length=hop)[0]
rt = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
print('energy per 4s:', ' '.join(f"{s}:{rms[(rt>=s)&(rt<s+4)].mean():.3f}" for s in range(0, int(dur), 4)))
json.dump({'tempo_librosa': tempo, 'tempo_grid': 60/period, 'period': period, 't0': t0,
           'beats': beats.tolist(), 'onsets': onsets.tolist(), 'perc_onsets': ponsets.tolist(),
           'duration': dur}, open(os.path.join(TMP, 'beats.json'), 'w'), indent=1)
