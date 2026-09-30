# Competition video — beat-synced

Output: `neuromorphic_go2_video.mp4` (1920×1080, 30 fps, H.264 + AAC), **101.5 s**.
The audio (the user's own copy of the song) is gitignored and never committed; so are all render intermediates under `tmp/`.

## Rebuild
```
python analyze_beats.py        # decode + beat-track the song -> tmp/beats.json (needs librosa)
python render_new_clips.py     # (run from repo root) fresh verified clips -> tmp/new_clips/
python render_hires_walkers.py # (run from repo root) native 1080p walker re-renders -> tmp/hires/
python build_video.py          # render + mux
python build_video.py --stills 9.0 38.0   # QA stills at song times
```

## Sync
- Tempo **129.2 BPM** (librosa). The recording drifts (live-played drums, grid residual up to ~360 ms), so cuts use the **tracked beats**, not a rigid grid. Tracked beats sit within **23 ms median / 46 ms p90** of the percussive onsets.
- Requested 0:09 → **8.754 s** (beat 17). The two nearest beats (8.754 s and 9.230 s) are equally close to 9.0; 8.754 s is the downbeat bar-aligned with the 0:38 turning point, giving exactly 16 bars of failures.
- Requested 0:38 → **38.011 s** (beat 81, onset at 37.976 s): hard cut into the success section.
- Success section: 32 bars to **97.686 s** (beat 209), where the chorus climax drops, a clean 4×8-bar phrase boundary. End card: 2 bars to **101.483 s**, with the audio fading over those 2 bars.

## Structure (song time)
| time | beats | content |
|---|---|---|
| 0.000–8.754 | intro | title card over the drum intro; spike raster pulses on each beat; title lines appear on beats 0/4/8/12 |
| 8.754–38.011 | 17–81 (16 bars) | **failures + architecture**, 2- and 4-beat cuts, white flash + punch-in on every cut, closing 8×1-beat failure montage |
| 38.011–97.686 | 81–209 (32 bars) | **successes + results**, 4- and 8-beat cuts, «ΑΠΟΤΕΛΕΣΜΑΤΑ» drop on the cut, closing 8×2-beat montage |
| 97.686–101.483 | 209–217 | end card (website, name), fade to black |

## Clip verification
Every simulation clip was checked frame-by-frame before labelling (contact sheets in `tmp/sheets/`), because some archive GIFs were mislabelled in the past.
- **Failures used:** `walk_crouch.gif` (collapses into the crouch by frame ~50), `tm-norm_snn.gif` (drives into an obstacle), `r-stdp_snn.gif` (pinned against the wall), `snn_frozen_ice.gif` (falls, episode ends at 47 frames), `custom_map_frozen_mlp.gif` (early termination on the wall map), plus a **freshly rendered** Pure-STDP episode whose simulator verdict is `COLLIDED_static` (custom map, seed 9001).
- **Successes used:** `dagger_walk_forward_v3.gif` and `sparse_t5_v3_walk.gif` (upright stepping throughout), `walk_windows.gif`, `stand.gif`, `M1b_expert/episode.gif` (REACHED), and goal-reaching episodes `M3 snn_episode`, `nav_episode`, `custom_map_rstdp_snn`, `snn_rstdp_sand`, `mlp_ice`, `snn_frozen_sand`, `mlp_sand`, plus a **freshly rendered** hi-res Frozen-SNN episode with verdict `REACHED` (custom map, seed 9000).
- **Rejected after inspection:** `nav_episode_collision.gif` (actually ends on the goal), `distilled_walk.gif` (sinks into a crouch and turns over), `snn_rstdp_ice.gif` and `snn_rstdp_ice_mu028_warm15.gif` (goal never visible, so success can't be confirmed from the footage).

## Visual sources
- The three L-track walker shots (final spiking walker, sparse T=5 walker, belly-flop crouch) are **native 1920×1080 kinematic replays** of the logged trajectories (`render_hires_walkers.py`, tracking camera with a slow orbit), not upscaled GIFs. Frame indexing matches the archive GIFs.
- The architecture shot uses the **Greek** TikZ diagram from the slide deck (slide 4), cropped at 400 dpi.
- The core-comparison, severity-sweep and energy charts are redrawn in Greek (dark theme) from the numbers in `docs/index.md` rather than embedding the small English archive figures.

## Numbers on screen
All taken from `docs/index.md` / `docs/references/sota_decisions.md`: 10.4× SynOps and 2.4× full energy (M6); frozen LIF 7% vs frozen ALIF 17% vs R-STDP+ALIF 12% (M4b-7); six-shift R-STDP vs frozen SNN success rates, all not significant (D16/D18/D20); custom-map frozen SNN 84%; sparse T=5 v3 walker 1.03× (the clip shown; other T=5 checkpoints reach 1.04×); e-prop parity 20/20 actions, max diff 0.0 (D19).
