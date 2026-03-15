# Betclic Poker – Setup Guide

**Why this matters:** The generic white card templates will **not** detect Betclic cards. Template matching only works when templates match your game’s card style. You need templates extracted from Betclic.

## If You Already Sent a Video

The video at `assets/2026-03-04 06-13-56.mkv` has been processed. **373 unique Betclic card templates** were extracted to `debug/betclic_candidates/`.

To label them: `python scripts/extract_betclic_from_video.py --from-candidates`

## Quick Start (3 steps) – New Video

### 1. Record a Betclic gameplay video

- Record 2–5 minutes of Betclic poker (screen capture).
- Use the same resolution as your normal play (e.g. 1920×1080).
- Include hands where community cards and hole cards are visible.
- Save as MP4 or MKV (e.g. `betclic_gameplay.mp4`).

### 2. Extract frames and card candidates

```bash
# Put your video in video_input/ folder
# Then run:
python setup_betclic.py video_input/betclic_gameplay.mp4
```

This will:
- Extract frames from the video to `training_frames/`
- Extract card candidates from those frames
- Open an interactive labeling window

### 3. Label the cards

When the labeling window opens:

- For each card image, type the card name and press Enter:
  - **AS** = Ace of Spades  
  - **KH** = King of Hearts  
  - **7D** = 7 of Diamonds  
  - **TC** = 10 of Clubs (T = Ten)
- Type **s** + Enter to skip unclear images.
- Type **q** + Enter when done (you can stop once you have most of the 52 cards).

**Naming:** Rank + Suit. Suits: H=Hearts, D=Diamonds, C=Clubs, S=Spades.

## Manual alternative

If the setup script fails, use the manual flow:

```bash
# Step 1: Extract frames
python extract_frames.py video_input/your_video.mp4

# Step 2: Extract and label cards (interactive)
python generate_card_templates.py
```

## Test recognition

After labeling:

```bash
python scripts/verify_recognition.py
```

Then run on a real frame:

```bash
python test_vision_engine.py training_frames/frame_0001.png --debug
```

## Layout notes

The system assumes a 1920×1080 frame split into a 3×3 grid (9 tables). If Betclic uses a different layout:

- Edit `config/table_layout.py` for region positions.
- Edit `config/vision_config.yaml` for table count.

## Troubleshooting

| Problem | Solution |
|--------|----------|
| No frames extracted | Check video path; try `-i 0.3` for more frames |
| No card candidates | Frames may not show cards; use `--all-slots` |
| Wrong card regions | Betclic layout may differ; adjust `COMMUNITY_CARDS_REGION` in `config/table_layout.py` |
| Low detection accuracy | Ensure templates are from Betclic; avoid mixing with generic templates |
