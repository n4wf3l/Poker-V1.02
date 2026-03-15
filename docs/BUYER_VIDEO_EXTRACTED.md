# Buyer's Video – Extraction Complete

**Video:** `assets/2026-03-04 06-13-56.mkv`

## What Was Done

1. **Frames extracted:** 539 frames from the video (every ~0.3s)
2. **Card candidates extracted:** 3,235 card images from community card regions
3. **Deduplicated:** 373 unique Betclic card templates saved to `debug/betclic_candidates/`

## Next Step: Label the Cards

Run:

```bash
python scripts/extract_betclic_from_video.py --from-candidates
```

For each card shown:
- Type the card name: **AS** (Ace Spades), **KH** (King Hearts), **7D** (7 Diamonds), **TC** (10 Clubs)
- Type **s** to skip
- Type **q** when done (or when you've labeled 52 cards)

Once labeled, templates are saved to `assets/cards/` and will match the Betclic game.
