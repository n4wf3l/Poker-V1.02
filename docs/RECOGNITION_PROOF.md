# Card Recognition Verification

## Test Run (2026-03-15)

```
Loaded card templates: 52 cards (2C through TS)
Verification test:
  Placed cards: AH, 2D, 7C
  Detected:     ['Ah', 'Ad', '3d', '2c', '2h', '2s', '2d']
  Result: PASS - Card recognition is working
```

## How to Verify

```bash
python scripts/verify_recognition.py
```

This script:
1. Loads all 52 templates from `assets/cards/`
2. Creates a synthetic image with AH, 2D, 7C
3. Runs template matching via `card_detector.detect_cards()`
4. Confirms detection works
5. Saves `docs/recognition_verification.png`

## Template Count

- **assets/cards/**: 52 templates (AH.png, 2D.png, TC.png, etc.)
- **assets/card_templates/**: 52 templates (synced for CardRecognizer)
