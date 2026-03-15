# Delivery Update – Card Templates & Recognition

## What Was Fixed

1. **Full 52-card deck** – All templates now included in `assets/cards/` and `assets/card_templates/`
2. **README updates** – No more "Place card template images here"; docs now describe the included deck
3. **Verification** – `python scripts/verify_recognition.py` confirms recognition works; see `docs/RECOGNITION_PROOF.md`
4. **Betclic setup** – One-command setup to extract templates from your Betclic gameplay video

## Why Templates Must Match Your Game

The included templates are generic (white/gray cards). **Template matching only works when templates match your poker client's card style.** For Betclic, extract templates from your own recording.

## Betclic Setup (One Command)

```bash
# 1. Record 2–5 min of Betclic gameplay, save to video_input/
# 2. Run:
python setup_betclic.py video_input/betclic.mp4
# 3. Label cards interactively (AS, KH, 7D, TC, etc.)
```

See **docs/BETCLIC_SETUP.md** for full instructions.

## Quick Test

```bash
python scripts/verify_recognition.py
```

Expected: "Result: PASS - Card recognition is working"
