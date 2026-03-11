# Poker Vision Engine

Real-time multi-table poker vision engine that detects game elements, performs card recognition, OCR, and manages up to 9 simultaneous tables with efficiency and stability.

## Features

- **Screen Processing**: Capture game window/region with multi-monitor and DPI scaling support
- **Table Detection**: Dynamic table region detection across resolutions
- **Card Recognition**: Template matching for rank and suit with multi-scale support
- **OCR**: Pot size, player stacks, bet amounts, player status
- **Multi-Table**: Parallel processing of up to 9 tables via thread pool
- **False Positive Filtering**: Temporal smoothing and stability checks
- **Real-Time**: Configurable FPS, frame skip, and performance tuning

## Requirements

- Python 3.10+
- Windows (primary target; mss works on macOS/Linux too)

## Installation

```bash
pip install -r requirements.txt
```

**Note**: EasyOCR downloads language models on first run. For GPU support, ensure PyTorch with CUDA is installed.

## Quick Start

```bash
# Run with default config (captures primary monitor)
python main.py

# Single frame test
python main.py --single-frame

# Verbose logging
python main.py -v
```

## Configuration

Edit `config/vision_config.yaml` to adjust:

- `vision.max_tables`: Max concurrent tables (1-9)
- `vision.target_fps`: Target processing rate
- `card_recognition.confidence_threshold`: Card match threshold (0.75 = 75%)
- `ocr.engine`: `easyocr` (default)
- `performance.worker_threads`: Parallel workers

## Card Templates

Card recognition requires template images. Add them to `assets/card_templates/`:

- **Naming**: `Ah.png`, `2d.png`, `Kc.png`, `10s.png` (rank + suit letter)
- **Suits**: h=hearts, d=diamonds, c=clubs, s=spades
- **Source**: Screenshot cards from your poker client at native resolution

Use `scripts/extract_cards.py` to help extract cards from a table screenshot.

## Project Structure

```
poker-app-client/
├── config/
│   └── vision_config.yaml
├── src/
│   ├── screen_capture.py    # Screen capture, DPI handling
│   ├── table_detection.py   # Table region detection
│   ├── card_recognition.py  # Card template matching
│   ├── ocr_engine.py        # Pot, stacks, bets OCR
│   ├── false_positive_filter.py
│   ├── table_processor.py   # Single-table processing
│   └── multi_table_engine.py # Main engine
├── assets/card_templates/   # Card images
├── scripts/
│   └── extract_cards.py
├── main.py
└── requirements.txt
```

## API Usage

```python
from src.multi_table_engine import MultiTableVisionEngine, VisionResult

def on_result(result: VisionResult):
    for table_id, state in result.tables.items():
        print(f"Table {table_id}: {state.cards}, pot={state.game_elements.pot_size}")

engine = MultiTableVisionEngine(on_result=on_result)
engine.start()
# ... run your app ...
engine.stop()
```

## Accuracy Notes

- **Card recognition**: Depends on template quality and similarity to game cards. Aim for 95%+ by using client-specific templates.
- **OCR**: Works best with clear, high-contrast text. Tune `preprocess` in config for low-light.
- **Table detection**: Green felt HSV ranges may need adjustment for your poker client's table color.

## Performance

- Target: 10 FPS per table with 9 tables ≈ 90 FPS total processing capacity
- Use `frame_skip` to reduce load (e.g., `frame_skip: 1` = process every 2nd frame)
- Set `ocr.gpu: true` if CUDA is available for faster OCR
