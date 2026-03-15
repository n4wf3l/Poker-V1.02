# Card Templates (Vision Engine)

**52 templates included.** Used by `src/vision/card_detector.py` for template matching.

## Naming Format

- **AH.png** - Ace of Hearts
- **2D.png** - 2 of Diamonds
- **TC.png** - 10 of Clubs (T = Ten)
- **KS.png** - King of Spades

Ranks: A, 2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K  
Suits: H (hearts), D (diamonds), C (clubs), S (spades)

## Source

Default deck from [ntkhang03/poker-cards](https://github.com/ntkhang03/poker-cards), resized to 40×40.  
To fetch/refresh: `python scripts/fetch_full_deck.py`

## Custom Templates

For best accuracy on a specific poker client, replace with screenshots from that client at native resolution.
