# Card Templates

Place card template images here for the card recognition engine.

## Naming Convention

- **Format**: `{rank}{suit}.png` or `.jpg`
- **Rank**: A, 2, 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K
- **Suit**: h (hearts), d (diamonds), c (clubs), s (spades)

## Examples

- `Ah.png` - Ace of Hearts
- `2d.png` - 2 of Diamonds
- `Kc.png` - King of Clubs
- `10s.png` - 10 of Spades

## Template Guidelines

1. **Size**: 80x112 pixels recommended (or proportional)
2. **Background**: Transparent or consistent
3. **Source**: Screenshot cards from your target poker client at 1:1 scale
4. **Consistency**: Use the same card style/skin for all templates

## Generating Templates

1. Open your poker client
2. Take a screenshot of a full table
3. Crop individual cards using an image editor
4. Save with the naming convention above
5. Optionally use `scripts/extract_cards.py` if provided
