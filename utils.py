import re
from difflib import get_close_matches

# Symbol dictionary — extend as needed
COMPANY_SYMBOLS = {
    "TATA MOTORS": "TATAMOTORS",
    "TATA STEEL": "TATASTEEL",
    "INFOSYS": "INFY",
    "TCS": "TCS",
    "RELIANCE": "RELIANCE",
    "HDFC BANK": "HDFCBANK",
    "ITC": "ITC",
    "BAJAJ AUTO": "BAJAJ-AUTO",
    "WIPRO": "WIPRO",
    "ONGC": "ONGC",
    "ICICI BANK": "ICICIBANK",
    "SBIN": "SBIN"
}

def extract_symbol_from_question(question: str):
    """Extract stock symbol from natural question text using fuzzy matching."""
    text = re.sub(r"[^a-zA-Z0-9\s]", "", question.upper())

    # Direct match
    for name, symbol in COMPANY_SYMBOLS.items():
        if name in text:
            return symbol

    # Fuzzy match for partials (e.g. "Tata" → "TATA MOTORS")
    words = text.split()
    possible = get_close_matches(" ".join(words), COMPANY_SYMBOLS.keys(), n=1, cutoff=0.5)
    if possible:
        return COMPANY_SYMBOLS[possible[0]]

    return None
