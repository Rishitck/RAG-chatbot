import os
import requests
import datetime
from time import sleep

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json,text/html;q=0.9",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
    "Connection": "keep-alive"
}

def run_scraper_for_symbol(symbol, output_dir):
    today = datetime.date.today()
    from_date = (today - datetime.timedelta(days=30)).strftime("%d-%m-%Y")
    to_date = today.strftime("%d-%m-%Y")

    os.makedirs(output_dir, exist_ok=True)
    base_url = "https://www.nseindia.com/api/corporate-announcements"
    session = requests.Session()
    session.get("https://www.nseindia.com", headers=HEADERS)

    url = f"{base_url}?index=equities&symbol={symbol}&from_date={from_date}&to_date={to_date}"
    res = session.get(url, headers=HEADERS, timeout=15)
    if res.status_code != 200:
        print(f"❌ Failed ({res.status_code}) for {symbol}")
        return False

    data = res.json()
    if not data:
        print(f"⚠️ No announcements found for {symbol}")
        return False

    count = 0
    for item in data:
        pdf_url = item.get("attchmntFile")
        if not pdf_url:
            continue

        filename = f"{symbol}_{item.get('dt')}.pdf"
        filepath = os.path.join(output_dir, filename)
        pdf = session.get(pdf_url, headers=HEADERS)

        with open(filepath, "wb") as f:
            f.write(pdf.content)
        print(f"⬇️  {filename}")
        count += 1
        sleep(0.5)

    print(f"✅ Downloaded {count} PDFs for {symbol}")
    return count > 0
