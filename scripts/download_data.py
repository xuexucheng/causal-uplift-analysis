"""Download the publicly released Hillstrom trial data to data/raw/.

If downloads are blocked, use the source URL in README.md and save the file
manually as data/raw/hillstrom.csv.
"""

from pathlib import Path
from urllib.request import urlopen
import hashlib

URL = (
    "https://raw.githubusercontent.com/W-Tran/uplift-modelling/master/data/hillstrom/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
DEST = Path("data/raw/hillstrom.csv")


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already exists: {DEST} (remove it to re-download)")
        return
    with urlopen(URL, timeout=45) as response:
        data = response.read()
    if not data.startswith(b"recency,history_segment,history,"):
        raise ValueError("Downloaded data do not have the expected CSV header")
    DEST.write_bytes(data)
    print(f"Saved {len(data):,} bytes to {DEST}")
    print("SHA-256:", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
