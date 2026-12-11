import requests

BASE_URL = "https://api.scryfall.com"
HEADERS = {
    "User-Agent": "MyMTGPriceChecker/1.0",
    "Accept": "application/json"
}

def get_card_by_id(scryfall_id):
    """
    Fetch a card by its Scryfall ID. Must include User-Agent and Accept headers
    """
    url = f"{BASE_URL}/cards/{scryfall_id}"

    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()

    return response.json()


def get_card_price(scryfall_id, foil=False):
    """
    Get the price of a card by its Scryfall ID.
    """
    card = get_card_by_id(scryfall_id)

    prices = card["prices"]

    if foil:
        return prices.get("usd_foil")

    return prices.get("usd")


def get_card_by_set_number(set_code, collector_number):
    """
    Fetch a card by its set code and collector number.
    """
    url = f"{BASE_URL}/cards/{set_code}/{collector_number}"

    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()

    return response.json()