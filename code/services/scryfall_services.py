import gzip
import json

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

def get_bulk_card_data():
    """
    Fetch card metadata from Scryfall's default-cards bulk dataset.

    Returns one record per card with its Scryfall ID, name, set code,
    collector number, and normal image URL.
    """
    url = f"{BASE_URL}/bulk-data"

    response = requests.get(url, headers=HEADERS, timeout=10)
    response.raise_for_status()
    bulk_data = response.json()

    default_cards = next(
        (item for item in bulk_data["data"] if item.get("type") == "default_cards"),
        None,
    )
    if default_cards is None:
        raise ValueError("Scryfall's default_cards bulk dataset was not found.")

    metadata = []

    def add_card_metadata(card):
        image_uris = card.get("image_uris") or {}
        image_url = image_uris.get("normal") or image_uris.get("large")

        # Double-faced cards often store their images on their individual faces.
        if image_url is None:
            for face in card.get("card_faces", []):
                face_image_uris = face.get("image_uris") or {}
                image_url = face_image_uris.get("normal") or face_image_uris.get("large")
                if image_url:
                    break

        metadata.append({
            "scryfall_id": card["id"],
            "name": card["name"],
            "set": card["set"],
            "collector_number": card["collector_number"],
            "image_url": image_url,
            "prices": card.get("prices", {}),
        })

    # Current Scryfall bulk files are gzip-compressed JSON Lines.
    jsonl_download_uri = default_cards.get("jsonl_download_uri")
    if jsonl_download_uri:
        with requests.get(
            jsonl_download_uri, headers=HEADERS, timeout=120, stream=True
        ) as cards_response:
            cards_response.raise_for_status()
            with gzip.GzipFile(fileobj=cards_response.raw) as bulk_file:
                for line in bulk_file:
                    if line.strip():
                        add_card_metadata(json.loads(line))
    else:
        # Support older bulk-data responses that provided a JSON array URL.
        download_uri = default_cards.get("download_uri")
        if not download_uri:
            raise ValueError("Scryfall bulk metadata has no download URL.")
        cards_response = requests.get(download_uri, headers=HEADERS, timeout=120)
        cards_response.raise_for_status()
        for card in cards_response.json():
            add_card_metadata(card)

    return metadata