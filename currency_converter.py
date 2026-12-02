
import requests


def get_exchange_rate(from_currency: str, to_currency: str):
    """
    Fetch the latest available exchange rate
    between two currencies.
    """

    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()

    if not from_currency or not to_currency:
        raise ValueError("Currency codes cannot be empty.")

    # No API request needed for the same currency
    if from_currency == to_currency:
        return {
            "base": from_currency,
            "quote": to_currency,
            "rate": 1.0,
            "date": None,
            "source": "Same currency",
        }

    url = (
        f"https://api.frankfurter.dev/v2/"
        f"rate/{from_currency}/{to_currency}"
    )

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        data = response.json()

        return {
            "base": data["base"],
            "quote": data["quote"],
            "rate": float(data["rate"]),
            "date": data["date"],
            "source": "Frankfurter API",
        }

    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Unable to fetch exchange rate: {e}"
        ) from e

    except (KeyError, TypeError, ValueError) as e:
        raise RuntimeError(
            f"Invalid exchange-rate response: {e}"
        ) from e


def convert_currency(amount: float, from_currency: str, to_currency: str):
    """
    Convert an amount from one currency to another.
    """

    amount = float(amount)

    if amount < 0:
        raise ValueError("Amount cannot be negative.")

    exchange_data = get_exchange_rate(
        from_currency,
        to_currency,
    )

    converted_amount = amount * exchange_data["rate"]

    return {
        "original_amount": amount,
        "from_currency": exchange_data["base"],
        "to_currency": exchange_data["quote"],
        "exchange_rate": exchange_data["rate"],
        "converted_amount": round(converted_amount, 2),
        "rate_date": exchange_data["date"],
        "source": exchange_data["source"],
    }
