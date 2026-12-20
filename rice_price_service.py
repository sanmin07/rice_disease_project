


"""
=========================================================
Rice Price API Service
=========================================================

External API:
https://crop-price-api.fastapicloud.dev

Features:
    - Health check
    - Markets
    - Crops
    - All prices
    - Today's prices
    - Latest prices
    - Price history
    - Pagination
    - Safe error handling
=========================================================
"""

import logging
from datetime import datetime, timedelta

import requests


# =========================================================
# CONFIGURATION
# =========================================================

BASE_URL = "https://crop-price-api.fastapicloud.dev/api"

HEALTH_URL = f"{BASE_URL}/health"
MARKETS_URL = f"{BASE_URL}/prices/markets"
CROPS_URL = f"{BASE_URL}/prices/crops"
PRICES_URL = f"{BASE_URL}/prices"

DEFAULT_TIMEOUT = 15

logger = logging.getLogger(__name__)


# =========================================================
# INTERNAL REQUEST HELPER
# =========================================================

def api_get(
    url,
    params=None,
    timeout=DEFAULT_TIMEOUT
):
    """
    Send GET request to Crop Price API.
    """

    logger.info(
        "Crop Price API request: %s params=%s",
        url,
        params
    )

    response = requests.get(
        url,
        params=params,
        timeout=timeout,
        headers={
            "Accept": "application/json"
        }
    )

    logger.info(
        "Crop Price API response: status=%s",
        response.status_code
    )

    response.raise_for_status()

    return response.json()


# =========================================================
# HEALTH CHECK
# =========================================================

def get_health():
    """
    Check Crop Price API health.
    """

    return api_get(
        HEALTH_URL
    )


def health_check():
    """
    Check whether Crop Price API is running.
    """

    return get_health()


# =========================================================
# GET MARKETS
# =========================================================

def get_markets(
    page=1,
    limit=50,
    shop_id=None
):
    """
    Get markets.

    API:
        GET /api/prices/markets

    Parameters:
        page
        limit
        shop_id
    """

    # -----------------------------------------------------
    # Validate page
    # -----------------------------------------------------

    try:
        page = int(page)

    except (ValueError, TypeError):

        page = 1

    page = max(
        1,
        page
    )

    # -----------------------------------------------------
    # Validate limit
    # -----------------------------------------------------

    try:
        limit = int(limit)

    except (ValueError, TypeError):

        limit = 50

    limit = min(
        max(1, limit),
        1000
    )

    # -----------------------------------------------------
    # Build parameters
    # -----------------------------------------------------

    params = {
        "page": page,
        "limit": limit
    }

    if shop_id:

        params["shop_id"] = str(
            shop_id
        )

    # -----------------------------------------------------
    # Request
    # -----------------------------------------------------

    return api_get(
        MARKETS_URL,
        params=params
    )


# =========================================================
# GET ALL MARKETS
# =========================================================

def get_all_markets(
    shop_id=None
):
    """
    Automatically request all market pages.
    """

    all_data = []

    page = 1
    limit = 1000

    while True:

        result = get_markets(
            page=page,
            limit=limit,
            shop_id=shop_id
        )

        data = result.get(
            "data",
            []
        )

        if not isinstance(
            data,
            list
        ):
            data = []

        all_data.extend(
            data
        )

        has_next = result.get(
            "has_next",
            False
        )

        if not has_next:
            break

        page += 1

    return {
        "total_results": len(all_data),
        "page": 1,
        "limit": len(all_data),
        "total_pages": 1,
        "has_next": False,
        "has_previous": False,
        "data": all_data
    }


# =========================================================
# GET CROPS
# =========================================================

def get_crops(
    page=1,
    limit=50
):
    """
    Get available crops.
    """

    # -----------------------------------------------------
    # Validate page
    # -----------------------------------------------------

    try:
        page = int(page)

    except (ValueError, TypeError):

        page = 1

    page = max(
        1,
        page
    )

    # -----------------------------------------------------
    # Validate limit
    # -----------------------------------------------------

    try:
        limit = int(limit)

    except (ValueError, TypeError):

        limit = 50

    limit = min(
        max(1, limit),
        1000
    )

    # -----------------------------------------------------
    # Parameters
    # -----------------------------------------------------

    params = {
        "page": page,
        "limit": limit
    }

    # -----------------------------------------------------
    # Request
    # -----------------------------------------------------

    return api_get(
        CROPS_URL,
        params=params
    )


# =========================================================
# VALIDATE DATE
# =========================================================

def validate_date(
    date_value,
    field_name="date"
):
    """
    Validate date format:

        YYYY-MM-DD
    """

    if not date_value:
        return None

    date_value = str(
        date_value
    ).strip()

    try:

        datetime.strptime(
            date_value,
            "%Y-%m-%d"
        )

    except ValueError:

        raise ValueError(
            f"{field_name} must use "
            f"YYYY-MM-DD format."
        )

    return date_value


# =========================================================
# GET ALL PRICE DATA
# =========================================================

def get_prices(
    page=1,
    limit=50,
    exact_date=None,
    from_date=None,
    to_date=None,
    shop_id=None,
    market=None,
    crop_name=None
):
    """
    Get crop price records with advanced filtering.

    API:
        GET /api/prices

    Pagination:
        page
        limit

    Date filters:
        exact_date
        from_date
        to_date

    Other filters:
        shop_id
        market
        crop_name

    IMPORTANT:
        exact_date has priority over
        from_date and to_date.
    """

    # =====================================================
    # PAGINATION
    # =====================================================

    try:

        page = int(page)

    except (ValueError, TypeError):

        page = 1

    page = max(
        1,
        page
    )

    try:

        limit = int(limit)

    except (ValueError, TypeError):

        limit = 50

    limit = min(
        max(1, limit),
        1000
    )

    # =====================================================
    # DATE VALIDATION
    # =====================================================

    exact_date = validate_date(
        exact_date,
        "exact_date"
    )

    from_date = validate_date(
        from_date,
        "from_date"
    )

    to_date = validate_date(
        to_date,
        "to_date"
    )

    # =====================================================
    # EXACT DATE HAS PRIORITY
    # =====================================================

    if exact_date:

        from_date = None
        to_date = None

    # =====================================================
    # DATE RANGE VALIDATION
    # =====================================================

    if from_date and to_date:

        from_obj = datetime.strptime(
            from_date,
            "%Y-%m-%d"
        ).date()

        to_obj = datetime.strptime(
            to_date,
            "%Y-%m-%d"
        ).date()

        if from_obj > to_obj:

            raise ValueError(
                "from_date cannot be "
                "later than to_date."
            )

    # =====================================================
    # BUILD PARAMETERS
    # =====================================================

    params = {
        "page": page,
        "limit": limit
    }

    # -----------------------------------------------------
    # Exact date
    # -----------------------------------------------------

    if exact_date:

        params["exact_date"] = exact_date

    # -----------------------------------------------------
    # Date range
    # -----------------------------------------------------

    else:

        if from_date:

            params["from_date"] = from_date

        if to_date:

            params["to_date"] = to_date

    # -----------------------------------------------------
    # Shop ID
    # -----------------------------------------------------

    if shop_id:

        params["shop_id"] = str(
            shop_id
        ).strip()

    # -----------------------------------------------------
    # Market
    # -----------------------------------------------------

    if market:

        params["market"] = str(
            market
        ).strip()

    # -----------------------------------------------------
    # Crop
    # -----------------------------------------------------

    if crop_name:

        params["crop_name"] = str(
            crop_name
        ).strip()

    # =====================================================
    # LOG
    # =====================================================

    logger.info(
        "Getting crop prices: %s",
        params
    )

    # =====================================================
    # REQUEST
    # =====================================================

    return api_get(
        PRICES_URL,
        params=params
    )


# =========================================================
# GET TODAY'S PRICES
# =========================================================

def get_today_prices(
    market=None,
    crop_name=None,
    shop_id=None
):
    """
    Get today's prices.

    If there are no records for today,
    the API may return an empty data list.
    """

    today = datetime.now().strftime(
        "%Y-%m-%d"
    )

    logger.info(
        "Getting today's crop prices: %s",
        today
    )

    return get_prices(
        page=1,
        limit=1000,
        exact_date=today,
        market=market,
        crop_name=crop_name,
        shop_id=shop_id
    )


# =========================================================
# GET PRICES FOR SPECIFIC DATE
# =========================================================

def get_prices_by_date(
    date,
    market=None,
    crop_name=None,
    shop_id=None
):
    """
    Get prices for a specific date.

    Example:
        get_prices_by_date("2026-08-25")
    """

    date = validate_date(
        date,
        "date"
    )

    return get_prices(
        page=1,
        limit=1000,
        exact_date=date,
        market=market,
        crop_name=crop_name,
        shop_id=shop_id
    )


# =========================================================
# GET PRICES BY DATE RANGE
# =========================================================

def get_prices_by_date_range(
    from_date,
    to_date,
    market=None,
    crop_name=None,
    shop_id=None,
    page=1,
    limit=50
):
    """
    Get prices within a date range.

    Example:
        get_prices_by_date_range(
            "2026-08-01",
            "2026-08-25"
        )
    """

    from_date = validate_date(
        from_date,
        "from_date"
    )

    to_date = validate_date(
        to_date,
        "to_date"
    )

    return get_prices(
        page=page,
        limit=limit,
        from_date=from_date,
        to_date=to_date,
        market=market,
        crop_name=crop_name,
        shop_id=shop_id
    )


# =========================================================
# GET LATEST PRICES
# =========================================================

def get_latest_prices(
    market=None,
    crop_name=None,
    shop_id=None
):
    """
    Get latest available price records.

    This does not assume today's date.
    """

    result = get_prices(
        page=1,
        limit=1000,
        market=market,
        crop_name=crop_name,
        shop_id=shop_id
    )

    data = result.get(
        "data",
        []
    )

    if not isinstance(
        data,
        list
    ):
        data = []

    if not data:

        return {
            "total_results": 0,
            "latest_date": None,
            "data": []
        }

    latest_date = None

    # -----------------------------------------------------
    # Find latest date
    # -----------------------------------------------------

    for item in data:

        if not isinstance(
            item,
            dict
        ):
            continue

        date_value = item.get(
            "date"
        )

        if not date_value:
            continue

        date_string = str(
            date_value
        )[:10]

        if (
            latest_date is None
            or date_string > latest_date
        ):

            latest_date = date_string

    # -----------------------------------------------------
    # No valid date
    # -----------------------------------------------------

    if latest_date is None:

        return {
            "total_results": len(data),
            "latest_date": None,
            "data": data
        }

    # -----------------------------------------------------
    # Filter latest records
    # -----------------------------------------------------

    latest_data = []

    for item in data:

        if not isinstance(
            item,
            dict
        ):
            continue

        item_date = str(
            item.get(
                "date",
                ""
            )
        )[:10]

        if item_date == latest_date:

            latest_data.append(
                item
            )

    return {
        "total_results": len(
            latest_data
        ),
        "latest_date": latest_date,
        "data": latest_data
    }


# =========================================================
# GET PRICE HISTORY
# =========================================================

def get_price_history(
    days=7,
    market=None,
    crop_name=None,
    shop_id=None
):
    """
    Get price history.

    Supported:
        7 days
        30 days

    Uses exact_date requests.
    """

    try:

        days = int(days)

    except (ValueError, TypeError):

        days = 7

    if days not in (
        7,
        30
    ):

        days = 7

    end_date = datetime.now().date()

    start_date = (
        end_date
        - timedelta(
            days=days - 1
        )
    )

    all_data = []

    current_date = start_date

    while current_date <= end_date:

        date_string = current_date.strftime(
            "%Y-%m-%d"
        )

        try:

            result = get_prices(
                page=1,
                limit=1000,
                exact_date=date_string,
                market=market,
                crop_name=crop_name,
                shop_id=shop_id
            )

            data = result.get(
                "data",
                []
            )

            if isinstance(
                data,
                list
            ):

                all_data.extend(
                    data
                )

        except requests.RequestException as e:

            logger.warning(
                "Could not get prices for %s: %s",
                date_string,
                e
            )

        current_date += timedelta(
            days=1
        )

    return {
        "total_results": len(
            all_data
        ),
        "days": days,
        "start_date": start_date.strftime(
            "%Y-%m-%d"
        ),
        "end_date": end_date.strftime(
            "%Y-%m-%d"
        ),
        "data": all_data
    }


# =========================================================
# GET AVAILABLE HISTORY
# =========================================================

def get_available_history(
    days=30,
    market=None,
    crop_name=None,
    shop_id=None
):
    """
    Get available history based on
    the latest date returned by API.
    """

    try:

        days = int(days)

    except (ValueError, TypeError):

        days = 30

    days = max(
        1,
        min(days, 365)
    )

    result = get_prices(
        page=1,
        limit=1000,
        market=market,
        crop_name=crop_name,
        shop_id=shop_id
    )

    data = result.get(
        "data",
        []
    )

    if not isinstance(
        data,
        list
    ):

        data = []

    if not data:

        return {
            "total_results": 0,
            "days": days,
            "latest_date": None,
            "data": []
        }

    parsed = []

    for item in data:

        if not isinstance(
            item,
            dict
        ):
            continue

        date_value = item.get(
            "date"
        )

        if not date_value:
            continue

        date_string = str(
            date_value
        )[:10]

        try:

            datetime.strptime(
                date_string,
                "%Y-%m-%d"
            )

        except ValueError:

            continue

        parsed.append(
            (
                date_string,
                item
            )
        )

    if not parsed:

        return {
            "total_results": 0,
            "days": days,
            "latest_date": None,
            "data": []
        }

    latest_date = max(
        date_value
        for date_value, _ in parsed
    )

    latest_datetime = datetime.strptime(
        latest_date,
        "%Y-%m-%d"
    ).date()

    first_allowed_date = (
        latest_datetime
        - timedelta(
            days=days - 1
        )
    )

    filtered = []

    for date_string, item in parsed:

        try:

            item_date = datetime.strptime(
                date_string,
                "%Y-%m-%d"
            ).date()

        except ValueError:

            continue

        if (
            first_allowed_date
            <= item_date
            <= latest_datetime
        ):

            filtered.append(
                item
            )

    return {
        "total_results": len(
            filtered
        ),
        "days": days,
        "latest_date": latest_date,
        "data": filtered
    }


# =========================================================
# TEST HELPER
# =========================================================

def print_test_result(
    title,
    result
):
    """
    Print API result in readable format.
    """

    print()
    print("-" * 60)
    print(title)
    print("-" * 60)

    print(result)


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s - "
            "%(levelname)s - "
            "%(message)s"
        )
    )

    print()
    print("=" * 60)
    print("Crop Price API Test")
    print("=" * 60)

    # =====================================================
    # HEALTH
    # =====================================================

    try:

        health = get_health()

        print_test_result(
            "HEALTH",
            health
        )

    except Exception as e:

        print(
            "\nHealth error:",
            e
        )

    # =====================================================
    # MARKETS
    # =====================================================

    try:

        markets = get_markets(
            page=1,
            limit=50
        )

        print_test_result(
            "MARKETS",
            markets
        )

    except Exception as e:

        print(
            "\nMarkets error:",
            e
        )

    # =====================================================
    # CROPS
    # =====================================================

    try:

        crops = get_crops(
            page=1,
            limit=50
        )

        print_test_result(
            "CROPS",
            crops
        )

    except Exception as e:

        print(
            "\nCrops error:",
            e
        )

    # =====================================================
    # ALL PRICES
    # =====================================================

    try:

        prices = get_prices(
            page=1,
            limit=10
        )

        print_test_result(
            "ALL PRICES",
            prices
        )

    except Exception as e:

        print(
            "\nPrices error:",
            e
        )

    # =====================================================
    # PAGINATION TEST
    # =====================================================

    try:

        page_2 = get_prices(
            page=2,
            limit=10
        )

        print_test_result(
            "PAGE 2",
            page_2
        )

    except Exception as e:

        print(
            "\nPage 2 error:",
            e
        )

    # =====================================================
    # EXACT DATE TEST
    # =====================================================

    try:

        exact = get_prices(
            page=1,
            limit=10,
            exact_date="2026-08-25"
        )

        print_test_result(
            "EXACT DATE: 2026-08-25",
            exact
        )

    except Exception as e:

        print(
            "\nExact date error:",
            e
        )

    # =====================================================
    # DATE RANGE TEST
    # =====================================================

    try:

        date_range = get_prices(
            page=1,
            limit=10,
            from_date="2026-08-01",
            to_date="2026-08-25"
        )

        print_test_result(
            "DATE RANGE: 2026-08-01 -> 2026-08-25",
            date_range
        )

    except Exception as e:

        print(
            "\nDate range error:",
            e
        )

    # =====================================================
    # TODAY
    # =====================================================

    try:

        today = get_today_prices()

        print_test_result(
            "TODAY'S PRICES",
            today
        )

    except Exception as e:

        print(
            "\nToday's prices error:",
            e
        )

    # =====================================================
    # LATEST
    # =====================================================

    try:

        latest = get_latest_prices()

        print_test_result(
            "LATEST PRICES",
            latest
        )

    except Exception as e:

        print(
            "\nLatest prices error:",
            e
        )

    # =====================================================
    # HISTORY
    # =====================================================

    try:

        history = get_available_history(
            days=7
        )

        print_test_result(
            "AVAILABLE 7-DAY HISTORY",
            history
        )

    except Exception as e:

        print(
            "\nHistory error:",
            e
        )

    print()
    print("=" * 60)
    print("Test completed")
    print("=" * 60)