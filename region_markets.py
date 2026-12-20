"""
=========================================================
Myanmar Region & Market Mapping
=========================================================
"""

# =========================================================
# 1. MYANMAR STATES & REGIONS
# =========================================================

MYANMAR_REGIONS = [
    "ကချင်ပြည်နယ်",
    "ကယားပြည်နယ်",
    "ကရင်ပြည်နယ်",
    "ချင်းပြည်နယ်",
    "မွန်ပြည်နယ်",
    "ရခိုင်ပြည်နယ်",
    "ရှမ်းပြည်နယ်",

    "စစ်ကိုင်းတိုင်းဒေသကြီး",
    "မန္တလေးတိုင်းဒေသကြီး",
    "မကွေးတိုင်းဒေသကြီး",
    "ပဲခူးတိုင်းဒေသကြီး",
    "ရန်ကုန်တိုင်းဒေသကြီး",
    "ဧရာဝတီတိုင်းဒေသကြီး",
    "တနင်္သာရီတိုင်းဒေသကြီး",

    "နေပြည်တော်"
]


# =========================================================
# 2. ACTUAL API MARKET MAPPING
# =========================================================

"""
IMPORTANT

The Crop Price API does NOT return region.

Current API result supplied by user:

shop_id:
    3

market:
    ဝါးတန်းကုန်စည်ဒိုင်

Therefore region mapping is maintained by this application.

Only confirmed/known markets should be added.
"""

REGION_MARKETS = {

    "ကချင်ပြည်နယ်": [],

    "ကယားပြည်နယ်": [],

    "ကရင်ပြည်နယ်": [],

    "ချင်းပြည်နယ်": [],

    "မွန်ပြည်နယ်": [],

    "ရခိုင်ပြည်နယ်": [],

    "ရှမ်းပြည်နယ်": [],

    "စစ်ကိုင်းတိုင်းဒေသကြီး": [],

    "မန္တလေးတိုင်းဒေသကြီး": [],

    "မကွေးတိုင်းဒေသကြီး": [],

    "ပဲခူးတိုင်းဒေသကြီး": [],

    "ရန်ကုန်တိုင်းဒေသကြီး": [
        "ဝါးတန်းကုန်စည်ဒိုင်"
    ],

    "ဧရာဝတီတိုင်းဒေသကြီး": [],

    "တနင်္သာရီတိုင်းဒေသကြီး": [],

    "နေပြည်တော်": []
}


# =========================================================
# 3. NORMALIZE
# =========================================================

def normalize_text(value):

    if value is None:
        return ""

    return (
        str(value)
        .strip()
        .casefold()
    )


# =========================================================
# 4. GET REGION LIST
# =========================================================

def get_region_list():

    return MYANMAR_REGIONS.copy()


# =========================================================
# 5. CHECK REGION
# =========================================================

def region_exists(region):

    if not region:
        return False

    normalized = normalize_text(
        region
    )

    return any(
        normalize_text(item) == normalized
        for item in MYANMAR_REGIONS
    )


# =========================================================
# 6. GET MARKETS FOR REGION
# =========================================================

def get_markets_for_region(region):

    if not region:
        return []

    return REGION_MARKETS.get(
        region,
        []
    ).copy()


# =========================================================
# 7. GET REGION FOR MARKET
# =========================================================

def get_region_for_market(market):

    if not market:
        return None

    normalized_market = normalize_text(
        market
    )

    for region, markets in REGION_MARKETS.items():

        for market_name in markets:

            if (
                normalize_text(market_name)
                == normalized_market
            ):
                return region

    return None


# =========================================================
# 8. CHECK MARKET
# =========================================================

def market_exists(market):

    return (
        get_region_for_market(market)
        is not None
    )


# =========================================================
# 9. FILTER API MARKETS BY REGION
# =========================================================

def filter_api_markets_by_region(
    region,
    api_markets
):

    if not region:
        return []

    if not isinstance(
        api_markets,
        list
    ):
        return []

    allowed = {
        normalize_text(item)
        for item in get_markets_for_region(
            region
        )
    }

    if not allowed:
        return []

    result = []

    for item in api_markets:

        if not isinstance(
            item,
            dict
        ):
            continue

        market = item.get(
            "market"
        )

        if not market:
            continue

        if normalize_text(
            market
        ) in allowed:

            result.append(item)

    return result


# =========================================================
# 10. GET ALL MAPPED MARKETS
# =========================================================

def get_all_mapped_markets():

    result = []

    for region, markets in REGION_MARKETS.items():

        for market in markets:

            result.append({
                "region": region,
                "market": market
            })

    return result


# =========================================================
# 11. GET REGION SUMMARY
# =========================================================

def get_region_summary():

    result = []

    for region in MYANMAR_REGIONS:

        markets = REGION_MARKETS.get(
            region,
            []
        )

        result.append({
            "region": region,
            "market_count": len(markets),
            "markets": markets.copy()
        })

    return result


# =========================================================
# 12. UPDATE REGION MARKETS
# =========================================================

def set_region_markets(
    region,
    markets
):

    if not region_exists(region):

        raise ValueError(
            f"Unknown Myanmar region: {region}"
        )

    if not isinstance(
        markets,
        list
    ):

        raise TypeError(
            "markets must be a list"
        )

    REGION_MARKETS[
        region
    ] = markets.copy()


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Myanmar Region & Market Mapping")
    print("=" * 60)

    print(
        "\nTotal regions:",
        len(MYANMAR_REGIONS)
    )

    print(
        "Total mapped markets:",
        len(
            get_all_mapped_markets()
        )
    )

    print("\nMapped markets:")

    for item in get_all_mapped_markets():

        print(
            f"- {item['region']} "
            f"-> {item['market']}"
        )

    print("\nRegion summary:")

    for item in get_region_summary():

        print(
            f"- {item['region']}: "
            f"{item['market_count']} market(s)"
        )

    print("\nDone.")