"""Team and venue name normalisation.

Why this matters: features like head-to-head and venue win rate are keyed by name.
If "Delhi Daredevils" and "Delhi Capitals" were different keys, Delhi's history would
reset in 2019 and the model would see a brand-new team. Same for grounds that were
renamed (Feroz Shah Kotla -> Arun Jaitley Stadium) or respelled.

Rule for teams: merge names only when it is the same franchise (same owners, same
city, same players carried over). Deccan Chargers (2008-12) and Sunrisers Hyderabad
(2013-) are different franchises, so they stay separate.
"""
from __future__ import annotations

TEAM_CODES: dict[str, str] = {
    "Chennai Super Kings": "CSK",
    "Delhi Daredevils": "DC",
    "Delhi Capitals": "DC",
    "Gujarat Titans": "GT",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Kings XI Punjab": "PBKS",
    "Punjab Kings": "PBKS",
    "Royal Challengers Bangalore": "RCB",
    "Royal Challengers Bengaluru": "RCB",
    "Rajasthan Royals": "RR",
    "Sunrisers Hyderabad": "SRH",
    # Defunct franchises: kept so their matches still update player ratings and Elo
    # of their opponents, but never offered in the UI.
    "Deccan Chargers": "DCG",
    "Pune Warriors": "PW",
    "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Kochi Tuskers Kerala": "KTK",
}

ACTIVE_TEAMS: list[str] = ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RCB", "RR", "SRH"]

TEAM_NAMES: dict[str, str] = {
    "CSK": "Chennai Super Kings",
    "DC": "Delhi Capitals",
    "GT": "Gujarat Titans",
    "KKR": "Kolkata Knight Riders",
    "LSG": "Lucknow Super Giants",
    "MI": "Mumbai Indians",
    "PBKS": "Punjab Kings",
    "RCB": "Royal Challengers Bengaluru",
    "RR": "Rajasthan Royals",
    "SRH": "Sunrisers Hyderabad",
    "DCG": "Deccan Chargers",
    "PW": "Pune Warriors",
    "GL": "Gujarat Lions",
    "RPS": "Rising Pune Supergiant",
    "KTK": "Kochi Tuskers Kerala",
}

# Raw Cricsheet venue string -> canonical "Ground, City". Anything not listed passes
# through unchanged (Cricsheet names are already consistent for most grounds).
VENUE_ALIASES: dict[str, str] = {
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "Feroz Shah Kotla": "Arun Jaitley Stadium, Delhi",  # renamed in 2019
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Sardar Patel Stadium, Motera": "Narendra Modi Stadium, Ahmedabad",  # rebuilt + renamed
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "PCA IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "PCA IS Bindra Stadium, Mohali",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",  # same ground
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Dubai International Cricket Stadium": "Dubai International Cricket Stadium, Dubai",
    "Sharjah Cricket Stadium": "Sharjah Cricket Stadium, Sharjah",
    "Andhra Cricket Association-Visakhapatnam District Cricket Association Stadium, Visakhapatnam":
        "ACA-VDCA Stadium, Visakhapatnam",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow": "Ekana Cricket Stadium, Lucknow",
    "Maharaja Yadavindra Singh International Cricket Stadium, New Chandigarh":
        "Maharaja Yadavindra Singh Stadium, New Chandigarh",
    "Himachal Pradesh Cricket Association Stadium, Dharamsala": "HPCA Stadium, Dharamsala",
}

# Grounds each franchise treats as home. Static (not per season), which is a known
# simplification: e.g. the 2020-21 UAE seasons had no home grounds at all, and there
# no Indian venue appears, so no team gets a home flag — which is the right answer.
HOME_VENUES: dict[str, set[str]] = {
    "CSK": {"MA Chidambaram Stadium, Chennai"},
    "DC": {"Arun Jaitley Stadium, Delhi", "ACA-VDCA Stadium, Visakhapatnam"},
    "GT": {"Narendra Modi Stadium, Ahmedabad"},
    "KKR": {"Eden Gardens, Kolkata"},
    "LSG": {"Ekana Cricket Stadium, Lucknow"},
    "MI": {"Wankhede Stadium, Mumbai"},
    "PBKS": {"PCA IS Bindra Stadium, Mohali", "Maharaja Yadavindra Singh Stadium, New Chandigarh",
             "HPCA Stadium, Dharamsala"},
    "RCB": {"M Chinnaswamy Stadium, Bengaluru"},
    "RR": {"Sawai Mansingh Stadium, Jaipur", "Barsapara Cricket Stadium, Guwahati"},
    "SRH": {"Rajiv Gandhi International Stadium, Hyderabad"},
    "DCG": {"Rajiv Gandhi International Stadium, Hyderabad"},
    "PW": {"Maharashtra Cricket Association Stadium, Pune"},
    "GL": {"Saurashtra Cricket Association Stadium, Rajkot", "Green Park, Kanpur"},
    "RPS": {"Maharashtra Cricket Association Stadium, Pune"},
    "KTK": {"Nehru Stadium, Kochi"},
}


def normalise_team(name: str) -> str:
    """Raw team name -> franchise code. Raises KeyError for unknown names so a new
    franchise in the data fails loudly instead of silently becoming its own team."""
    return TEAM_CODES[name]


def normalise_venue(name: str) -> str:
    return VENUE_ALIASES.get(name, name)
