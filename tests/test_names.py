import pytest

from ipl.names import ACTIVE_TEAMS, HOME_VENUES, TEAM_NAMES, normalise_team, normalise_venue


def test_franchise_renames():
    assert normalise_team("Delhi Daredevils") == "DC"
    assert normalise_team("Kings XI Punjab") == "PBKS"
    assert normalise_team("Royal Challengers Bangalore") == "RCB"
    assert normalise_team("Royal Challengers Bengaluru") == "RCB"
    assert normalise_team("Rising Pune Supergiants") == "RPS"
    assert normalise_team("Rising Pune Supergiant") == "RPS"
    assert normalise_team("Deccan Chargers") == "DCG"  # different franchise from SRH


def test_unknown_team_raises():
    with pytest.raises(KeyError):
        normalise_team("Narnia XI")


def test_venue_aliases():
    assert normalise_venue("M.Chinnaswamy Stadium") == normalise_venue("M Chinnaswamy Stadium, Bengaluru")
    assert normalise_venue("M Chinnaswamy Stadium, Bangalore") == "M Chinnaswamy Stadium, Bengaluru"
    assert normalise_venue("Sardar Patel Stadium, Motera") == "Narendra Modi Stadium, Ahmedabad"
    assert normalise_venue("Feroz Shah Kotla, Delhi") == normalise_venue("Arun Jaitley Stadium")
    assert normalise_venue("Subrata Roy Sahara Stadium, Pune") == "Maharashtra Cricket Association Stadium, Pune"


def test_unknown_venue_passes_through():
    assert normalise_venue("Some New Ground") == "Some New Ground"


def test_every_active_team_has_home_and_name():
    assert set(HOME_VENUES) >= set(ACTIVE_TEAMS)
    assert set(TEAM_NAMES) >= set(ACTIVE_TEAMS)
