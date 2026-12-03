from ipl.ratings import PlayerRatings


def r(pid, runs=0, balls=0, out=0, bb=0, rc=0, wk=0):
    return {"player_id": pid, "runs": runs, "balls_faced": balls, "dismissed": out,
            "balls_bowled": bb, "runs_conceded": rc, "wickets": wk}


def league():
    """A small league: many average players so league averages are well defined."""
    pr = PlayerRatings()
    for m in range(40):
        pr.update([r(f"avg{i}", runs=20, balls=16, out=1, bb=24, rc=32, wk=1) for i in range(10)])
    return pr


def test_unknown_player_gets_prior():
    pr = league()
    assert pr.bowl("nobody") == 0.0
    assert pr.matches("debutant") == 0
    assert pr.bat("debutant") == pr.bat("nobody") > 0


def test_shrinkage_tames_small_samples():
    pr = league()
    pr.update([r("A", runs=18, balls=3)])                            # one lucky cameo: SR 600
    for _ in range(30):
        pr.update([r("B", runs=30, balls=20, out=1)])                # 30 solid innings: SR 150
    assert pr.bat("A") < pr.bat("B")


def test_good_bowler_positive_bad_bowler_negative():
    pr = league()
    for _ in range(25):
        pr.update([r("good", bb=24, rc=24, wk=2), r("bad", bb=24, rc=45, wk=0)])
    assert pr.bowl("good") > 0
    assert pr.bowl("bad") < 0


def test_matches_counts_appearances():
    pr = league()
    pr.update([r("C")])
    pr.update([r("C", runs=5, balls=4)])
    assert pr.matches("C") == 2


def test_recent_form_reacts_to_hot_streak():
    pr = league()
    for _ in range(40):
        pr.update([r("D", runs=15, balls=14, out=1)])   # long ordinary career
    for _ in range(10):
        pr.update([r("D", runs=55, balls=28, out=1)])   # hot last ten
    assert pr.bat_recent("D") > pr.bat("D")
    assert pr.bat_recent("debutant") == pr.bat("debutant")
    assert pr.bowl_recent("nobody") == 0.0
