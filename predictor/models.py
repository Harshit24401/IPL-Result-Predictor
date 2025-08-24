from django.db import models

class MatchPredictionFeatures(models.Model):
    team1 = models.CharField(max_length=100)
    team2 = models.CharField(max_length=100)
    venue = models.CharField(max_length=100)
    winner = models.CharField(max_length=100)
    team1_recent_wins = models.FloatField(null=True, blank=True)
    team1_recent_matches = models.FloatField(null=True, blank=True)
    team1_season_wins = models.FloatField(null=True, blank=True)
    team1_season_losses = models.FloatField(null=True, blank=True)
    team2_recent_wins = models.FloatField(null=True, blank=True)
    team2_recent_matches = models.FloatField(null=True, blank=True)
    team2_season_wins = models.FloatField(null=True, blank=True)
    team2_season_losses = models.FloatField(null=True, blank=True)
    h2h_total_matches = models.FloatField(null=True, blank=True)
    h2h_team1_wins = models.FloatField(null=True, blank=True)
    h2h_team2_wins = models.FloatField(null=True, blank=True)
    venue_matches = models.FloatField(null=True, blank=True)
    venue_toss_win_rate = models.FloatField(null=True, blank=True)
    venue_bat_first_win_rate = models.FloatField(null=True, blank=True)
    venue_field_first_win_rate = models.FloatField(null=True, blank=True)

    class Meta:
        db_table = 'match_prediction_features'  # Tell Django to use existing table
        managed = False       # Prevent Django from creating/migrating this table
        
    def __str__(self):
        return f"{self.team1} vs {self.team2} at {self.venue}"
    
    # predictor/models.py
from django.db import models

class Matches(models.Model):
    season = models.CharField(max_length=10)
    city = models.CharField(max_length=100)
    date = models.DateField()
    match_type = models.CharField(max_length=50)
    player_of_match = models.CharField(max_length=100)
    venue = models.CharField(max_length=200)
    team1 = models.CharField(max_length=100)
    team2 = models.CharField(max_length=100)
    toss_winner = models.CharField(max_length=100)
    toss_decision = models.CharField(max_length=10)
    winner = models.CharField(max_length=100)
    result = models.CharField(max_length=20)
    result_margin = models.FloatField(null=True)
    target_runs = models.FloatField(null=True)
    target_overs = models.FloatField(null=True)
    super_over = models.CharField(max_length=5, null=True)
    method = models.CharField(max_length=50, null=True)
    umpire1 = models.CharField(max_length=100)
    umpire2 = models.CharField(max_length=100)

    class Meta:
        db_table = 'matches'  # Tell Django to use existing table
        managed = False       # Prevent Django from creating/migrating this table

class TeamPerformance(models.Model):
    team = models.CharField(max_length=100)
    season = models.CharField(max_length=10)
    matches_played = models.IntegerField()
    wins = models.IntegerField()
    losses = models.IntegerField()
    avg_win_runs_margin = models.FloatField()
    avg_win_wickets_margin = models.FloatField()

class TeamHeadToHead(models.Model):
    season = models.CharField(max_length=10)
    team1 = models.CharField(max_length=100)
    team2 = models.CharField(max_length=100)
    total_matches = models.IntegerField()
    team1_wins = models.IntegerField()
    team2_wins = models.IntegerField()
    no_result = models.IntegerField()
    avg_team1_win_margin = models.FloatField()
    avg_team2_win_margin = models.FloatField()

class TeamVenuePerformance(models.Model):
    team = models.CharField(max_length=100)
    venue = models.CharField(max_length=200)
    matches_played = models.IntegerField()
    matches_won = models.IntegerField()
    matches_lost = models.IntegerField()
    win_percentage = models.FloatField()
    toss_won = models.IntegerField()
    toss_win_percentage = models.FloatField()
    bat_first_count = models.IntegerField()
    field_first_count = models.IntegerField()
    bat_first_wins = models.IntegerField()
    field_first_wins = models.IntegerField()
    bat_first_win_percentage = models.FloatField()
    field_first_win_percentage = models.FloatField()
    avg_runs_scored = models.FloatField()
    avg_wickets_taken = models.FloatField()

    class Meta:
        unique_together = (('team', 'venue'),)