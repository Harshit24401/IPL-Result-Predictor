import os
import logging
import joblib
import numpy as np
from django.conf import settings
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.db.models import Q, Sum, Count, Avg
from .models import MatchPredictionFeatures
from .ml_models import predict_match, get_team_and_venue_options , calculate_model_metrics

logger = logging.getLogger(__name__)

def index(request):
    """Render the prediction form with dynamic dropdowns"""
    # Get unique teams and venues using helper function
    teams, venues = get_team_and_venue_options()
    
    return render(request, 'predictor/index.html', {
        'teams': teams,
        'venues': venues
    })

def predict(request):
    """Handle prediction requests and return results"""
    if request.method != 'POST':
        return redirect('predictor:index')
    
    # Extract inputs
    team1 = request.POST['team1']
    team2 = request.POST['team2']
    venue = request.POST['venue']
    toss_winner = request.POST['toss_winner']
    toss_decision = request.POST['toss_decision']
    
    # Validate teams are different
    if team1 == team2:
        return render(request, 'predictor/error.html', {
            'error': 'Team 1 and Team 2 must be different'
        })
    
    # Use predict_match function from ml_models.py
    result = predict_match(team1, team2, toss_winner, toss_decision, venue)
    
    # Get team1 stats
    team1_stats = MatchPredictionFeatures.objects.filter(
        Q(team1=team1) | Q(team2=team1)
    ).aggregate(
        team1_season_wins=Sum('team1_season_wins'),
        team1_season_losses=Sum('team1_season_losses')
    )
    
    # Get team2 stats
    team2_stats = MatchPredictionFeatures.objects.filter(
        Q(team1=team2) | Q(team2=team2)
    ).aggregate(
        team2_season_wins=Sum('team2_season_wins'),
        team2_season_losses=Sum('team2_season_losses')
    )
    
    # Get head-to-head stats
    h2h_stats = MatchPredictionFeatures.objects.filter(
        Q(team1=team1, team2=team2) | Q(team1=team2, team2=team1)
    ).aggregate(
        total_matches=Count('id'),
        team1_wins=Sum('h2h_team1_wins'),
        team2_wins=Sum('h2h_team2_wins')
    )
    
    # Get venue stats
    venue_stats = MatchPredictionFeatures.objects.filter(
        venue=venue
    ).aggregate(
        total_matches=Count('id'),
        team1_wins=Count('id', filter=Q(winner=team1)),
        team2_wins=Count('id', filter=Q(winner=team2))
    )
    
    # Handle None values for stats
    team1_season_wins = team1_stats.get('team1_season_wins') or 0
    team1_season_losses = team1_stats.get('team1_season_losses') or 1
    team2_season_wins = team2_stats.get('team2_season_wins') or 0
    team2_season_losses = team2_stats.get('team2_season_losses') or 1
    
    # Prepare prediction factors
    prediction_factors = [
        {'name': 'Team Current Form', 'impact': 35},
        {'name': 'Head-to-Head Record', 'impact': 25},
        {'name': 'Venue Performance', 'impact': 20},
        {'name': 'Toss Advantage', 'impact': 15},
        {'name': 'Player Availability', 'impact': 5}
    ]
    
    # Get performance metrics
    performance_metrics = calculate_model_metrics()

    context = {
        'predicted_winner': result['predicted_winner'],
        'probability': result['probability'] * 100,  # Convert to percentage
        'team1': team1,
        'team2': team2,
        'team1_win_prob': round(result['team1_win_prob'] * 100, 1),
        'team2_win_prob': round(result['team2_win_prob'] * 100, 1),
        'venue': venue,
        'toss_winner': toss_winner,
        'toss_decision': toss_decision,
        'prediction_factors': prediction_factors,
        'team1_season_stats': {
            'wins': team1_season_wins,
            'losses': team1_season_losses,
            'win_rate': round((team1_season_wins / (team1_season_wins + team1_season_losses)) * 100, 1),
        },
        'team2_season_stats': {
            'wins': team2_season_wins,
            'losses': team2_season_losses,
            'win_rate': round((team2_season_wins / (team2_season_wins + team2_season_losses)) * 100, 1),
        },
        'h2h_stats': {
            'team1_wins': h2h_stats.get('team1_wins') or 0,
            'team2_wins': h2h_stats.get('team2_wins') or 0,
            'last_meeting_result': f"{team1 if h2h_stats.get('team1_wins', 0) > h2h_stats.get('team2_wins', 0) else team2} Won",
        },
        'venue_stats': {
            'total_matches': venue_stats.get('total_matches') or 0,
            'team1_wins': venue_stats.get('team1_wins') or 0,
            'team2_wins': venue_stats.get('team2_wins') or 0,
        },
        'performance_metrics': performance_metrics
    }
    
    return render(request, 'predictor/result.html', context) 