from django.contrib import admin
from .models import MatchPredictionFeatures

@admin.register(MatchPredictionFeatures)
class MatchPredictionFeaturesAdmin(admin.ModelAdmin):
    list_display = ('team1', 'team2', 'venue', 'winner')
    list_filter = ('team1', 'team2', 'venue')
    search_fields = ('team1', 'team2', 'venue')