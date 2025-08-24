document.addEventListener('DOMContentLoaded', function() {
    // Dynamic toss winner dropdown update when teams are selected
    const team1Select = document.getElementById('team1');
    const team2Select = document.getElementById('team2');
    const tossWinnerSelect = document.getElementById('toss_winner');
    
    function updateTossWinnerOptions() {
        const team1 = team1Select.value;
        const team2 = team2Select.value;
        
        // Clear previous options
        tossWinnerSelect.innerHTML = '<option value="">Select Toss Winner</option>';
        
        // Add team options if selected
        if (team1) {
            const team1Option = document.createElement('option');
            team1Option.value = team1;
            team1Option.textContent = team1;
            tossWinnerSelect.appendChild(team1Option);
        }
        
        if (team2) {
            const team2Option = document.createElement('option');
            team2Option.value = team2;
            team2Option.textContent = team2;
            tossWinnerSelect.appendChild(team2Option);
        }
        
        // If neither team is selected, add a disabled option
        if (!team1 && !team2) {
            const placeholderOption = document.createElement('option');
            placeholderOption.disabled = true;
            placeholderOption.textContent = 'Select Teams First';
            tossWinnerSelect.appendChild(placeholderOption);
        }
    }
    
    // Add event listeners to team selects
    if (team1Select && team2Select) {
        team1Select.addEventListener('change', updateTossWinnerOptions);
        team2Select.addEventListener('change', updateTossWinnerOptions);
        
        // Initialize toss winner options
        updateTossWinnerOptions();
    }
    
    // Validate teams are different
    const predictionForm = document.getElementById('prediction-form');
    if (predictionForm) {
        predictionForm.addEventListener('submit', function(event) {
            const team1 = team1Select.value;
            const team2 = team2Select.value;
            const errorMessage = document.getElementById('error-message');
            
            if (team1 === team2 && team1 !== '') {
                event.preventDefault();
                errorMessage.textContent = 'Team 1 and Team 2 cannot be the same';
                errorMessage.classList.remove('hidden');
                setTimeout(() => {
                    errorMessage.classList.add('hidden');
                }, 3000);
            } else {
                // Show loading spinner
                document.getElementById('loading').classList.remove('hidden');
                predictionForm.classList.add('hidden');
                
                // Let the form submit naturally - we'll remove the AJAX submission
                // since it's causing issues with rendering the response
            }
        });
    }
    
    // Animate probability bars on result page
    const probabilityFills = document.querySelectorAll('.probability-fill');
    if (probabilityFills.length > 0) {
        // Start with width 0 and then animate to actual width
        probabilityFills.forEach(fill => {
            const targetWidth = fill.style.width;
            fill.style.width = '0%';
            
            setTimeout(() => {
                fill.style.width = targetWidth;
            }, 300);
        });
    }
    
    // Initialize animations for result page if we're on it
    if (document.querySelector('.result-container')) {
        // Animate all progress bars
        $('.probability-fill, .impact-fill').each(function() {
            const targetWidth = $(this).attr('style').match(/width: (\d+)%/)[1];
            $(this).css('width', '0').animate({width: targetWidth + '%'}, 800);
        });

        // Add interaction to stat boxes
        $('.stat-box').hover(
            function() {
                $(this).addClass('active').find('.stat-value').addClass('pop');
            },
            function() {
                $(this).removeClass('active').find('.stat-value').removeClass('pop');
            }
        );

        // Share results functionality
        $('#share-results').click(function() {
            navigator.clipboard.writeText(window.location.href);
            alert('Prediction link copied to clipboard!');
        });
    }
});