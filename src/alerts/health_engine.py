import numpy as np

class SubsystemHealthEngine:
    """Evaluates the current and forecasted health status of space systems based on anomaly scores."""
    
    @staticmethod
    def assess_health(current_score, predicted_trajectory, config):
        """Assesses system health based on current anomaly scores and future forecast.
        
        Parameters:
        - current_score (float): The current smoothed ensemble anomaly score.
        - predicted_trajectory (numpy.ndarray): 1D array of forecasted anomaly scores of shape (H,).
        - config (dict): Project configuration parameters containing alert thresholds.
        
        Returns:
        - dict: Health assessment containing status, risk index, and estimated lead-time-to-failure.
        """
        # Load thresholds
        warn_threshold = config['alerts']['warn_threshold']
        critical_threshold = config['alerts']['critical_threshold']
        
        # 1. Calculate forecasted failure risk index R_t
        # R_t is the mean predicted anomaly score over the forecast horizon
        R_t = float(np.mean(predicted_trajectory))
        
        # 2. Determine health status: NORMAL, WARNING, or CRITICAL
        # We consider both the current state and the forecasted trajectory risk
        max_metric = max(current_score, R_t)
        
        if max_metric >= critical_threshold:
            status = 'CRITICAL'
        elif max_metric >= warn_threshold:
            status = 'WARNING'
        else:
            status = 'NORMAL'
            
        # 3. Estimate Lead-Time-to-Failure
        # This is the first index in the predicted horizon where the forecasted score
        # exceeds the critical threshold
        lead_time = None
        for i, val in enumerate(predicted_trajectory):
            if val >= critical_threshold:
                lead_time = int(i) # 0-indexed step in the future horizon
                break
                
        return {
            'status': status,
            'risk_index': R_t,
            'lead_time_to_failure': lead_time,
            'warn_threshold': warn_threshold,
            'critical_threshold': critical_threshold
        }
