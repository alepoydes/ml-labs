def feature(current_log_price, past_log_price, window):
    return (1000.0 / window) * (current_log_price - past_log_price)
