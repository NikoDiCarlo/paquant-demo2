Full Prompt for this Paquant code generation:

"Implement a market microstructure-based strategy using order flow imbalance. 
Calculate the intraday "pressure" metric: pressure = (high - open)/(high - low) - (open - low)/(high - low), normalized to [-1, 1] where +1 indicates all buying pressure (open=low, close near high) and -1 indicates selling pressure. 
Compute a 10-period exponential moving average of pressure (EMA_pressure). 
Additionally, calculate volume-weighted pressure (VWP) by multiplying each bar's pressure by its volume, then taking a 10-period EMA. 
Enter long when: (1) EMA_pressure > 0.3 AND (2) VWP crosses above its 20-period simple moving average AND (3) current volume exceeds 1.5x the 20-period average volume (confirming breakout). 
Exit when EMA_pressure drops below 0.1 OR volume drops below 0.8x average. 
Use a trailing stop: track the highest EMA_pressure since entry, exit if current EMA_pressure drops more than 0.4 below the peak (momentum exhaustion)."
