# Intro
In this project, we develop a Long Short-Term Memory (LSTM) recurrent neural networt to predict when a the next subway incident will occur, and what the incident code will be, given a chronological sequence of previous incidents on the same subway line. The motivation behind using an LSTM is that previous incidents may contain temporal dependencies that provide useful information for predicting future incidents, such as when one incident results in cascading delays.
# Model

# Data
## Source
We use the [TTC Subway Delay Data](https://open.toronto.ca/dataset/ttc-subway-delay-data/), published by the TTC on the City of Toronto Data Portal. 


## Summary Statistics
After preprocessing, the current dataset contains 187250 incident records.

## Preprocessing and features
We standardized line names and station aliases, dropped incidents with no recognized station names/direction after standardization or incidents that fall outside of the five incident code categories. Incidents involving multiple lines were split into different incidents only involving one line, and applied a log scale transformation to the delay and gap durations. 

For model input, we sorted incidents chronologically, and grouped them by date, line and direction. Within each group, we built sliding windows of five consecutive incidents, where the target is the next incident's' code category and the time between that incident and the final incident in the window. This elapsed time is distinct from the min gap field, and is computed using the incident timestamps.

We do not use data augmentation.
# Training

# Results

# Ethical Considerations
While predicting incidents on the TTC subway network may result in better operational planning and
resource allocation, there are several ethical considerations that should be kept in mind. The model
cannot guarantee when or where an incident can occur; it can only make predictions on when another
incident will occur.
One concern is the potential for false positives or false negatives. A false prediction of a future
incident could lead to wasted resources, as maintenance technicians could be sent to address a
predicted future incident that never occurred. Similarly, failing to predict an incident in the near
future could lead to inadequate preparation and larger service disruptions/danger than what would
have happened if the model’s predictions were not accounted for in decision-making. Since the
model also learns from historical data, predictions about rare incidents are much more likely to be
unreliable. Thus, predictions from this model or other similar models should not replace humans in
the decision-making process.
Another concern is fairness. Incident frequencies at different lines/stations could have multiple
causes, such as passenger volume, infrastructure age, maintenance practices, etc. A model trained on
historical data may disproportionately predict incidents at particular lines/stations. If these predictions
are used to prioritize resources without other considerations, this could exacerbate existing differences
in service quality. A malicious actor could also use the model to reduce staffing or funding to some
station or line.
Finally, privacy concerns are less relevant since this project will use publicly available operational
records.

# Authors
Dale and Vincent worked on the model
Dale and Max worked on data processing