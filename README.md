# Intro
In this project, we develop a Long Short-Term Memory (LSTM) recurrent neural networt to predict when a the next subway incident will occur, and what the incident code will be, given a chronological sequence of previous incidents on the same subway line. The motivation behind using an LSTM is that previous incidents may contain temporal dependencies that provide useful information for predicting future incidents, such as when one incident results in cascading delays.

# Model
![Model Architecture](model_architecture.png)

For the LSTM layer of this architecture, given our final model hidden size of 64, we have a total parameter count of 4x64x(46 + 64) + 4x64
- 4 representing the four gates of our LSTM: the forget, input, candidate, and output gates.
- 64 representing hidden state size. Each gate has one weight for each hidden unit.
- (46 + 64) represents our input size (46) and the size of the previous hidden state size (64).
- 4x64 representing the bias for each weight parameter.

Note that the weights and biases are shared across timesteps within the LSTM.

## "Successful" Example
|   |  Time |               Station | Code | Min Delay | Gap since prev (min) |
|--:|------:|----------------------:|-----:|----------:|---------------------:|
| 0 | 09:46 | VICTORIA PARK STATION |    M |      11.0 |                 26.0 |
| 1 | 12:35 |    SPADINA BD STATION |    M |       9.0 |                169.0 |
| 2 | 13:22 |       COXWELL STATION |    E |       0.0 |                 47.0 |
| 3 | 16:07 |       KIPLING STATION |    T |       3.0 |                165.0 |
| 4 | 16:23 |      DONLANDS STATION |    M |       3.0 |                 16.0 |

Predicted Code: `M`, Expected Code: `M`
Predicted Gap: `52.2`, Expected Gap: `25.0`

## Unsuccessful Example
|   |  Time |          Station | Code | Min Delay | Gap since prev (min) |
|--:|------:|-----------------:|-----:|----------:|---------------------:|
| 0 | 10:03 | SHEPPARD STATION |    M |       3.0 |                 97.0 |
| 1 | 10:07 |   WILSON STATION |    E |       4.0 |                  4.0 |
| 2 | 12:18 |    BLOOR STATION |    S |       0.0 |                131.0 |
| 3 | 13:02 |    BLOOR STATION |    E |       5.0 |                 44.0 |
| 4 | 13:31 |    FINCH STATION |    S |       0.0 |                 29.0 |

Predicted Code: `M`, Expected Code: `P`
Predicted Gap: `75.0`, Expected Gap: `160.0`

# Data

Data for this project was sourced from the [Toronto Transit Commission's published dataset on subway delays from 2014 to 2026](https://open.toronto.ca/dataset/ttc-subway-delay-data/) on the City of Toronto Data Portal.


## Summary Statistics
Incidents appear to correlate with time of day, peaking during weekday rush hours (b), so time of day will be a useful baseline. Time between incidents is skewed, with a median of 14 minutes and a long tail. There is a wide split between incident categories, with almost half of all incidents falling outside of security, plant and equipment causes. Several values for direction of travel, line, and vehicle are missing and will be treated as unknown.

![EDA Visualization](eda.png)

After preprocessing, the current dataset contains 187250 incident records.


## Preprocessing
We standardized line names and station aliases, dropped incidents with no recognized station names/direction after standardization or incidents that fall outside of the five incident code categories. Incidents involving multiple lines were split into different incidents only involving one line, and applied a log scale transformation to the delay and gap durations. 

For model input, we sorted incidents chronologically, and grouped them by date, line and direction. Within each group, we built sliding windows of five consecutive incidents, where the target is the next incident's' code category and the time between that incident and the final incident in the window. This elapsed time is distinct from the min gap field, and is computed using the incident timestamps. Data augmentation was not used.

Datasets for training, validation, and testing were split based on year: incidents leading up to 2023 will be used in the training set; incidents in 2024 will be used for validation; and incidents from 2025 onwards will be used for testing.


# Training
We trained the LSTM using the Adam optimizer with a batch size of 64. The training objective is the sum of cross-entropy and L1 loss.

We tested hidden sizes of 32, 64, 128, and 256 and learning rates of 0.001, 0.0001, and 0.00001. Each configuration was trained for at most 50 epochs, with early stopping in place after five consecutive epochs without an improvement in validation loss. We selected the checkpoint with the lowest combined validation loss across the configurations. 

The selected configuration used a hidden size of 256 and a learning rate of 0.0001. Its lowest validation loss was approximately 1.923 at epoch 14.

![training curves](training_curves.png)

# Results

For delay code prediction, perplexity was used as the comparative metric. The lower, the better. Compared to our baselines, the LSTM performed best with a ppl=4.086.

|         Model |   PPL |
|--------------:|------:|
| Uniform guess | 5.000 |
|       Unigram | 4.530 |
| N-gram w/ n=5 | 4.209 |
|          LSTM | 4.086 |

For gap prediction, mean absolute error was used as the comparative metric. The lower the MAE, the better the model. LSTM performed on-par, if not slightly worse, than gradient boosting.

|                Model |   MAE | Median AE |
|---------------------:|------:|----------:|
| Constant median (57) | 60.57 |     42.00 |
|    Gradient boosting | 58.92 |     39.60 |
|                 LSTM | 59.71 |     39.39 |

All in all, predicting the next delay incident proved to be a difficult task, with our LSTM improvements ranging from modest to minimal over baselines. For delay codes, a unigram model reduces perplexity from uniform guessing (5.00) down to 4.53. The 5-gram model reaches 4.21 while LSTM reaches 4.09, suggesting that sequence history helps but only by a small margin. For the gap, a constant median predictor achieves a MAE of 60.57. Gradient boosting reduces this to 58.92, while our LSTM reduces this to 59.71.

Our hypothesis is that the features of previous incidents only provide a small signal about the next one. Furthermore, we hypothesize that delays are driven more or less by external factors such as emergencies and mechanical failures, whose rate appears to vary with time of day rather than earlier incidents. This seems to lines up with the gradient boosting improvement.

Do note that these feature importance are suggestive rather than conclusive. More insight is needed to analyze the impact of these features.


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

- Dale Mejia: helped out with model architecture design and facilitated training of LSTM and baseline models.
- Karanveer Cheema: helped with preprocessing and writing report.
