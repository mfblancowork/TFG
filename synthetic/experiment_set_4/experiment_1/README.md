For this experiment, the loss is computed using a 10x10 matrix of the counts of travels per type and per origin and destination.

The target data is contained in aggregation_results, and comes from aggregating the different simulation runs in simulated results. Every run has the same parameters.

A learning rate of 0.11 was used. 200 epochs per run.

The only learned parameter is user_pref, that is initiated randomly, while the parameters determining the users are consistent every run.