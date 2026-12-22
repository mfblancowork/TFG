For this experiment, the loss is computed using a 3x10x10 matrix of the counts of travels per type and per origin and destination.

The target data is contained in aggregation_results, and comes from aggregating the different simulation runs in simulated results. Each of this runs had different random parameters.

A learning rate of 0.15 was used. 400 epochs per run.

The only learned parameter is type_of_travel_logits, that is initiated randomly, while the parameters determining the users are randomized every run.