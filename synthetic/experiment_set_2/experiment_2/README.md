For this second experiment, the loss is computed using a 10x10 matrix of the counts of travels per origin and destination only, to make it more consistent with real-world information.

The target data is contained in aggregation_results, and comes from aggregating the different simulation runs in simulated results. Each of this runs had different random parameters.

A learning rate of 0.1 was used.

The only learned parameter is type_of_travel_logits, that is initiated randomly, while every other parameter is frozen and consistent along every epoch.