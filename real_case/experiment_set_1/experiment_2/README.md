For this first experiment, the loss is computed using a 10x10 matrix of the counts of travels per origin and destination.

The target data is contained in overall_aggregation_2022, and comes from aggregating all the registered trips longer than 3 minutes (to avoid false trips) from every month in 2022.

A learning rate of 0.1 was used.

The learned parameters type_of_travel_logits and age_group_prob, that are initiated randomly, while every other parameter is frozen and consistent along every run.

A matrix with the normalized distances from each station pair is used to weight the loss.