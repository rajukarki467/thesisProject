### Mlp Aggregation model for ECG heartbeat classification

import torch


def fedavg_aggregate(
    client_states,
    client_sizes
):

    if len(client_states) == 0:
        raise ValueError("No client models received")

    total_samples = sum(client_sizes)

    if total_samples <= 0:
        raise ValueError("Total client samples must be positive")

    global_state = {}

    for key in client_states[0]:

        first_tensor = client_states[0][key]

        if torch.is_floating_point(first_tensor):

            aggregated = torch.zeros_like(first_tensor)

            for state, size in zip(
                client_states,
                client_sizes
            ):

                weight = size / total_samples

                aggregated += (
                    state[key] * weight
                )

            global_state[key] = aggregated

        else:

            # Preserve non-floating buffers.
            global_state[key] = first_tensor.clone()

    return global_state
