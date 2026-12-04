
import torch


def fedavg_aggregate(client_states, client_sizes):
    """
    Sample-weighted Federated Averaging.

    Parameters
    ----------
    client_states : list
        State dictionaries received from clients.

    client_sizes : list
        Number of training samples for each client.

    Returns
    -------
    dict
        Aggregated global model state dictionary.
    """

    if not client_states:
        raise ValueError("No client models received.")

    if len(client_states) != len(client_sizes):
        raise ValueError(
            "Number of client models and sample counts must match."
        )

    if any(size <= 0 for size in client_sizes):
        raise ValueError(
            "Every client must have a positive sample count."
        )

    total_samples = sum(client_sizes)

    if total_samples <= 0:
        raise ValueError("Total client samples must be positive.")

    reference_keys = set(client_states[0].keys())

    # Validate model structure.
    for client_id, state in enumerate(client_states):

        if set(state.keys()) != reference_keys:
            raise ValueError(
                f"Client {client_id} has different model parameter keys."
            )

        for key in reference_keys:

            if state[key].shape != client_states[0][key].shape:
                raise ValueError(
                    f"Shape mismatch for parameter {key} "
                    f"on client {client_id}."
                )

    global_state = {}

    for key in client_states[0]:

        first_tensor = client_states[0][key]

        if torch.is_floating_point(first_tensor):

            aggregated = torch.zeros_like(first_tensor)

            for state, size in zip(client_states, client_sizes):

                weight = size / total_samples

                aggregated += state[key] * weight

            global_state[key] = aggregated

        else:

            # Preserve non-floating buffers from the first client.
            global_state[key] = first_tensor.clone()

    return global_state
