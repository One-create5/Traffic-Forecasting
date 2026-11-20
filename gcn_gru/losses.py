import torch


def masked_mae_loss(
    predictions_mph: torch.Tensor, targets_mph: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    # add the forecast dimension
    mask_with_time = valid_mask[:, None, :]

    # expand the mask to match predictions
    expanded_mask = mask_with_time.expand_as(predictions_mph)

    # calculate absolute errors
    absolute_errors = torch.abs(predictions_mph - targets_mph)

    # select valid errors
    valid_errors = absolute_errors[expanded_mask]

    # handle no valid entries
    if valid_errors.numel() == 0:
        return predictions_mph.sum() * 0.0

    # calculate mean error
    return valid_errors.mean()
