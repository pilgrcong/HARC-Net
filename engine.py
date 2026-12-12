"""Controlled TRLC optimization: joint or Bitrans-style rank-one approximation.

The inherited PLUS update is a projection heuristic, not an exact hypergradient.
theta and phi stay differentiable; only their owned optimizer updates each group.
"""
import math
import torch


def split_parameters(model):
    theta, phi = {}, {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (phi if ".router." in name else theta)[name] = parameter
    if not theta:
        raise ValueError("Empty feature parameter group")
    return theta, phi


def validate_optimizer(optimizer, parameters, name):
    expected = {id(parameter) for parameter in parameters}
    actual = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"{name} parameter membership mismatch")


def _loss(model, criterion, batch):
    x, target = batch[:2]
    prediction = model(x)
    if not isinstance(prediction, torch.Tensor) or prediction.shape != target.shape:
        raise ValueError("Model must return a Tensor matching GT dimensions")
    loss = criterion(prediction, target)
    if loss.ndim != 0 or not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise FloatingPointError("Loss must be a finite differentiable scalar")
    return loss


def _grad(loss, parameters):
    values = torch.autograd.grad(loss, parameters, allow_unused=True, create_graph=False)
    gradients = tuple(torch.zeros_like(parameter) if value is None else value.detach()
                      for value, parameter in zip(values, parameters))
    if not bool(torch.stack([gradient.isfinite().all() for gradient in gradients]).all()):
        raise FloatingPointError("Nonfinite gradients")
    return gradients


def _norm2(gradients):
    return sum(gradient.double().square().sum() for gradient in gradients)


def _apply(optimizer, parameters, gradients, clip):
    optimizer.zero_grad(set_to_none=True)
    for parameter, gradient in zip(parameters, gradients):
        parameter.grad = gradient
    if clip:
        torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optimizer.step()


def step(model, inner_criterion, outer_criterion, optimizer_theta, optimizer_phi,
         inner_batch, outer_batch, options):
    """One paired step; joint and partitioned schemes each update theta once."""
    model.train()
    theta, phi = split_parameters(model)
    theta_values, phi_values = tuple(theta.values()), tuple(phi.values())
    mode, clip = options["mode"], options["grad_clip"]
    if mode == "joint":
        parameters = tuple(model.parameters())
        validate_optimizer(optimizer_theta, parameters, "joint optimizer")
        inner_loss = _loss(model, inner_criterion, inner_batch)
        outer_loss = _loss(model, outer_criterion, outer_batch)
        total = inner_loss + options["joint_outer_weight"] * outer_loss
        gradients = _grad(total, parameters)
        norm = float(_norm2(gradients).sqrt())
        _apply(optimizer_theta, parameters, gradients, clip)
        return {"mode": mode, "inner_loss": float(inner_loss.detach()),
                "outer_loss": float(outer_loss.detach()), "joint_loss": float(total.detach()),
                "theta_grad_norm": norm, "phi_direct_grad_norm": None,
                "phi_correction_grad_norm": None, "correction_ratio": None,
                "coefficient": None, "eta": None, "theta_updates": 1, "phi_updates": 0}
    if not phi_values or optimizer_phi is None:
        raise ValueError("Partitioned optimization requires a nonempty router group")
    validate_optimizer(optimizer_theta, theta_values, "theta optimizer")
    validate_optimizer(optimizer_phi, phi_values, "phi optimizer")
    all_values = theta_values + phi_values
    count = len(theta_values)
    # Release each activation graph before the next forward, as in the source.
    outer_loss = _loss(model, outer_criterion, outer_batch)
    outer_gradients = _grad(outer_loss, all_values)
    outer_theta, direct_phi = outer_gradients[:count], outer_gradients[count:]
    inner_before = _loss(model, inner_criterion, inner_batch)
    inner_gradients = _grad(inner_before, all_values)
    inner_theta, inner_phi = inner_gradients[:count], inner_gradients[count:]
    norm2 = _norm2(inner_theta)
    dot = sum(a.double().mul(b.double()).sum() for a, b in zip(inner_theta, outer_theta))
    if not bool(torch.stack([norm2.isfinite(), dot.isfinite()]).all()):
        raise FloatingPointError("Nonfinite projection coefficient")
    threshold = max(float(options["damping"]), torch.finfo(torch.float64).tiny)
    valid = norm2 > threshold
    denominator = torch.where(valid, norm2 + options["damping"], torch.ones_like(norm2))
    coefficient = torch.where(valid, dot / denominator, torch.zeros_like(dot)).detach()
    eta = 0.0 if mode == "direct" else options["eta"]
    sign = 1.0 if options["correction_sign"] == "plus" else -1.0
    corrections = tuple(sign * eta * coefficient.to(g.dtype) * g for g in inner_phi)
    combined = tuple(g + c for g, c in zip(direct_phi, corrections))
    if not bool(torch.stack([g.isfinite().all() for g in combined]).all()):
        raise FloatingPointError("Nonfinite corrected router gradient")
    direct_norm, correction_norm = _norm2(direct_phi).sqrt(), _norm2(corrections).sqrt()
    _apply(optimizer_phi, phi_values, combined, clip)
    # Fresh inner forward with the newly updated router; do not reuse stale loss.
    inner_loss = _loss(model, inner_criterion, inner_batch)
    gradients = _grad(inner_loss, theta_values)
    theta_norm = _norm2(gradients).sqrt()
    _apply(optimizer_theta, theta_values, gradients, clip)
    values = torch.stack([coefficient, direct_norm, correction_norm, theta_norm]).cpu().tolist()
    return {"mode": mode, "inner_loss": float(inner_loss.detach()),
            "inner_loss_before_outer": float(inner_before.detach()),
            "outer_loss": float(outer_loss.detach()), "joint_loss": None,
            "coefficient": values[0], "phi_direct_grad_norm": values[1],
            "phi_correction_grad_norm": values[2], "theta_grad_norm": values[3],
            "correction_ratio": values[2] / max(values[1], 1e-30),
            "eta": eta, "correction_sign": options["correction_sign"],
            "zero_norm_fallback": not bool(valid), "theta_updates": 1, "phi_updates": 1}
