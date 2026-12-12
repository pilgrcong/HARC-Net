"""JSON-compatible architecture descriptors; no training-policy assumptions."""


def architecture_metadata(model):
    mode = model.ablation
    features = ["rho(G)", "kappa(G)",
                "gradient_energy(V)/(gradient_energy(V)+energy(V)+eps)"]
    counts, outputs, kernels, routers, dwcs, fusion_counts = {}, {}, {}, {}, {}, {}
    for name in ("fusion2", "fusion3"):
        fusion = getattr(model, name)
        module = fusion.trlc
        counts[name] = module.router_feature_count
        outputs[name] = 0 if mode == "no_local" else module.router[2].out_features
        kernels[name] = list(module.active_kernels)
        routers[name] = (0 if mode == "no_local"
                         else sum(p.numel() for p in module.router.parameters()))
        dwcs[name] = (0 if mode == "no_local"
                      else sum(p.numel() for p in module.dwc.parameters()))
        fusion_counts[name] = sum(p.numel() for p in fusion.parameters())
    formulas = {
        "full": "Proj(G+alpha*sum_k w_k*DWC_k(V))",
        "no_local": "Proj(G)",
        "single_scale5": "Proj(G+alpha*DWC5(V))",
        "uniform_scales": "Proj(G+alpha/3*(DWC3(V)+DWC5(V)+DWC7(V)))",
        "fixed_strength": "Proj(G+0.5*sum_k w_k*DWC_k(V))",
    }
    total = sum(p.numel() for p in model.parameters())
    router_total = sum(routers.values())
    return dict(
        model_class="TRLCModel", component_class="TRLC", ablation=mode, ablation_id=mode,
        base_dim=model.base_dim, num_heads=model.num_heads,
        backbone_block_counts=[4, 4, 8, 4, 4], de_blocks=16, dea_blocks=8, deconv_blocks=24,
        image_residual=False, raw_skip_sources={"fusion2": "down2 before fe_level_2",
                                                "fusion3": "down3 before fe_level_3"},
        ablation_intervention_sites=["fusion2", "fusion3"],
        local_compensation_enabled=mode != "no_local", routing_feature_counts=counts,
        routing_features={name: features if count else [] for name, count in counts.items()},
        router_output_counts=outputs, active_router_parameter_counts=routers,
        router_parameters=router_total, active_dwc_kernels=kernels,
        active_dwc_parameter_counts=dwcs, dwc_parameters=sum(dwcs.values()),
        fusion_parameter_counts=fusion_counts, total_parameters=total,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        non_router_parameters=total-router_total,
        adaptive_scales=mode in ("full", "fixed_strength"),
        adaptive_strength=mode in ("full", "single_scale5", "uniform_scales"),
        probability_resize="Adaptive probabilities: bilinear align_corners=False; fixed probabilities: direct constant broadcast",
        fixed_strength=0.5 if mode == "fixed_strength" else None,
        fixed_scale_weights=([1.0] if mode == "single_scale5"
                             else [1.0 / 3] * 3 if mode == "uniform_scales" else None),
        configured_fusion2_regional_grid=model.regional_grid,
        fusion2_regional_grid=None if mode == "no_local" else model.regional_grid,
        fusion3_regional_grid=None, global_attention_computations_per_site=1,
        covariance_statistics="rho/kappa of global G; broadcast over regional grid",
        regional_statistic="V gradient ratio; energy and gradient energies are adaptively average-pooled",
        shared_router="one MLP per fusion shared across heads and regions",
        fusion_formula="z=reduce(cat(x,y)); out=z+TRLC(z)", enhancement_formula=formulas[mode],
        input_padding="height/width >=16, replicate bottom/right to multiple of4; crop output back",
        shared_initialization="fresh same-seed full construction; retain shared tensors and caller CPU RNG; remove unused kernels/output rows; no trained checkpoint",
    )
