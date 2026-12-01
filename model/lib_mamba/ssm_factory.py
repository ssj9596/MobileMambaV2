def set_ssm_impl(impl):
    if impl and impl != "mamba2_ss2d":
        raise ValueError("The released MobileMambaV2 models use mamba2_ss2d.")
