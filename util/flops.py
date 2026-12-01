from collections import Counter
import torch


def _scaled_dot_product_attention_flop_jit(inputs, outputs):
    from fvcore.nn.jit_handles import get_shape

    q_shape = get_shape(inputs[0])
    k_shape = get_shape(inputs[1])
    v_shape = get_shape(inputs[2])
    if q_shape is None or k_shape is None or v_shape is None:
        return Counter()
    if len(q_shape) < 2 or len(k_shape) < 2 or len(v_shape) < 2:
        return Counter()

    batch_heads = 1
    for dim in q_shape[:-2]:
        batch_heads *= dim
    q_tokens = q_shape[-2]
    k_tokens = k_shape[-2]
    head_dim = q_shape[-1]
    value_dim = v_shape[-1]

    # Approximate q@k, softmax, and attn@v using fvcore's multiply-add convention.
    flops = batch_heads * q_tokens * k_tokens * head_dim
    flops += batch_heads * q_tokens * k_tokens
    flops += batch_heads * q_tokens * k_tokens * value_dim
    return Counter({"aten::scaled_dot_product_attention": flops})


def fvcore_flop_count_with_attention(model, inputs=None, input_shape=(3, 224, 224), show_table=False, show_arch=False, verbose=True):
    from fvcore.nn.flop_count import FlopCountAnalysis, flop_count
    from fvcore.nn.parameter_count import parameter_count
    from fvcore.nn.print_model_statistics import flop_count_str, flop_count_table
    from util.net import _flops_safe_patches as complexity_safe_patches
    from util.util import FLOPs

    supported_ops = FLOPs.register_supported_ops()
    supported_ops["aten::scaled_dot_product_attention"] = _scaled_dot_product_attention_flop_jit

    if inputs is None:
        if len(input_shape) == 1:
            input_shape = (1, 3, input_shape[0], input_shape[0])
        elif len(input_shape) == 2:
            input_shape = (1, 3, *input_shape)
        elif len(input_shape) == 3:
            input_shape = (1, *input_shape)
        inputs = (torch.randn(input_shape).to(next(model.parameters()).device),)

    model.eval()
    with complexity_safe_patches():
        gflops, unsupported = flop_count(model=model, inputs=inputs, supported_ops=supported_ops)
        analysis = FlopCountAnalysis(model, inputs).set_op_handle(**supported_ops)
        if show_arch:
            print(flop_count_str(flops=analysis, activations=None))
        if show_table:
            print(
                flop_count_table(
                    flops=analysis,
                    max_depth=100,
                    activations=None,
                    show_param_shapes=True,
                )
            )
        if unsupported and verbose:
            print(f"[flops-warning] unsupported_ops={dict(unsupported)}", flush=True)

    params = parameter_count(model)[""]
    flops = sum(gflops.values())
    if verbose:
        print(gflops.items())
        print("[GFlops: {:>6.3f}G][Params: {:>6.3f}M]".format(flops, params / 1e6), flush=True)
    return params, flops
