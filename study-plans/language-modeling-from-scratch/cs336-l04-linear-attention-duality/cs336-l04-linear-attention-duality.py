import torch

def linear_attention_duality(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> dict:
    """
    Returns a dict of tensors: parallel_output, recurrent_output, final_state.
    """
   
    work = torch.promote_types(q.dtype, torch.float32)
    qw, kw, vw = q.to(work), k.to(work), v.to(work)

    B, S, Dk = q.shape
    Dv = v.shape[-1]

   
    parallel = torch.tril(qw @ kw.transpose(1, 2)) @ vw

    
    state = torch.zeros(B, Dk, Dv, dtype=work, device=q.device)
    outputs = []

    for t in range(S):
        k_t = kw[:, t, :]      # (B, Dk)
        v_t = vw[:, t, :]      # (B, Dv)
        q_t = qw[:, t, :]      # (B, Dk)

        state = state + k_t.unsqueeze(2) @ v_t.unsqueeze(1)    # write
        y_t = (q_t.unsqueeze(1) @ state).squeeze(1)            # read
        outputs.append(y_t)

    recurrent = torch.stack(outputs, dim=1)    # (B, S, Dv)

    return {
        "parallel_output": parallel.to(q.dtype),
        "recurrent_output": recurrent.to(q.dtype),
        "final_state": state.to(q.dtype),
    }