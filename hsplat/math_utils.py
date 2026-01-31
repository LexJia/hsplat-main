
import torch
import torch.nn.functional as F

def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def _copysign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Return a tensor where each element has the absolute value taken from the,
    corresponding element of a, with sign taken from the corresponding
    element of b. This is like the standard copysign floating-point operation,
    but is not careful about negative 0 and NaN.

    Args:
        a: source tensor.
        b: tensor whose signs will be used, of the same shape as a.

    Returns:
        Tensor of the same shape as a with the signs of b.
    """
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    if torch.is_grad_enabled():
        ret[positive_mask] = torch.sqrt(x[positive_mask])
    else:
        ret = torch.where(positive_mask, torch.sqrt(x), ret)
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion values at each location
    # one by one, using same-size intermediate tensors
    # w
    quat_by_w_sign = torch.stack(
        [
            q_abs[..., 0],  # w
            _copysign(q_abs[..., 1], m21 - m12),  # x
            _copysign(q_abs[..., 2], m02 - m20),  # y
            _copysign(q_abs[..., 3], m10 - m01),  # z
        ],
        dim=-1,
    )

    # x
    quat_by_x_sign = torch.stack(
        [
            _copysign(q_abs[..., 0], m21 - m12),  # w
            q_abs[..., 1],  # x
            _copysign(q_abs[..., 2], m01 + m10),  # y
            _copysign(q_abs[..., 3], m02 + m20),  # z
        ],
        dim=-1,
    )

    # y
    quat_by_y_sign = torch.stack(
        [
            _copysign(q_abs[..., 0], m02 - m20),  # w
            _copysign(q_abs[..., 1], m01 + m10),  # x
            q_abs[..., 2],  # y
            _copysign(q_abs[..., 3], m12 + m21),  # z
        ],
        dim=-1,
    )

    # z
    quat_by_z_sign = torch.stack(
        [
            _copysign(q_abs[..., 0], m10 - m01),  # w
            _copysign(q_abs[..., 1], m02 + m20),  # x
            _copysign(q_abs[..., 2], m12 + m21),  # y
            q_abs[..., 3],  # z
        ],
        dim=-1,
    )

    # We select the version of the quaternion with the largest magnitude component
    # for numerical stability.
    # Note that this is not necessary for gradients but it is for numerical stability
    # in the case of 32-bit floats.
    argmax_mask = torch.argmax(q_abs, dim=-1)
    
    # We need to construct the result tensor
    # This is a bit ugly because we can't use advanced indexing on the last dimension
    # easily in a way that is compatible with all shapes.
    # So we use where() to select the right one.
    
    # Create a mask for each case
    mask_w = argmax_mask == 0
    mask_x = argmax_mask == 1
    mask_y = argmax_mask == 2
    mask_z = argmax_mask == 3
    
    # Use where to select
    result = torch.where(mask_w.unsqueeze(-1), quat_by_w_sign,
                torch.where(mask_x.unsqueeze(-1), quat_by_x_sign,
                    torch.where(mask_y.unsqueeze(-1), quat_by_y_sign, quat_by_z_sign)))
                    
    # Normalize to unit length
    return F.normalize(result, dim=-1)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Multiply two quaternions.
    Usual torch rules for broadcasting apply.

    Args:
        a: Quaternions as tensor of shape (..., 4).
        b: Quaternions as tensor of shape (..., 4).

    Returns:
        The product of a and b as a tensor of shape (..., 4).
    """
    aw, ax, ay, az = torch.unbind(a, -1)
    bw, bx, by, bz = torch.unbind(b, -1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((ow, ox, oy, oz), -1)
