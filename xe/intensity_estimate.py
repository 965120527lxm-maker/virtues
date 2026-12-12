import numpy as np
from scipy import ndimage, optimize


def estimate_affine_transform_with_intensity(sam, tgt, metric="ssd", bins=64):
    """Estimate a source-to-target affine transform using an image similarity metric.

    ``metric`` is one of ``"ssd"``, ``"ncc"``, or ``"mi"``. For ``"mi"``,
    ``bins`` controls the joint intensity histogram resolution.
    """
    sam = np.asarray(sam, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)

    y, x = np.indices(tgt.shape, dtype=np.float64)

    def make_trans(p):
        return np.array([
            [p[0],p[1],p[2]],
            [p[3],p[4],p[5]],
            [0.0,0.0,1.0],
            ])

    # Parameters are [a, b, tx, c, d, ty].

    ## phase correlation
    initial_translation = np.zeros(2)
    if sam.shape == tgt.shape:
        window = np.outer(np.hanning(tgt.shape[0]), np.hanning(tgt.shape[1]))
        cross_power = (
            np.fft.fft2((tgt - tgt.mean()) * window)
            * np.conj(np.fft.fft2((sam - sam.mean()) * window))
        )
        cross_power /= np.maximum(
            np.abs(cross_power),
            np.finfo(np.float64).eps,
        )
        correlation = np.fft.ifft2(cross_power).real
        peak = np.array(
            np.unravel_index(np.argmax(correlation), correlation.shape),
            dtype=np.float64,
        )
        peak = np.where(
            peak > np.array(tgt.shape) / 2,
            peak - np.array(tgt.shape),
            peak,
        )
        initial_translation = peak[::-1]
    
    initial = [
        1.0, 0.0, initial_translation[0],
        0.0, 1.0, initial_translation[1],
    ]
    #  
    def loss(p):
            H = make_trans(p)

            ## 如果行列式接近0, 代表这个变换将二维平面压缩到一条线或者点.这种变换要不得.
            if abs(np.linalg.det(H[:2, :2])) < 1e-8:
                return 1e6 # 返回一个极大的loss.
            
            H_inv = np.linalg.inv(H)

            coords = H_inv @ np.stack([
                x.ravel(),
                y.ravel(),
                np.ones(x.size),
            ])

            mx = coords[0].reshape(tgt.shape)
            my = coords[1].reshape(tgt.shape)

            sampled = ndimage.map_coordinates(
                sam,
                [my, mx],
                order=1,
                mode="constant",
                cval=0.0,
            )

            valid = (
                (mx >= 0)
                & (mx <= sam.shape[1] - 1)
                & (my >= 0)
                & (my <= sam.shape[0] - 1)
            )

            ## overlap也不能太小.
            overlap = valid.mean() #valid里面覆盖了的比例
            if overlap < 0.5:
                return 1e6 + (0.5 - overlap) * 1e6

            tgt_values = tgt[valid]
            sam_values = sampled[valid]

            # Metrics
            if metric == "ssd":
                return np.mean((tgt_values - sam_values) ** 2)

            if metric == "ncc":
                tgt_centered = tgt_values - tgt_values.mean()
                sam_centered = sam_values - sam_values.mean()
                denominator = np.linalg.norm(tgt_centered) * np.linalg.norm(sam_centered)
                # 处理分母=0的情况
                if denominator == 0:
                    return 1e6
                correlation = np.dot(tgt_centered, sam_centered) / denominator
                return -correlation


            if metric == "mi":

                joint_histogram, _, _ = np.histogram2d(
                    tgt_values,
                    sam_values,
                    bins=bins,
                    range=[
                        [tgt.min(), tgt.max()],
                        [sam.min(), sam.max()],
                    ],
                )
                
                joint_probability = joint_histogram / joint_histogram.sum()
                tgt_probability = joint_probability.sum(axis=1)
                sam_probability = joint_probability.sum(axis=0)
                nonzero = joint_probability > 0
                independent_probability = (
                    tgt_probability[:, np.newaxis] * sam_probability[np.newaxis, :]
                )
                mutual_information = np.sum(
                    joint_probability[nonzero]
                    * np.log(
                        joint_probability[nonzero] / independent_probability[nonzero]
                    )
                )
                return -mutual_information

    res = optimize.minimize(loss, initial, method="Powell")
    if not res.success:
            raise RuntimeError(f"Intensity-based affine registration failed: {res.message}")

    H = make_trans(res.x)
    return H,res.fun


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sam = ndimage.gaussian_filter(rng.normal(size=(80, 80)), sigma=1.2)

    expected_transform = np.array([
        [1.01, 0.005, 2.0],
        [-0.006, 0.99, -1.0],
        [0.0, 0.0, 1.0],
    ])

    y, x = np.indices(sam.shape, dtype=np.float64)
    target_grid = np.stack([
        x.ravel(),
        y.ravel(),
        np.ones(x.size),
    ])
    
    source_coordinates = np.linalg.inv(expected_transform) @ target_grid
    
    tgt = ndimage.map_coordinates(
        sam,
        [
            source_coordinates[1].reshape(sam.shape),
            source_coordinates[0].reshape(sam.shape),
        ],
        order=1,
        mode="constant",
        cval=0.0,
    )

    estimated_transform,fun = estimate_affine_transform_with_intensity(sam, tgt)
    np.testing.assert_allclose(
        estimated_transform,
        expected_transform,
        atol=1e-2,
    )

    print("Estimated transform:")
    print(estimated_transform)
    print("Function_loss:")
    print(fun)
    print("Synthetic affine-alignment test passed.")
