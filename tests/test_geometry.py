import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import geometry as g

H_IMG, W_IMG, F, CX, CY = 400, 600, 500.0, 300.0, 200.0
H_CAM, PITCH = 1.2, 5.0


ROAD_ROI = np.zeros((H_IMG, W_IMG), bool)
ROAD_ROI[int(CY - F * np.tan(np.radians(PITCH))) + 10:, :] = True   # rows below the horizon only


def synthetic_scene(delta=0.08, s=3.1, t=0.25):
    """Flat road seen by a pitched camera, with a pothole of true depth `delta` (metres)."""
    vv, uu = np.mgrid[0:H_IMG, 0:W_IMG].astype(float)
    n = g._normal_from_pitch(PITCH)
    nq = n[0] * (uu - CX) / F + n[1] * (vv - CY) / F + n[2]
    inv_z = np.clip(nq, 1e-6, None) / H_CAM                      # exact 1/Z of the road
    mask = np.zeros((H_IMG, W_IMG), bool)
    mask[280:330, 250:360] = True
    rho_true = delta / (H_CAM + delta)                            # inverse of delta = h*rho/(1-rho)
    inv_z_pit = inv_z * (1.0 - rho_true)                          # Z_p = Z_r / (1 - rho)
    inv = np.where(mask, inv_z_pit, inv_z)
    d = s * inv + t                                               # what a depth network would output
    return d, mask, rho_true


def test_plane_fit_recovers_affine_road():
    d, mask, _ = synthetic_scene()
    coef, inl = g.fit_plane_ransac(d, exclude=mask, roi=ROAD_ROI)
    plane = g.plane_image(coef, H_IMG, W_IMG)
    sel = ROAD_ROI & ~mask
    err = np.abs(plane[sel] - d[sel]).max()
    assert err < 1e-6 and inl > 0.95, (err, inl)


def test_rho_and_delta_with_horizon_shift():
    d, mask, rho_true = synthetic_scene(delta=0.08, s=3.1, t=0.25)
    coef, _ = g.fit_plane_ransac(d, exclude=mask, roi=ROAD_ROI)
    plane = g.plane_image(coef, H_IMG, W_IMG)
    v_h = g.horizon_row(CY, F, PITCH)
    t_est = g.shift_from_horizon(coef, H_IMG, v_h)
    assert abs(t_est - 0.25) < 1e-6, t_est
    rho = g.rho_map(d, plane, t=t_est)
    st = g.rho_stats(rho, mask)
    assert abs(st["rho_p50"] - rho_true) < 1e-6
    delta = float(g.delta_from_rho(st["rho_p50"], H_CAM))
    assert abs(delta - 0.08) < 1e-6, delta


def test_ignoring_shift_underestimates_when_t_positive():
    d, mask, rho_true = synthetic_scene(delta=0.08, s=3.1, t=0.25)
    coef, _ = g.fit_plane_ransac(d, exclude=mask, roi=ROAD_ROI)
    plane = g.plane_image(coef, H_IMG, W_IMG)
    st0 = g.rho_stats(g.rho_map(d, plane, t=0.0), mask)
    assert st0["rho_p50"] < rho_true                              # the paper's claim for t > 0


def test_rho_is_independent_of_scale():
    d1, mask, _ = synthetic_scene(s=1.0, t=0.0)
    d2, _, _ = synthetic_scene(s=7.5, t=0.0)
    out = []
    for d in (d1, d2):
        coef, _ = g.fit_plane_ransac(d, exclude=mask, roi=ROAD_ROI)
        out.append(g.rho_stats(g.rho_map(d, g.plane_image(coef, H_IMG, W_IMG)), mask)["rho_p50"])
    assert abs(out[0] - out[1]) < 1e-9


def test_ground_area_matches_corner_projection():
    # a rectangular pixel region on the road -> compare with the exact quadrilateral area
    mask = np.zeros((H_IMG, W_IMG), bool)
    v0, v1, u0, u1 = 300, 340, 250, 350
    mask[v0:v1, u0:u1] = True
    area, diam = g.ground_area(mask, H_CAM, F, CX, CY, PITCH)
    n = g._normal_from_pitch(PITCH)

    def to_ground(u, v):
        q = np.array([(u - CX) / F, (v - CY) / F, 1.0])
        return q * (H_CAM / (n @ q))                              # ray-plane intersection

    P = [to_ground(u, v) for u, v in [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]]
    quad = 0.5 * (np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) + np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[0])))
    assert abs(area - quad) / quad < 0.02, (area, quad)
    assert diam > 0


def test_roi_frac_leaves_out_a_corrupting_region():
    d, mask, rho_true = synthetic_scene(delta=0.08, s=3.1, t=0.0)
    d = d.copy(); d[:, 420:] += 4.0                     # a "wheel": much closer than the road, on the right 30 %
    st = g.frame_rho_stats(d, [mask], horizon_frac=None, roi_frac=(0.0, 0.45, 0.65, 1.0))[0]
    assert st is not None and abs(st["rho_p50"] - rho_true) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
