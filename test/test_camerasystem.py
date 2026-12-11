import unittest
import numpy as np
from calibcamlib import Camerasystem
import pathlib


class TestDistortionFunctions(unittest.TestCase):
    def test_load(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'sample_calibration.yml'

        cs = Camerasystem.load(str(ref_file))

        assert len(cs.cameras) == 4
        assert isinstance(cs.cameras[0]['camera'].A, np.ndarray)
        assert np.isclose(cs.cameras[0]['camera'].A[0, 2], 639.5)

    def test_triangulate_nopointcorr(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'sample_calibration.yml'

        cs = Camerasystem.load(str(ref_file))
        AB = [
            np.array([[0.1, 0.2], [0.4, 0.5], [0.6, 0.7]]),  # Cam 0 - 3 points
            np.array([[0.1, 0.2], [0.4, 0.5]]),  # Cam 1 - 2 points
            np.array([]).reshape(0, 2),  # Cam 2 - no points
            np.array([[0.15, 0.25], [0.45, 0.55]])  # Cam 3 - 2 points
        ]

        # Create dummy offsets (these would usually be camera-specific parameters)
        offsets = [None, None, None, None]

        with self.assertWarns(DeprecationWarning):
            result = cs.triangulate_nopointcorr(AB, offsets)
        assert result.shape == (0, 3), f"Triangulated points should have shape (0, 3) and not {result.shape}"
        # The method it stands for does not warn
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = cs.triangulate_unsorted(AB, offsets, method='main_camera')
        assert result.shape == (0, 3)

        # The default linedist_thres of 0.2 is larger than the distance of these cameras, so that any two lines
        # are a correspondence. With a threshold that fits the setup, nothing is found.
        result = cs.triangulate_unsorted(AB, offsets, linedist_thres=1e-5)
        assert result.shape == (0, 3), f"Triangulated points should have shape (0, 3) and not {result.shape}"

    @staticmethod
    def ring_of_cameras(n_cams=4):
        from scipy.spatial.transform import Rotation
        calibs = []
        for azimuth in np.deg2rad(np.linspace(20, 380, n_cams, endpoint=False)):
            position = np.array([45 * np.cos(azimuth), 45 * np.sin(azimuth), 70.0])
            z = -position / np.linalg.norm(position)
            x = np.cross([0, 0, 1.0], z)
            x /= np.linalg.norm(x)
            rotmat = np.stack((x, np.cross(z, x), z))
            calibs.append({'A': np.array([[1400.0, 0, 720], [0, 1400.0, 540], [0, 0, 1]]),
                           'k': np.array([-0.04, 0.07, 0, 0, 0]),
                           'rvec_cam': Rotation.from_matrix(rotmat).as_rotvec(), 'tvec_cam': -rotmat @ position})
        return Camerasystem.from_calibs(calibs)

    def test_triangulate_unsorted(self):
        cs = self.ring_of_cameras()
        rng = np.random.default_rng(0)
        X = rng.uniform(-4, 4, size=(8, 3))
        xy = cs.project(X)
        # Every camera sees the points in another order; two cameras miss a point, one has a detection that
        # is no common point
        order = [rng.permutation(8) for _ in range(4)]
        order[1] = order[1][order[1] != 3]
        order[2] = order[2][order[2] != 5]
        AB = [xy[i_cam][o] for i_cam, o in enumerate(order)]
        AB[0] = np.concatenate((AB[0], [[100.0, 900.0]]))

        points, idx, residual = cs.triangulate_unsorted(AB, linedist_thres=0.05, return_info=True)
        assert points.shape == (8, 3)
        assert np.all(residual < 1e-3)
        # Points seen by all cameras come first
        np.testing.assert_array_equal(np.count_nonzero(idx >= 0, axis=1), [4] * 6 + [3] * 2)
        for point, point_idx in zip(points, idx):
            i_point = np.argmin(np.linalg.norm(X - point, axis=1))
            np.testing.assert_allclose(point, X[i_point], atol=1e-3)
            for i_cam in range(4):  # the detections used are those of this point
                if point_idx[i_cam] >= 0:
                    assert order[i_cam][point_idx[i_cam]] == i_point
                else:
                    assert i_point not in order[i_cam]

        # Array input with NaN rows, min_cams, max_points
        AB_array = np.full((4, 9, 2), np.nan)
        for i_cam, ab in enumerate(AB):
            AB_array[i_cam, 9 - len(ab):] = ab
        points_array, idx_array, _ = cs.triangulate_unsorted(AB_array, linedist_thres=0.05, return_info=True)
        np.testing.assert_allclose(points_array, points, atol=1e-9)
        for i_cam, ab in enumerate(AB):  # indices refer to the rows of the input, NaN rows included
            found = idx[:, i_cam] >= 0
            np.testing.assert_array_equal(idx_array[:, i_cam] >= 0, found)
            np.testing.assert_array_equal(idx_array[found, i_cam], idx[found, i_cam] + 9 - len(ab))
        assert cs.triangulate_unsorted(AB, linedist_thres=0.05, min_cams=4).shape == (6, 3)
        assert cs.triangulate_unsorted(AB, linedist_thres=0.05, max_points=3).shape == (3, 3)
        assert cs.triangulate_unsorted([ab[:0] for ab in AB]).shape == (0, 3)

    def test_triangulate_unsorted_methods(self):
        cs = self.ring_of_cameras()
        rng = np.random.default_rng(1)
        X = rng.uniform(-4, 4, size=(6, 3))
        xy = cs.project(X)
        order = [rng.permutation(6) for _ in range(4)]
        AB = [xy[i_cam][o] for i_cam, o in enumerate(order)]

        # All points seen by all cameras: both methods find them, with the same correspondence
        for method in ('all_pairs', 'main_camera'):
            points, idx, residual = cs.triangulate_unsorted(AB, linedist_thres=0.05, method=method, return_info=True)
            assert points.shape == (6, 3) and idx.shape == (6, 4) and residual.shape == (6,)
            assert np.all(residual < 1e-3)
            for point, point_idx in zip(points, idx):
                i_point = np.argmin(np.linalg.norm(X - point, axis=1))
                np.testing.assert_allclose(point, X[i_point], atol=1e-3)
                np.testing.assert_array_equal([order[i_cam][point_idx[i_cam]] for i_cam in range(4)], i_point)
            np.testing.assert_array_equal(cs.triangulate_unsorted(AB, linedist_thres=0.05, method=method), points)
        # main_camera keeps the order of the main camera (the first one with the most coordinates)
        np.testing.assert_array_equal(idx[:, 0], np.arange(6))

        # The former name is the main camera method, with max_points as max_main_points
        np.testing.assert_array_equal(cs.triangulate_nopointcorr(AB, [None] * 4, 0.05), points)
        np.testing.assert_array_equal(
            cs.triangulate_nopointcorr(AB, [None] * 4, 0.05, discard_ambiguities=False, max_points=6),
            cs.triangulate_unsorted(AB, linedist_thres=0.05, method='main_camera', discard_ambiguities=False,
                                    max_main_points=6))
        assert cs.triangulate_nopointcorr(AB, [None] * 4, 0.05, max_points=5).shape == (0, 3)
        assert cs.triangulate_unsorted(AB, method='main_camera', max_main_points=5, return_info=True)[1].shape == (0, 4)

        # A point that the main camera does not see is found by all_pairs only
        AB_missing = [ab.copy() for ab in AB]
        AB_missing[0] = np.concatenate((AB[0][order[0] != 2], [[100.0, 900.0], [300.0, 50.0]]))  # main: 7 coordinates
        found = {method: cs.triangulate_unsorted(AB_missing, linedist_thres=0.05, method=method)
                 for method in ('all_pairs', 'main_camera')}
        assert np.linalg.norm(found['all_pairs'] - X[2], axis=1).min() < 1e-3
        assert np.linalg.norm(found['main_camera'] - X[2], axis=1).min() > 1
        assert len(found['all_pairs']) == 6 and len(found['main_camera']) == 5

        with self.assertRaises(ValueError):
            cs.triangulate_unsorted(AB, method='unknown')


if __name__ == '__main__':
    unittest.main()