import unittest
import numpy as np
from calibcamlib import distortion as dist
import pathlib
from calibcamlib import Camerasystem



class TestDistortionFunctions(unittest.TestCase):
    def test_distort(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'distortion_test_distort.npy'

        # # Build reference file
        # data = {
        #     'points': np.array([[-0.23780899, -0.10966292],
        #                         [-0.46252809, -0.10966292],
        #                         [-0.23780899, -0.44674157],
        #                         [-0.46252809, -0.44674157]]),
        #     'k': {
        #         0: np.array([0, 0, 0, 0, 0]),
        #         1: np.array([0.29766065, 0.0482777, 0, 0, 0]),
        #         2: np.array([-0.29766065, 0.0482777, 0, 0, 0]),
        #         3: np.array([0.29766065, -0.0482777, 0, 0, 0]),
        #         4: np.array([-0.29766065, -0.0482777, 0, 0, 0]),
        #         5: np.array([-0.29766065, 0.0482777, 0.00087529, 0.00336191, 0.0001]),
        #         6: np.array([-0.3, 0.1, 0.2, 0.4, 0.15]),
        #     },
        #     "sol": {}
        # }
        #
        # for n, ks in data['k'].items():
        #     data['sol'][n] = dist.distort(data['points'], ks)
        # np.save(ref_file, data)

        # Test
        data = np.load(ref_file, allow_pickle=True).item()
        for n, ks in data['k'].items():
            np.testing.assert_array_equal(dist.distort(data['points'], ks), data['sol'][n])

    def test_fastmath_distort(self):
        boards_coords_ideal = np.array([
            [[0.1, 0.2, 1.0],
             [0.3, 0.4, 1.0]]
        ])  # Shape (1, 2, 3)

        ks = np.array([0.01, 0.001, 0.0001, 0.0002, 0.0003])
        result_normal = dist.distort(boards_coords_ideal, ks, fastmath=False)
        result_fast = dist.distort(boards_coords_ideal, ks, fastmath=True)
        np.testing.assert_array_almost_equal(result_normal, result_fast, decimal=6)

    def test_distort_inverse(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'distortion_test_distort_inverse.npy'

        # # Build reference file - ALWAYS RUN TEST BEFORE RERUNNING THIS!!!
        # data = {
        #     'points': np.array([[-0.23780899, -0.10966292],
        #                         [-0.46252809, -0.10966292],
        #                         [-0.23780899, -0.44674157],
        #                         [-0.46252809, -0.44674157]]),
        #     'k': {
        #         0: np.array([0, 0, 0, 0, 0]),
        #         1: np.array([0.29766065, 0.0482777, 0, 0, 0]),
        #         2: np.array([-0.29766065, 0.0482777, 0, 0, 0]),
        #         3: np.array([0.29766065, -0.0482777, 0, 0, 0]),
        #         4: np.array([-0.29766065, -0.0482777, 0, 0, 0]),
        #         5: np.array([-0.29766065, 0.0482777, 0.00087529, 0.00336191, 0.0001]),
        #     },
        #     "sol": {}
        # }
        #
        # for n, ks in data['k'].items():
        #     data['sol'][n] = dist.distort_inverse(data['points'], ks)
        # np.save(ref_file, data)

        # Test
        data = np.load(ref_file, allow_pickle=True).item()
        for n, ks in data['k'].items():
            np.testing.assert_array_almost_equal(dist.distort_inverse(data['points'], ks), data['sol'][n])

    def test_distort_roundtrip(self):
        #rebuild the following camera:
        camera_calibs = {
            'A': np.array([[1291.364, 0., 976.039],
                     [0., 1294.719, 540.857],
                     [0., 0., 1.]]),
            'k': np.array([-0.394, 0.15, 0.0, 0.0, -0.029]),
            'rvec_cam': np.array([0., 0., 0.]),
            'sensor_size': np.array([1920, 1080]),
            'tvec_cam': np.array([0., 0., 0.]),
            'xi': np.array([0.537])}

        cs = Camerasystem.from_calibs([camera_calibs])
        sensor_size = camera_calibs.get("sensor_size", np.asarray([1920, 1080]))
        grid = np.meshgrid([0, sensor_size[0]], [0, sensor_size[1]])
        grid = np.stack(grid, axis=-1).reshape(-1, 2)
        scaledown = 0.9
        grid = grid * scaledown + 0.5 * (1 - scaledown) * sensor_size
        print("grid", grid)
        current_camera = cs.cameras[0]["camera"]
        space_coords = current_camera.sensor_to_space(grid)
        print("space_coords", space_coords)

        if not current_camera.xi == 0:
            norm = np.linalg.norm(space_coords, axis=-1, keepdims=True)
            X = np.where(norm == 0, space_coords, space_coords / norm)
            X[..., (2,)] += current_camera.xi

        points = X[..., 0:2] / X[:, (2,)]

        #run distort inverse on the points
        print("points",points)
        points_undistorted = dist.distort(points, camera_calibs['k'])
        #run distort on the undistorted points
        print("points_undistorted", points_undistorted)
        points_redistorted = dist.distort_inverse(points_undistorted, camera_calibs['k'])
        print("points_redistorted", points_redistorted)
        #check that the redistorted points are close to the original points
        np.testing.assert_array_almost_equal(points_redistorted, points, decimal=5)



    def test_distort_roundtrip_npy(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'distortion_test_distort_roundtrip.npy'

        # # Build reference file
        # data = {
        #     'points': np.array([[-0.23780899, -0.10966292],
        #                         [-0.46252809, -0.10966292],
        #                         [-0.23780899, -0.44674157],
        #                         [-0.46252809, -0.44674157]]),
        #     'k': {
        #         0: np.array([0, 0, 0, 0, 0]),
        #         1: np.array([0.29766065, 0.0482777, 0, 0, 0]),
        #         2: np.array([-0.29766065, 0.0482777, 0, 0, 0]),
        #         3: np.array([0.29766065, -0.0482777, 0, 0, 0]),
        #         4: np.array([-0.29766065, -0.0482777, 0, 0, 0]),
        #         5: np.array([-0.29766065, 0.0482777, 0.00087529, 0.00336191, 0.0001]),
        #     },
        #     "sol": {}
        # }
        # np.save(ref_file, data)

        # Test
        data = np.load(ref_file, allow_pickle=True).item()
        for n, ks in data['k'].items():
            np.testing.assert_array_almost_equal(dist.distort(dist.distort_inverse(data['points'], ks), ks),
                                                 data['points'])
            np.testing.assert_array_almost_equal(dist.distort_inverse(dist.distort(data['points'], ks), ks),
                                                 data['points'])

    def test_dist_opt_func(self):
        ref_file = pathlib.Path(__file__).parent.resolve() / 'data' / 'distortion_test_distort.npy'

        data = np.load(ref_file, allow_pickle=True).item()
        for n, ks in data['k'].items():
            for p, p_d in zip(data['points'], data['sol'][n]):
                np.testing.assert_array_almost_equal(dist.dist_opt_func(p, p_d, ks), np.zeros_like(p))


if __name__ == '__main__':
    unittest.main()
