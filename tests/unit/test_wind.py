"""Measured wind profiles and their use in the flight model."""

import numpy as np
import pytest

from ensim.core.flight_6dof import PhysicsViolationError, simulate_flight_6dof
from ensim.core.rocket import create_default_rocket
from ensim.core.wind import WindProfile


def _fly(**options):
    return simulate_flight_6dof(
        create_default_rocket(),
        thrust_vac=1500.0,
        isp_vac=230.0,
        burn_time=4.0,
        launch_angle_deg=90.0,
        **{"max_time": 120.0, **options},
    )


def test_text_with_titles_comments_and_mixed_separators_is_read():
    text = """# sounding, 06:00
    height_m; speed_m_s; direction_deg
    0, 2.0, 270
    500\t6.5\t280

    1500 11 300
    """
    profile = WindProfile.from_text(text)
    assert profile.rows() == [[0.0, 2.0, 270.0], [500.0, 6.5, 280.0], [1500.0, 11.0, 300.0]]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one level"),
        ("0 2 270\n100 x 270", "Line 2 of the wind profile is not numeric"),
        ("0 2\n", "Line 1 of the wind profile has 2 values"),
        ("100 2 270\n50 3 270", "non-negative and increasing"),
        ("0 -1 270", "cannot be negative"),
        ("0 nan 270", "finite"),
    ],
)
def test_bad_tables_are_refused_with_the_reason(text, message):
    with pytest.raises(ValueError, match=message):
        WindProfile.from_text(text)


def test_components_are_interpolated_and_held_outside_the_table():
    # West wind below, south wind above: halfway up it blows from the south-west
    profile = WindProfile.from_rows([(100.0, 10.0, 270.0), (300.0, 10.0, 180.0)])
    speed, direction = profile.at(200.0)
    assert direction == pytest.approx(225.0)
    assert speed == pytest.approx(10.0 * np.cos(np.radians(45.0)))
    assert profile.at(0.0) == pytest.approx((10.0, 270.0))
    assert profile.at(5000.0) == pytest.approx((10.0, 180.0))
    east, north = profile.components()
    assert east == pytest.approx([10.0, 0.0], abs=1e-12)  # from the west: air moves east
    assert north == pytest.approx([0.0, 10.0], abs=1e-12)


def test_a_uniform_profile_flies_like_a_uniform_wind():
    """One level is a constant wind; so is the power law with its top at the ground level."""
    table = _fly(wind_profile=[(0.0, 6.0, 270.0)])
    # The power-law profile reaches 6 m/s at 10 m and is held above with the top there
    constant = _fly(wind_speed=6.0, wind_direction_deg=270.0, wind_profile_top_m=10.0)
    assert table.apogee_altitude == pytest.approx(constant.apogee_altitude, rel=2e-3)
    # The two differ only in the first ten metres, where the power law is still building up
    assert table.landing_x == pytest.approx(constant.landing_x, rel=0.05)
    # The rocket turns into a west wind on the way up and comes down west of the pad
    assert table.landing_x < -50.0
    assert abs(table.landing_y) < 0.05 * abs(table.landing_x)


def test_the_kernel_sees_the_tabulated_wind_at_each_height():
    from ensim.core.flight_6dof import _flight_evaluate, _pack_parameters

    profile = WindProfile.from_rows([(0.0, 0.0, 0.0), (1000.0, 20.0, 270.0), (3000.0, 20.0, 180.0)])
    p = _pack_parameters(
        create_default_rocket(),
        thrust_vac=0.0,
        throttle=1.0,
        exit_area=0.0,
        burn_time=0.0,
        mdot=0.0,
        cd_factor=1.0,
        wind_speed=99.0,  # ignored when a table is given
        wind_direction_deg=0.0,
        wind_profile_top_m=1000.0,
        use_wgs84=False,
        launch_altitude_m=0.0,
        fin_misalignment_deg=0.0,
        nozzle_exit_pressure=None,
        wind_table=profile.table(),
    )
    for height in (0.0, 250.0, 1000.0, 2000.0, 3000.0, 9000.0):
        y = np.zeros(14)
        y[2] = height
        y[6] = 1.0
        y[13] = 1.0
        _, diag = _flight_evaluate(0.0, y, p, np.zeros(3), np.eye(3))
        # At rest the air-relative speed is the wind speed
        from ensim.core.flight_6dof import _D_MACH
        from ensim.core.mission import atmosphere_properties

        expected = profile.at(height)[0]
        assert diag[_D_MACH] * atmosphere_properties(height)[3] == pytest.approx(expected, abs=1e-9)


def test_invalid_rows_are_reported_as_a_flight_input_error():
    with pytest.raises(PhysicsViolationError, match="increasing"):
        _fly(wind_profile=[(100.0, 2.0, 0.0), (100.0, 3.0, 0.0)])


def test_scaling_multiplies_speeds_and_turns_directions():
    profile = WindProfile.from_rows([(0.0, 4.0, 350.0), (2000.0, 10.0, 90.0)])
    changed = profile.scaled(1.5, 20.0)
    assert changed.rows() == [[0.0, 6.0, 10.0], [2000.0, 15.0, 110.0]]
    with pytest.raises(ValueError, match="negative"):
        profile.scaled(-0.1)


def test_dispersion_scatters_a_measured_profile():
    from ensim.core.monte_carlo import DispersionConfig, _generate_perturbations, run_monte_carlo

    profile = WindProfile.from_rows([(0.0, 5.0, 270.0), (3000.0, 12.0, 300.0)])
    quiet = {
        "thrust_sigma": 0.0,
        "isp_sigma": 0.0,
        "burn_time_sigma": 0.0,
        "cd_sigma": 0.0,
        "fin_misalignment_max": 0.0,
        "launch_angle_sigma": 0.0,
        "n_workers": 1,
        "seed": 3,
    }
    # No scatter: the sample is the profile itself, reported at 10 m
    fixed = DispersionConfig(
        num_simulations=2,
        wind_profile=profile,
        wind_profile_sigma=0.0,
        wind_direction_sigma=0.0,
        **quiet,
    )
    sample = _generate_perturbations(fixed, np.random.default_rng(1))
    assert sample["wind_scale"] == 1.0 and sample["wind_rotation"] == 0.0
    assert (sample["wind_speed"], sample["wind_direction"]) == pytest.approx(profile.at(10.0))

    flights = {"thrust_vac": 1500.0, "isp_vac": 230.0, "burn_time": 4.0, "max_time": 200.0}
    same = run_monte_carlo(create_default_rocket(), **flights, launch_angle_deg=90.0, config=fixed)
    direct = _fly(wind_profile=profile, dt=0.02, max_time=200.0)
    assert same.apogee_mean == pytest.approx(direct.apogee_altitude, rel=1e-9)
    assert same.apogee_std == pytest.approx(0.0, abs=1e-6)

    scattered = run_monte_carlo(
        create_default_rocket(),
        **flights,
        launch_angle_deg=90.0,
        config=DispersionConfig(
            num_simulations=6,
            wind_profile=profile,
            wind_profile_sigma=0.3,
            wind_direction_sigma=20.0,
            **quiet,
        ),
    )
    speeds = [run.wind_speed for run in scattered.results]
    assert min(speeds) >= 0.0 and np.std(speeds) > 0.1
    assert scattered.apogee_std > 0.0
