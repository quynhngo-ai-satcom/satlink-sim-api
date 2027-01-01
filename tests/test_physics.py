"""Unit tests for satellite link budget physics functions."""

import pytest

from satlink_sim_api.physics import (
    calculate_cn0_dbhz,
    calculate_fspl_db,
    calculate_link_margin_db,
    calculate_received_power_dbw,
)


@pytest.mark.parametrize(
    ("distance_m", "frequency_hz", "expected_fspl_db"),
    [
        (550_000.0, 2.2e9, 154.10),  # LEO S-band
        (20_200_000.0, 1.575e9, 182.50),  # MEO L-band
        (35_786_000.0, 12e9, 205.11),  # GEO Ku-band
    ],
)
def test_calculate_fspl_db_valid_orbits(
    distance_m: float,
    frequency_hz: float,
    expected_fspl_db: float,  # Arrange
) -> None:

    # Act
    actual_fspl_db = calculate_fspl_db(
        distance_m=distance_m,
        frequency_hz=frequency_hz,
    )

    # Assert
    assert actual_fspl_db == pytest.approx(expected_fspl_db, abs=0.05)


@pytest.mark.parametrize(
    ("distance_m", "frequency_hz"),
    [
        (0.0, 12e9),
        (-100.0, 12e9),
        (35_786_000.0, 0.0),
        (35_786_000.0, -1e9),
    ],
)
def test_calculate_fspl_db_invalid_inputs(
    distance_m: float,
    frequency_hz: float,
) -> None:
    """Ensure invalid inputs raise ValError"""
    with pytest.raises(ValueError, match="must be positive"):
        calculate_fspl_db(distance_m=distance_m, frequency_hz=frequency_hz)


@pytest.mark.parametrize(
    (
        "eirp_dbw",
        "fspl_db",
        "rx_gain_dbi",
        "atm_loss_db",
        "misc_loss_db",
        "expected_received_power_dbw",
    ),
    [
        (50.0, 205.0, 38.0, 0.0, 0.0, -117.0),  # clear sky, default losses
        (50.0, 205.0, 38.0, 3.5, 1.2, -121.7),  # with rain fade and feeder loss
    ],
)
def test_calculate_received_power_dbw_valid_inputs(
    eirp_dbw: float,
    fspl_db: float,
    rx_gain_dbi: float,
    atm_loss_db: float,
    misc_loss_db: float,
    expected_received_power_dbw: float,
) -> None:

    actual_received_power_db = calculate_received_power_dbw(
        eirp_dbw=eirp_dbw,
        fspl_db=fspl_db,
        rx_gain_dbi=rx_gain_dbi,
        atm_loss_db=atm_loss_db,
        misc_loss_db=misc_loss_db,
    )

    assert actual_received_power_db == pytest.approx(
        expected_received_power_dbw, abs=0.05
    )


@pytest.mark.parametrize(
    ("eirp_dbw", "fspl_db", "rx_gain_dbi", "atm_loss_db", "misc_loss_db"),
    [
        (50.0, 205.0, 38.0, -0.5, 0.0),  # invalid atm_loss_db
        (50.0, 205.0, 38.0, 3.5, -1.0),  # invalid misc_loss_db
    ],
)
def test_calculate_received_power_dbw_invalid_inputs_raise_valerror(
    eirp_dbw: float,
    fspl_db: float,
    rx_gain_dbi: float,
    atm_loss_db: float,
    misc_loss_db: float,
) -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_received_power_dbw(
            eirp_dbw=eirp_dbw,
            fspl_db=fspl_db,
            rx_gain_dbi=rx_gain_dbi,
            atm_loss_db=atm_loss_db,
            misc_loss_db=misc_loss_db,
        )


@pytest.mark.parametrize(
    ("received_power_dbw", "system_noise_temp_k", "expected_cn0_dbhz"),
    [(-117.0, 290.0, 86.98)],
)
def test_calculate_cn0_dbhz_valid_input(
    received_power_dbw: float,
    system_noise_temp_k: float,
    expected_cn0_dbhz: float,
) -> None:
    actual_cn0_dbhz = calculate_cn0_dbhz(
        received_power_dbw=received_power_dbw,
        system_noise_temp_k=system_noise_temp_k,
    )

    assert actual_cn0_dbhz == pytest.approx(expected_cn0_dbhz, abs=0.05)


@pytest.mark.parametrize(
    ("received_power_dbw", "system_noise_temp_k"),
    [(-117.0, 0.0), (-117.0, -50.0)],
)
def test_calculate_cn0_dbhz_invalid_input(
    received_power_dbw: float,
    system_noise_temp_k: float,
) -> None:
    with pytest.raises(ValueError, match="cannot leq to zero"):
        calculate_cn0_dbhz(
            received_power_dbw=received_power_dbw,
            system_noise_temp_k=system_noise_temp_k,
        )


def test_calculate_link_margin_db_dvbs2() -> None:
    cn0_dbhz = 86.98
    data_rate_bps = 10e6
    required_ebn0_db = 10.5
    expected_link_margin_db = 6.48

    actual_link_margin_db = calculate_link_margin_db(
        cn0_dbhz=cn0_dbhz,
        data_rate_bps=data_rate_bps,
        required_ebn0_db=required_ebn0_db,
    )

    assert actual_link_margin_db == pytest.approx(expected_link_margin_db, abs=0.05)


@pytest.mark.parametrize(
    ("cn0_dbhz", "data_rate_bps", "required_ebn0_db"),
    [(86.98, 0.0, 10.5), (86.98, -1_000.0, 10.5)],
)
def test_calculate_link_margin_db_invalid_input(
    cn0_dbhz: float,
    data_rate_bps: float,
    required_ebn0_db: float,
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        calculate_link_margin_db(
            cn0_dbhz=cn0_dbhz,
            data_rate_bps=data_rate_bps,
            required_ebn0_db=required_ebn0_db,
        )
