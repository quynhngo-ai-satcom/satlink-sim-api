"""Core satellite link-budget physics calculations.
All functions in this module are deterministic and use explicit physical units in parameter names to prevent unit-mismatch bugs."""

import math

BOLTZMANN_CONST_J_PER_K: float = 1.380649e-23
SPEED_LIGHT_M_PER_S: float = 299_792_458.0


def calculate_fspl_db(distance_m: float, frequency_hz: float) -> float:
    """Calculate FSPL in dB

    Args:
        distance_m (float): Slant range between TX and RX
        frequency_hz (float): Carrier frequency

    Raises:
        ValueError: If distance_m or frequency_hz leq to zero

    Returns:
        float: FSPL in dB
    """
    if distance_m <= 0.0:
        raise ValueError(f"distance_m must be positive, got {distance_m}")
    if frequency_hz <= 0.0:
        raise ValueError(f"frequency_hz must be positive, got {frequency_hz}")

    return 20.0 * math.log10(
        (4.0 * math.pi * distance_m * frequency_hz) / SPEED_LIGHT_M_PER_S
    )


def calculate_received_power_dbw(
    eirp_dbw: float,
    fspl_db: float,
    rx_gain_dbi: float,
    atm_loss_db: float = 0.0,
    misc_loss_db: float = 0.0,
) -> float:
    """Calculate the received isotropic signal power at the RX input

    Args:
        eirp_dbw (float): Effective isotropic radiated power
        fspl_db (float): FSPL
        rx_gain_dbi (float): RX antenna gain
        atm_loss_db (float, optional): Atmospheric and rain attenuation losses. Defaults to 0.0.
        misc_loss_db (float, optional): Pointing, polarization, and feeder losses. Defaults to 0.0.

    Raises:
        ValueError: If losses are negative

    Returns:
        float: Received power in dBW
    """
    if atm_loss_db < 0.0:
        raise ValueError(f"atm_loss_db cannot be negative, got {atm_loss_db}")
    if misc_loss_db < 0.0:
        raise ValueError(f"misc_loss_db cannot be negative, got {misc_loss_db}")

    return eirp_dbw - fspl_db - atm_loss_db - misc_loss_db + rx_gain_dbi


def calculate_cn0_dbhz(
    received_power_dbw: float,
    system_noise_temp_k: float,
) -> float:
    """Calculate carrier to noise spectral density ratio C/N0

    Args:
        received_power_dbw (float): Received signal power
        system_noise_temp_k (float): Receiver system noise temperature

    Raises:
        ValueError: If system_noise_temp_k is leq to zero

    Returns:
        float: Carrier to noise spectral density ratio
    """
    if system_noise_temp_k <= 0.0:
        raise ValueError(
            f"system_noise_temp_k cannot leq to zero, got {system_noise_temp_k}"
        )

    noise_density_dbw_per_hz = 10.0 * math.log10(
        BOLTZMANN_CONST_J_PER_K * system_noise_temp_k
    )
    return received_power_dbw - noise_density_dbw_per_hz


def calculate_link_margin_db(
    cn0_dbhz: float,
    data_rate_bps: float,
    required_ebn0_db: float,
) -> float:
    """Calculate link margin, require Eb/N0 threshold

    Args:
        cn0_dbhz (float): Carrier to noise density ratio
        data_rate_bps (float): Information bit rate
        required_ebn0_db (float): Minimum required energy per bit to noise density ratio

    Raises:
        ValueError: If data rate is leq to zero

    Returns:
        float: Link margin in dB, a positive value indicates a closed link
    """
    if data_rate_bps <= 0.0:
        raise ValueError(f"data_rate_bps must be positive, got {data_rate_bps}")

    achieved_ebn0_db = cn0_dbhz - 10.0 * math.log10(data_rate_bps)
    return achieved_ebn0_db - required_ebn0_db
