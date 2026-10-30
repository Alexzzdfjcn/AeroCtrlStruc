"""US Standard Atmosphere 1976, 0--84.852 km geopotential, for paired PK states."""

import math

import numpy as np


G0 = 9.80665
R_AIR = 287.05287
GAMMA = 1.4
EARTH_RADIUS_M = 6356766.
LAYER_HEIGHTS_M = (0., 11000., 20000., 32000., 47000., 51000., 71000., 84852.)
LAPSE_RATES = (-.0065, 0., .001, .0028, 0., -.0028, -.002)
MACHS = (.6, .8, .9, .95, 1.2, 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10., 12.)
Q_LEVELS_PA = (5000., 10000., 20000., 40000., 60000., 80000., 100000.,
               150000./1.32, 125000., 150000.)


def atmosphere(geopotential_altitude_m):
    """Return static properties; altitude_m is geometric, H is geopotential."""
    height = float(geopotential_altitude_m)
    if not math.isfinite(height) or not 0 <= height <= LAYER_HEIGHTS_M[-1]:
        raise ValueError('Standard-atmosphere geopotential height is outside 0--84852 m.')
    temperature, pressure = 288.15, 101325.
    for bottom, top, lapse in zip(LAYER_HEIGHTS_M, LAYER_HEIGHTS_M[1:], LAPSE_RATES):
        delta = min(height, top)-bottom
        next_temperature = temperature+lapse*delta
        if lapse:
            pressure *= (temperature/next_temperature)**(G0/(R_AIR*lapse))
        else:
            pressure *= math.exp(-G0*delta/(R_AIR*temperature))
        temperature = next_temperature
        if height <= top:
            break
    return dict(geopotential_altitude_m=height,
        altitude_m=EARTH_RADIUS_M*height/(EARTH_RADIUS_M-height),
        temperature_k=temperature, pressure_pa=pressure,
        density_kg_m3=pressure/(R_AIR*temperature),
        speed_of_sound_m_s=math.sqrt(GAMMA*R_AIR*temperature))


def pressure_state(mach, pressure_pa):
    """Invert q=gamma*p*M**2/2; do not invent a negative standard altitude."""
    mach, pressure_pa = float(mach), float(pressure_pa)
    if not all(math.isfinite(x) and x > 0 for x in (mach, pressure_pa)):
        raise ValueError('Mach and dynamic pressure must be positive finite SI values.')
    static_pressure = 2*pressure_pa/(GAMMA*mach*mach)
    if not atmosphere(LAYER_HEIGHTS_M[-1])['pressure_pa'] <= static_pressure <= 101325.*(1+1e-12):
        raise ValueError('Dynamic pressure has no standard height in the allowed atmosphere.')
    low, high = 0., LAYER_HEIGHTS_M[-1]
    for _ in range(70):
        middle = (low+high)/2
        if atmosphere(middle)['pressure_pa'] > static_pressure:
            low = middle
        else:
            high = middle
    state = atmosphere((low+high)/2)
    speed = mach*state['speed_of_sound_m_s']
    actual = .5*state['density_kg_m3']*speed*speed
    if not math.isclose(actual, pressure_pa, rel_tol=1e-11):
        raise ValueError('Matched standard-atmosphere q/rho/V closure failed.')
    return dict(state, mach=mach, velocity_m_s=speed, dynamic_pressure_pa=pressure_pa)


def scan_matrix(machs=MACHS, pressures=Q_LEVELS_PA, *, reference_density=.01801):
    rows = []
    for mach in machs:
        maximum = min(max(pressures), .5*GAMMA*101325.*mach*mach)
        levels = sorted({q for q in pressures if q <= maximum} | {maximum})
        for subcase, pressure in enumerate(levels, 1):
            point = pressure_state(mach, pressure)
            point.update(subcase=subcase, density_ratio=point['density_kg_m3']/reference_density,
                aerodynamic_method='DLM' if mach < 1 else 'ZONA51',
                source='US_STANDARD_ATMOSPHERE_1976_MATCHED_PHYSICAL_STATE',
                run_status='NOT_RUN_GATE1', design_q_pa=150000./1.32,
                margin_q_pa=150000., reachable_max_q_pa=maximum,
                design_q_reachable=maximum >= 150000./1.32)
            rows.append(point)
    return rows


def frequency_plan(source_k, highest_frequency_hz, chord_m, points):
    """Retain low-k evidence and cover every planned velocity with 25% headroom."""
    minimum_speed = min(p['velocity_m_s'] for p in points)
    upper = 1.25*math.pi*highest_frequency_hz*chord_m/minimum_speed
    values = sorted(set(float(k) for k in source_k) |
        set(float(k) for k in np.geomspace(.001, max(upper, max(source_k)), 48)))
    return values
