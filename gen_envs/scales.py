## rctrl

import math

MAX_MONTHLY_PROFIT = 200000
STAFF_COUNT_REFERENCE = 30.0
TOTAL_STAFF_COUNT_REFERENCE = 4.0 * STAFF_COUNT_REFERENCE
# tanh() reaches about 0.76 at 40 staff per 1,000 guest-equivalent target units.
STAFF_INTENSITY_SCALE = 40.0
# Median terminal monthly ride income per guest in Barony Bridge (train) base episodes.
STAFF_INTENSITY_INCOME_PER_GUEST = 4.15
MAX_CASH = 25000000
MAX_MARKETING_CAMPAIGNS = 25
MAX_NUM_LITTERS = 1000
# Guests retain at most three pieces per litter category per path-tile entry.
LITTER_PIECES_PER_TILE_REFERENCE = 3.0
MAX_RIDE_SLOTS = 256

# scales for asinh() transforms
# |asinh(x / scale)| = 2 at 99th percentile rounded to two significant digits

VISIT_COUNT_SATURATION_SCALE = 5.0
LITTER_COUNT_SATURATION_SCALE = 1.0
# Original map tiles, matching the placement mask's ten-tile proximity radius.
USABLE_PATH_DISTANCE_SCALE = 10.0

PROFIT_STEP_SCALE      = 50_000.0
WEEKLY_PROFIT_SCALE    = 8_200.0
MONTHLY_INCOME_SCALE   = 29_000.0

CASH_SCALE             = 290_000.0
LOAN_SCALE             = 41_000.0

PARK_VALUE_SCALE       = 1_400_000.0
COMPANY_VALUE_SCALE    = 1_400_000.0
CASH_AND_LOAN_SCALE    = 370_000.0


ACTION_BUDGET_FUNDS_SCALE = 350_000.0
ACTION_BUDGET_COST_SCALE = 10_000.0
MARKETING_CAMPAIGNS_SCALE = 14.0
PLACED_RIDE_SHOP_COUNT_SCALE = 4.9

SERVICE_STAT_SCALES = {
    "guests_per_toilet": 610.0,
    "guests_per_food_drink_stall": 570.0,
    "guests_per_handyman": 240.0,
    "guests_per_mechanic": 380.0,
}

FINANCE_STAT_TYPES = [
    "ride_construction", "ride_running_costs", "land_purchase", "landscaping", "park_entrance_tickets",
    "shop_sales", "shop_stock", "food_drink_sales", "food_drink_stock", "staff_wages", "marketing", "research", "loan_interest",
    "profit",
]
FINANCE_STAT_SCALES = {
    "profit": 18_000.0,
    "shop_sales": 3_300.0,
    "food_drink_sales": 3_700.0,
    "shop_stock": 1_900.0,
    "food_drink_stock": 1_300.0,
    "ride_construction": 21_000.0,
    "land_purchase": 2_000.0,
    "landscaping": 6_300.0,
    "ride_running_costs": 1_800.0,
    "park_entrance_tickets": 1_000.0,
    "staff_wages": 11_000.0,
    "marketing": 4_600.0,
    "research": 840.0,
    "loan_interest": 370.0,
}

OBSERVATION_ASINH_SCALES = {
    'park_rating_delta': 100.0,
    'num_guests_delta': 100.0,
    'monthly_ride_income': MONTHLY_INCOME_SCALE,
    'profit_delta': PROFIT_STEP_SCALE,
    'num_marketing_campaigns': MARKETING_CAMPAIGNS_SCALE,
    'park_value': PARK_VALUE_SCALE,
    'company_value': COMPANY_VALUE_SCALE,
    'cash': CASH_SCALE,
    'loan': LOAN_SCALE,
    'cash_and_loan': CASH_AND_LOAN_SCALE,
    'weekly_profit': WEEKLY_PROFIT_SCALE,
    **{f'finance_{stat_name}': FINANCE_STAT_SCALES[stat_name] for stat_name in FINANCE_STAT_TYPES},
    **SERVICE_STAT_SCALES,
}
OBSERVATION_ASINH_ABS_THRESHOLDS = (0.01, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0)

def normalize_staff_count(value, reference):
    value = float(value)
    reference = float(reference)
    assert value >= 0.0
    assert reference > 0.0
    return math.asinh(value / reference) / math.asinh(1.0)

def normalize_staff_intensity(staff_per_objective_target):
    staff_per_objective_target = float(staff_per_objective_target)
    assert staff_per_objective_target >= 0.0
    return math.tanh(staff_per_objective_target / STAFF_INTENSITY_SCALE)

RIDE_STAT_TYPES = [
    'excitement', 'intensity', 'nausea',
    'max_speed', 'average_speed', 'times0', 'lengths0', 
    'profit_primary', 'profit_secondary', 'income_per_hour', 'cost_per_hour', 'profit', 'total_profit',
    'num_riders', 'customers_per_hour', 'popularity', 'satisfaction', 'queue_time', 'num_primary_items_sold', 'num_secondary_items_sold', 'total_customers', 'guests_favorite', 'age',
    'price',
    'breakdown_none', 'breakdown_safety_cut_out', 'breakdown_restraints_stuck_closed', 'breakdown_restraints_stuck_open', 'breakdown_doors_stuck_closed', 'breakdown_vehicle_malfunction', 'breakdown_doors_stuck_open', 'breakdown_brakes_failure', 'breakdown_control_failure',
    'reliabilityPercentage', 'downtime', 'lastInspection'
]
TYPE_PARAM_STAT_TYPES = [stat_name for stat_name in RIDE_STAT_TYPES if stat_name != 'price']
RIDE_STAT_KNOWN_TYPES = (
    'excitement', 'intensity', 'nausea',
    'max_speed', 'average_speed', 'times0', 'lengths0',
    'income_per_hour', 'cost_per_hour', 'profit', 'popularity', 'satisfaction',
)
#'holes', 'max_positive_vertical_g', 'max_negative_vertical_g', 'max_lateral_g', 'total_air_time', 'drops', 'highest_drop_height', 'inversions',
RIDE_STAT_SCALES = {
    # Ratings
    "excitement": 200.0,
    "intensity": 200.0,
    "nausea": 200.0,

    # Speed
    "max_speed": 5.7,
    "average_speed": 1.1,

    # Track stats
    "times0": 14.0,
    "lengths0": 68.0,

    # Shop profit
    "profit_primary": 5.5,
    "profit_secondary": 2.8,

    # Money / throughput
    "income_per_hour": 11_000.0,
    "cost_per_hour": 540.0,
    "profit": 11_000.0,
    "total_profit": 25_000.0,

    # Riders / misc
    "num_riders": 9.3,
    "customers_per_hour": 430.0,
    "popularity": 20.0,
    "satisfaction": 50.0,
    "queue_time": 3.0,

    # Shop counters
    "num_primary_items_sold": 450.0,
    "num_secondary_items_sold": 170.0,
    "total_customers": 1_100.0,

    # Guest stuff
    "guests_favorite": 69.0,
    "age": 1.0,
    "price": 0.5,

    "breakdown_none": 1,
    "breakdown_safety_cut_out": 1,
    "breakdown_restraints_stuck_closed": 1,
    "breakdown_restraints_stuck_open": 1,
    "breakdown_doors_stuck_closed": 1,
    "breakdown_vehicle_malfunction": 1,
    "breakdown_doors_stuck_open": 1,
    "breakdown_brakes_failure": 1,
    "breakdown_control_failure": 1,

    "reliabilityPercentage": 100,
    "downtime": 17,
    "lastInspection": 250,
}

SPATIAL_RIDE_STAT_SCALES = {
    "num_secondary_items_sold": 280.0,
}

UNBOUNDED_LINEAR_RIDE_STAT_SCALES = {
    "excitement": 1000.0,
    "intensity": 1000.0,
    "nausea": 1000.0,
    "age": 5.0, # OpenRCT2 exports whole years.
}
SELECTIVE_LINEAR_RIDE_STAT_RANGES = {
    "popularity": (0.0, 100.0),
    "satisfaction": (0.0, 100.0),
    "reliabilityPercentage": (0.0, 100.0),
    "lastInspection": (0.0, 255.0),
}

# OpenRCT2's maximum entrance/exit height is 244; vertical step is 8 units
# python world heights are divided by 1000.
MAX_RIDE_ENTRANCE_Z = 244 * 8 / 1000.0

def normalize_nonnegative_signal(value):
    value = float(value)
    assert value >= 0.0
    return value / (1.0 + value)

def normalize_ride_entrance_z(value):
    value = float(value)
    assert value >= 0.0
    if value > MAX_RIDE_ENTRANCE_Z:
        value /= 1000.0
    return value / MAX_RIDE_ENTRANCE_Z
